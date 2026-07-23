import contextlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from confidence.manifest_schema import CONFIDENCE_MANIFEST_SCHEMA_VERSION
from PIL import Image
from refiner_ssm.losses import SSMLossConfig
from refiner_ssm.manifest import (
    SSM_MANIFEST_SCHEMA_VERSION,
    load_manifest_entries,
    load_train_sequences,
)
from refiner_ssm.metrics import compute_metrics, drift_metric
from refiner_ssm.precompute_inputs import load_conf
from refiner_ssm.runtime import SSMRuntimeConfig, refine_sequence_offline
from refiner_ssm.training import build_inputs_from_batch
from refiner_ssm.uncertainty import refined_depth_confidence
from torch.nn import functional as F

from refiner_ssm import SSMInputs, SSMRefiner, SSMRefinerConfig, SSMSequence

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _manifest_payload(entries: list[dict[str, object]]) -> dict[str, object]:
    return {
        "meta": {"schema_version": SSM_MANIFEST_SCHEMA_VERSION},
        "sequences": entries,
    }


def _load_script_module(rel_path: str, module_name: str) -> ModuleType:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_EVAL_SCRIPT = _load_script_module(
    "scripts/refiner_ssm/eval_ssm_refiner.py", "eval_ssm_refiner_bugfix_script"
)
_TRAIN_SCRIPT = _load_script_module(
    "scripts/refiner_ssm/train_ssm_refiner_streaming.py", "train_ssm_refiner_bugfix_script"
)
_DETERMINISM_SCRIPT = _load_script_module(
    "scripts/refiner_ssm/check_ssm_streaming_determinism.py",
    "check_ssm_streaming_determinism_bugfix_script",
)
_BENCHMARK_SCRIPT = _load_script_module(
    "scripts/refiner_ssm/benchmark_streaming.py", "benchmark_streaming_bugfix_script"
)
_CONF_PRECOMP_SCRIPT = _load_script_module(
    "scripts/confidence/precompute_confidence_predictions.py",
    "precompute_confidence_predictions_bugfix_script",
)


def test_eval_model_config_keeps_checkpoint_floor_when_no_override() -> None:
    ckpt_cfg = SSMRefinerConfig(c_final_floor=0.7)
    restored = _EVAL_SCRIPT._model_config_from_checkpoint(  # noqa: SLF001
        {"config": ckpt_cfg},
        c_final_floor=None,
    )
    assert restored.c_final_floor == pytest.approx(0.7)


def test_eval_model_config_does_not_mutate_checkpoint_object() -> None:
    ckpt_cfg = SSMRefinerConfig(c_final_floor=0.7)
    _ = _EVAL_SCRIPT._model_config_from_checkpoint(  # noqa: SLF001
        {"config": ckpt_cfg},
        c_final_floor=0.3,
    )
    assert ckpt_cfg.c_final_floor == pytest.approx(0.7)


def test_train_checkpoint_metric_validation_is_strict() -> None:
    with pytest.raises(ValueError, match="Unsupported checkpoint_metric"):
        _TRAIN_SCRIPT._validate_checkpoint_metric("mae_rho")  # noqa: SLF001


def test_train_defaults_keep_chunk_gradients_connected() -> None:
    assert _TRAIN_SCRIPT._DEFAULTS["detach_state_between_chunks"] is False  # noqa: SLF001


def test_offline_overlap_windows_reset_state_and_blend_independently() -> None:
    class _StateRecordingModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(low_res_factor=1)
            self.training = True
            self.received_states: list[object] = []

        def eval(self) -> "_StateRecordingModel":
            self.training = False
            return self

        def train(self, mode: bool = True) -> "_StateRecordingModel":
            self.training = mode
            return self

        def forward_offline_window(self, inputs: SSMInputs, state):
            self.received_states.append(state)
            rho = inputs.rho_pro
            next_state = [torch.full((1,), float(rho.shape[1]))]
            return SimpleNamespace(rho_final=rho), next_state

    rho = torch.arange(7, dtype=torch.float32).view(1, 7, 1, 1)
    inputs = SSMInputs(rho_pro=rho)
    model = _StateRecordingModel()
    refined, state = refine_sequence_offline(
        model,
        inputs,
        SSMRuntimeConfig(
            offline_window_len=4,
            offline_window_overlap=2,
            offline_blend_mode="raised_cosine",
        ),
    )

    torch.testing.assert_close(refined, rho, rtol=0.0, atol=0.0)
    assert model.received_states == [None, None, None]
    assert state is None
    assert model.training is True


def test_offline_overlap_rejects_external_carried_state() -> None:
    class _IdentityModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(low_res_factor=1)
            self.training = False

        def eval(self) -> "_IdentityModel":
            return self

        def train(self, mode: bool = True) -> "_IdentityModel":
            self.training = mode
            return self

        def forward_offline_window(self, inputs: SSMInputs, state):
            return SimpleNamespace(rho_final=inputs.rho_pro), state

    inputs = SSMInputs(rho_pro=torch.ones((1, 6, 1, 1)))
    with pytest.raises(ValueError, match="cannot accept a carried SSM state"):
        _ = refine_sequence_offline(
            _IdentityModel(),
            inputs,
            SSMRuntimeConfig(offline_window_len=4, offline_window_overlap=2),
            ssm_state=[torch.zeros(1)],
        )


def test_train_eval_defaults_include_scene_cut_controls() -> None:
    assert _TRAIN_SCRIPT._DEFAULTS["scene_cut_rho_threshold"] == pytest.approx(0.5)  # noqa: SLF001
    assert _TRAIN_SCRIPT._DEFAULTS["scene_cut_luma_threshold"] == pytest.approx(0.0)  # noqa: SLF001
    assert _EVAL_SCRIPT._DEFAULTS["scene_cut_rho_threshold"] == pytest.approx(0.5)  # noqa: SLF001
    assert _EVAL_SCRIPT._DEFAULTS["scene_cut_luma_threshold"] == pytest.approx(0.0)  # noqa: SLF001


def test_train_defaults_include_checkpoint_regression_guardrails() -> None:
    assert _TRAIN_SCRIPT._DEFAULTS["checkpoint_max_mae_regression"] == pytest.approx(0.02)  # noqa: SLF001
    assert _TRAIN_SCRIPT._DEFAULTS["checkpoint_max_edge_boiling_regression"] == pytest.approx(0.05)  # noqa: SLF001
    assert _TRAIN_SCRIPT._DEFAULTS["checkpoint_max_drift_regression"] == pytest.approx(0.10)  # noqa: SLF001


def test_train_curriculum_applies_hard_phases() -> None:
    base = SSMLossConfig(
        lambda_gt=7.0,
        lambda_temp=7.0,
        lambda_flicker=7.0,
        lambda_anchor=7.0,
        lambda_drift=7.0,
        lambda_smooth=7.0,
        lambda_dyn_spatial=7.0,
        lambda_edge_align=7.0,
        lambda_edge_static=7.0,
    )

    phase1_cfg, phase1_name = _TRAIN_SCRIPT._loss_cfg_for_epoch(  # noqa: SLF001
        base,
        epoch=0,
        curriculum_enable=True,
        warmup_epochs=99,
        temporal_epochs=99,
    )
    assert phase1_name == "phase1_identity"
    assert phase1_cfg.lambda_identity == pytest.approx(1.0)
    assert phase1_cfg.lambda_gt == pytest.approx(0.0)
    assert phase1_cfg.lambda_anchor == pytest.approx(1.0)
    assert phase1_cfg.lambda_mv == pytest.approx(0.0)
    assert phase1_cfg.lambda_flicker == pytest.approx(0.0)
    assert phase1_cfg.lambda_temp == pytest.approx(0.0)

    phase2_cfg, phase2_name = _TRAIN_SCRIPT._loss_cfg_for_epoch(  # noqa: SLF001
        base,
        epoch=5,
        curriculum_enable=True,
        warmup_epochs=0,
        temporal_epochs=0,
    )
    assert phase2_name == "phase2_temporal_stability"
    assert phase2_cfg.lambda_identity == pytest.approx(0.0)
    assert phase2_cfg.lambda_gt == pytest.approx(0.0)
    assert phase2_cfg.lambda_anchor == pytest.approx(1.0)
    assert phase2_cfg.lambda_mv == pytest.approx(0.0)
    assert phase2_cfg.lambda_flicker == pytest.approx(1.0)
    assert phase2_cfg.lambda_temp == pytest.approx(1.0)
    assert phase2_cfg.lambda_smooth == pytest.approx(0.0)
    assert phase2_cfg.lambda_drift == pytest.approx(0.0)

    phase2b_cfg, _ = _TRAIN_SCRIPT._loss_cfg_for_epoch(  # noqa: SLF001
        base,
        epoch=9,
        curriculum_enable=True,
        warmup_epochs=0,
        temporal_epochs=0,
    )
    assert phase2b_cfg.lambda_gt == pytest.approx(0.5)
    assert phase2b_cfg.lambda_mv == pytest.approx(0.0)

    phase3_cfg, phase3_name = _TRAIN_SCRIPT._loss_cfg_for_epoch(  # noqa: SLF001
        base,
        epoch=10,
        curriculum_enable=True,
        warmup_epochs=0,
        temporal_epochs=0,
    )
    assert phase3_name == "phase3_full_refinement"
    assert phase3_cfg.lambda_identity == pytest.approx(0.0)
    assert phase3_cfg.lambda_gt == pytest.approx(0.2)
    assert phase3_cfg.lambda_anchor == pytest.approx(1.0)
    assert phase3_cfg.lambda_mv == pytest.approx(0.0)
    assert phase3_cfg.lambda_flicker == pytest.approx(1.0)
    assert phase3_cfg.lambda_temp == pytest.approx(1.0)
    assert phase3_cfg.lambda_smooth == pytest.approx(0.1)
    assert phase3_cfg.lambda_drift == pytest.approx(0.1)
    assert phase3_cfg.lambda_edge_static == pytest.approx(0.05)
    assert phase3_cfg.lambda_dyn_spatial == pytest.approx(0.5)


def test_train_curriculum_can_be_disabled() -> None:
    base = SSMLossConfig(
        lambda_gt=0.9,
        lambda_temp=1.7,
        lambda_flicker=1.3,
        lambda_anchor=0.4,
    )
    cfg, stage = _TRAIN_SCRIPT._loss_cfg_for_epoch(  # noqa: SLF001
        base,
        epoch=3,
        curriculum_enable=False,
        warmup_epochs=5,
        temporal_epochs=5,
    )
    assert stage == "full"
    assert cfg.lambda_gt == pytest.approx(base.lambda_gt)
    assert cfg.lambda_temp == pytest.approx(base.lambda_temp)
    assert cfg.lambda_flicker == pytest.approx(base.lambda_flicker)
    assert cfg.lambda_anchor == pytest.approx(base.lambda_anchor)


def test_train_streaming_cfg_disables_runtime_f_flicker_recompute() -> None:
    args = SimpleNamespace(
        confidence_subdir="pred",
        confidence_prefix="mono",
        covis_sharp_beta=0.5,
        prefer_precomputed_covis_sharp=False,
        rho_diff_scale=0.1,
        rho_diff_scale_per_second=3.0,
        input_fps=30.0,
        use_precomputed_ssm=True,
        r_warp_downsample="bilinear",
        r_warp_percentile=0.9,
        r_warp_multiscale_pool="max_pool",
    )
    cfg = _TRAIN_SCRIPT._make_streaming_cfg(  # noqa: SLF001
        args,
        window_len=16,
        low_res_factor=4,
    )
    assert cfg.recompute_f_flicker_with_runtime_covis is False


def test_training_overlap_windows_never_receive_carried_state() -> None:
    state = [torch.ones(1)]
    assert (
        _TRAIN_SCRIPT._state_for_training_window(  # noqa: SLF001
            state,
            window_overlap=4,
        )
        is None
    )
    assert (
        _TRAIN_SCRIPT._state_for_training_window(  # noqa: SLF001
            state,
            window_overlap=0,
        )
        is state
    )


def test_validation_can_force_non_overlapping_independent_windows() -> None:
    args = SimpleNamespace(
        window_overlap=4,
        confidence_subdir="pred",
        confidence_prefix="mono",
        covis_sharp_beta=0.5,
        prefer_precomputed_covis_sharp=False,
        rho_diff_scale=0.1,
        rho_diff_scale_per_second=1.0,
        input_fps=10.0,
        use_precomputed_ssm=True,
        r_warp_downsample="bilinear",
        r_warp_percentile=0.9,
        r_warp_multiscale_pool="max_pool",
    )
    cfg = _TRAIN_SCRIPT._make_streaming_cfg(  # noqa: SLF001
        args,
        window_len=16,
        low_res_factor=4,
        force_window_overlap=0,
    )
    assert cfg.window_overlap == 0
    assert cfg.stride == 16


def test_confidence_precompute_manifest_requires_explicit_dirs(tmp_path: Path) -> None:
    manifest = tmp_path / "confidence_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "meta": {"schema_version": CONFIDENCE_MANIFEST_SCHEMA_VERSION},
                "sequences": [
                    {
                        "name": "seq0",
                        "rgb_dir": "/tmp/seq0/image",
                        "depthpro_dir": "/tmp/seq0/depthpro",
                        "prefix": "mono",
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="missing required field 'confidence_dir'"):
        _ = _CONF_PRECOMP_SCRIPT._parse_manifest(manifest)  # noqa: SLF001


def test_confidence_precompute_manifest_uses_explicit_confidence_dir(tmp_path: Path) -> None:
    manifest = tmp_path / "confidence_manifest.json"
    expected_conf_dir = tmp_path / "seq0" / "confidence"
    expected_mc_dir = tmp_path / "seq0" / "confidence" / "mc"
    expected_mprev_dir = tmp_path / "seq0" / "geometry" / "maps_prev"
    expected_mnext_dir = tmp_path / "seq0" / "geometry" / "maps_next"
    meta_dir = expected_conf_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    np.save(meta_dir / "mono_m_scale.npy", np.array([1.0], dtype=np.float32))
    np.save(meta_dir / "mono_u_scale.npy", np.array([2.0], dtype=np.float32))
    manifest.write_text(
        json.dumps(
            {
                "meta": {"schema_version": CONFIDENCE_MANIFEST_SCHEMA_VERSION},
                "sequences": [
                    {
                        "name": "seq0",
                        "rgb_dir": "/tmp/seq0/image",
                        "depthpro_dir": "/tmp/seq0/depthpro",
                        "confidence_dir": str(expected_conf_dir),
                        "mc_dir": str(expected_mc_dir),
                        "mprev_dir": str(expected_mprev_dir),
                        "mnext_dir": str(expected_mnext_dir),
                        "prefix": "mono",
                    }
                ],
            }
        )
    )
    specs = _CONF_PRECOMP_SCRIPT._parse_manifest(manifest)  # noqa: SLF001
    assert len(specs) == 1
    assert specs[0].confidence_dir == expected_conf_dir
    assert specs[0].mc_dir == expected_mc_dir
    assert specs[0].mprev_dir == expected_mprev_dir
    assert specs[0].mnext_dir == expected_mnext_dir
    assert specs[0].m_scale == pytest.approx(1.0)
    assert specs[0].u_scale == pytest.approx(2.0)


def test_precompute_inputs_load_conf_rejects_invalid_probability_map(tmp_path: Path) -> None:
    np.save(tmp_path / "mono_c_depth_000000.npy", np.full((4, 4), 1.2, dtype=np.float32))
    with pytest.raises(ValueError, match="must be in \\[0,1\\]"):
        _ = load_conf(tmp_path, "mono", "c_depth", 0)


def test_refined_depth_confidence_is_strict_calibrated_conjunction() -> None:
    metric_safe = torch.tensor([[[[1.0, 0.8], [0.5, 0.0]]]])
    temporal_support = torch.tensor([[[[0.5, 0.25], [1.0, 1.0]]]])

    confidence = refined_depth_confidence(metric_safe, temporal_support)

    torch.testing.assert_close(
        confidence,
        torch.tensor([[[[0.5, 0.2], [0.5, 0.0]]]]),
        rtol=0.0,
        atol=0.0,
    )


def test_guardrail_with_baseline_handles_missing_metrics() -> None:
    ok, limit = _TRAIN_SCRIPT._guardrail_with_baseline(  # noqa: SLF001
        None,
        1.0,
        max_regression=0.1,
    )
    assert ok is True
    assert limit is None


def test_guardrail_with_baseline_enforces_relative_limit() -> None:
    ok, limit = _TRAIN_SCRIPT._guardrail_with_baseline(  # noqa: SLF001
        1.06,
        1.0,
        max_regression=0.05,
    )
    assert ok is False
    assert limit == pytest.approx(1.05)


@pytest.mark.parametrize(
    ("module", "parser_name", "script_name"),
    [
        (_TRAIN_SCRIPT, "parse_args", "train_ssm_refiner_streaming.py"),
        (_EVAL_SCRIPT, "parse_args", "eval_ssm_refiner.py"),
        (
            _load_script_module(
                "scripts/refiner_ssm/precompute_ssm_corpus.py",
                "precompute_ssm_corpus_bugfix_script",
            ),
            "_parse_args",
            "precompute_ssm_corpus.py",
        ),
    ],
)
def test_ssm_config_parsers_reject_unknown_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    parser_name: str,
    script_name: str,
) -> None:
    cfg_path = tmp_path / "unknown_keys.json"
    cfg_path.write_text('{"unknown_key": 1}')
    monkeypatch.setattr(sys, "argv", [script_name, "--config", str(cfg_path)])
    parser = getattr(module, parser_name)
    with pytest.raises(SystemExit, match="Unknown config keys"):
        parser()


@pytest.mark.parametrize(
    ("module", "parser_name", "script_name", "legacy_key"),
    [
        (_TRAIN_SCRIPT, "parse_args", "train_ssm_refiner_streaming.py", "confidence_calibration"),
        (_TRAIN_SCRIPT, "parse_args", "train_ssm_refiner_streaming.py", "calibrate_pred_eu"),
        (_EVAL_SCRIPT, "parse_args", "eval_ssm_refiner.py", "confidence_calibration"),
        (_EVAL_SCRIPT, "parse_args", "eval_ssm_refiner.py", "calibrate_pred_eu"),
    ],
)
def test_ssm_config_parsers_reject_removed_calibration_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    parser_name: str,
    script_name: str,
    legacy_key: str,
) -> None:
    cfg_path = tmp_path / f"legacy_{legacy_key}.json"
    cfg_path.write_text(json.dumps({legacy_key: None}))
    monkeypatch.setattr(sys, "argv", [script_name, "--config", str(cfg_path)])
    parser = getattr(module, parser_name)
    with pytest.raises(SystemExit, match="Unknown config keys"):
        parser()


def test_train_raises_when_val_manifest_path_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = SimpleNamespace(
        checkpoint_metric="temporal_stability_mc",
        state_decay=0.0,
        state_decay_interval=0,
        state_reset_interval=0,
        scene_cut_rho_threshold=0.0,
        scene_cut_luma_threshold=0.0,
        seed=0,
        device="cpu",
        val_manifest=tmp_path / "missing_val_manifest.json",
    )
    monkeypatch.setattr(_TRAIN_SCRIPT, "parse_args", lambda: args)
    monkeypatch.setattr(
        _TRAIN_SCRIPT,
        "_build_sequences",
        lambda _args: [SimpleNamespace(name="seq0")],
    )
    monkeypatch.setattr(
        _TRAIN_SCRIPT,
        "_resolve_cuda_device",
        lambda _device_arg: torch.device("cpu"),
    )

    with pytest.raises(SystemExit, match="Validation manifest not found"):
        _TRAIN_SCRIPT.main()


def test_eval_requires_full_sequence_contract(tmp_path: Path) -> None:
    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        depth_gt_dir=None,
        geometry_dir=None,
        K_path=None,
        poses_path=None,
        prefix="mono",
    )
    with pytest.raises(SystemExit, match="missing required field 'depth_gt_dir'"):
        _EVAL_SCRIPT._validate_eval_sequence_contract(  # noqa: SLF001
            seq,
            use_precomputed_ssm=False,
        )


def test_aux_scripts_restore_model_config_from_checkpoint() -> None:
    ckpt_cfg = SSMRefinerConfig(low_res_factor=8, c_final_floor=0.6)
    for module in (_DETERMINISM_SCRIPT, _BENCHMARK_SCRIPT):
        restored = module._model_config_from_checkpoint({"config": ckpt_cfg})  # noqa: SLF001
        assert restored.low_res_factor == 8
        assert restored.c_final_floor == pytest.approx(0.6)
    assert ckpt_cfg.low_res_factor == 8
    assert ckpt_cfg.c_final_floor == pytest.approx(0.6)


def test_build_inputs_uses_conf_covis_sharp_for_gating() -> None:
    rho = torch.ones((1, 2, 2, 2), dtype=torch.float32)
    zeros = torch.zeros_like(rho)
    ones = torch.ones_like(rho)
    batch = {
        "rho_pro": rho,
        "conf_depth": ones,
        "conf_covis_sharp": ones,
        "err_u": zeros,
        "f_flicker": zeros,
    }
    inputs = build_inputs_from_batch(batch)
    torch.testing.assert_close(inputs.conf_covis_sharp, ones, rtol=0.0, atol=0.0)


def test_build_inputs_allows_missing_conf_covis_sharp() -> None:
    rho = torch.ones((1, 2, 2, 2), dtype=torch.float32)
    zeros = torch.zeros_like(rho)
    batch = {
        "rho_pro": rho,
        "conf_depth": zeros,
        "err_u": zeros,
        "f_flicker": zeros,
    }
    inputs = build_inputs_from_batch(batch)
    assert inputs.conf_covis_sharp is None


def _canonical_pack_channels(*, zeros: torch.Tensor, ones: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "z_u_risk": zeros,
        "support": ones,
        "r_temporal": zeros,
        "r_temporal_max": zeros,
        "valid_prev": ones,
        "valid_next": ones,
        "m_dyn": zeros,
    }


def test_model_pack_inputs_requires_r_warp_features() -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            spatial_layers=1,
            temporal_embed_dim=8,
            temporal_depth=1,
            patch_size=2,
            ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
            guided_upsample_mode="bilinear",
        )
    )
    zeros = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
    ones = torch.ones_like(zeros)
    canonical = _canonical_pack_channels(zeros=zeros, ones=ones)
    canonical.pop("r_temporal")
    inputs = SSMInputs(
        rho_pro=zeros,
        conf_depth=zeros,
        conf_covis_sharp=zeros,
        err_u=zeros,
        f_flicker=zeros,
        rgb=torch.zeros((1, 2, 3, 4, 4), dtype=torch.float32),
        u_scale=torch.tensor(1.0, dtype=torch.float32),
        **canonical,
    )
    with pytest.raises(ValueError, match="r_temporal is required"):
        _ = model._pack_inputs(inputs)  # noqa: SLF001


def test_model_pack_inputs_ignores_unused_confidence_maps() -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            spatial_layers=1,
            temporal_embed_dim=8,
            temporal_depth=1,
            patch_size=2,
            ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
            guided_upsample_mode="bilinear",
        )
    )
    zeros = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
    ones = torch.ones_like(zeros)
    inputs = SSMInputs(
        rho_pro=zeros,
        conf_depth=torch.full_like(zeros, 1.1),
        conf_covis_sharp=zeros,
        err_u=zeros,
        f_flicker=zeros,
        rgb=torch.zeros((1, 2, 3, 4, 4), dtype=torch.float32),
        u_scale=torch.tensor(1.0, dtype=torch.float32),
        **_canonical_pack_channels(zeros=zeros, ones=ones),
    )
    x_low, _ = model._pack_inputs(inputs)  # noqa: SLF001
    assert x_low.shape[2] == model.config.in_channels


def test_model_pack_inputs_does_not_require_u_scale() -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            spatial_layers=1,
            temporal_embed_dim=8,
            temporal_depth=1,
            patch_size=2,
            ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
            guided_upsample_mode="bilinear",
        )
    )
    zeros = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
    ones = torch.ones_like(zeros)
    inputs = SSMInputs(
        rho_pro=zeros,
        conf_depth=zeros,
        conf_covis_sharp=zeros,
        err_u=zeros,
        f_flicker=zeros,
        rgb=torch.zeros((1, 2, 3, 4, 4), dtype=torch.float32),
        u_scale=torch.tensor(0.0, dtype=torch.float32),
        **_canonical_pack_channels(zeros=zeros, ones=ones),
    )
    x_low, _ = model._pack_inputs(inputs)  # noqa: SLF001
    assert x_low.shape[2] == model.config.in_channels


def test_model_pack_inputs_normalizes_rho_with_log_zscore() -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            spatial_layers=1,
            temporal_embed_dim=8,
            temporal_depth=1,
            patch_size=2,
            ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
            guided_upsample_mode="bilinear",
            low_res_factor=1,
            rho_log_mean=0.0,
            rho_log_std=1.0,
            rho_log_eps=1e-6,
        )
    )
    rho = torch.tensor(
        [[[[0.0, 2.0], [4.0, 6.0]], [[1.0, 3.0], [5.0, 7.0]]]],
        dtype=torch.float32,
    )
    ones = torch.ones_like(rho)
    zeros = torch.zeros_like(rho)
    inputs = SSMInputs(
        rho_pro=rho,
        conf_depth=ones,
        conf_covis_sharp=ones,
        err_u=zeros,
        f_flicker=zeros,
        rgb=torch.zeros((1, 2, 3, 2, 2), dtype=torch.float32),
        u_scale=torch.tensor(1.0, dtype=torch.float32),
        **_canonical_pack_channels(zeros=zeros, ones=ones),
    )
    x_low, _ = model._pack_inputs(inputs)  # noqa: SLF001
    expected = torch.log(rho + 1e-6)
    torch.testing.assert_close(x_low[:, :, 0], expected, rtol=0.0, atol=1e-6)


def test_model_pack_inputs_uses_max_pool_for_boundary_mask_guidance() -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            spatial_layers=1,
            temporal_embed_dim=8,
            temporal_depth=1,
            patch_size=2,
            ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
            guided_upsample_mode="convex",
            low_res_factor=2,
        )
    )
    rho = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    ones = torch.ones_like(rho)
    zeros = torch.zeros_like(rho)
    b_covis = torch.tensor(
        [
            [
                [
                    [1.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ]
        ],
        dtype=torch.float32,
    )
    inputs = SSMInputs(
        rho_pro=rho,
        conf_depth=ones,
        conf_covis_sharp=ones,
        b_covis=b_covis,
        err_u=zeros,
        f_flicker=zeros,
        rgb=torch.zeros((1, 1, 3, 4, 4), dtype=torch.float32),
        u_scale=torch.tensor(1.0, dtype=torch.float32),
        **_canonical_pack_channels(zeros=zeros, ones=ones),
    )
    _, pack = model._pack_inputs(inputs)  # noqa: SLF001
    b_covis_low = pack["b_covis_low"]
    assert b_covis_low is not None
    expected_low = F.adaptive_max_pool2d(b_covis.reshape(1, 1, 4, 4), output_size=(2, 2)).reshape(
        1, 1, 1, 2, 2
    )
    torch.testing.assert_close(b_covis_low, expected_low, rtol=0.0, atol=0.0)
    torch.testing.assert_close(b_covis_low, torch.ones_like(b_covis_low), rtol=0.0, atol=0.0)


def test_model_pack_inputs_concats_highfreq_and_boundary_mask_guidance() -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            spatial_layers=1,
            temporal_embed_dim=8,
            temporal_depth=1,
            patch_size=2,
            ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
            guided_upsample_mode="convex",
            low_res_factor=2,
            mask_use_highres_guidance=True,
            mask_include_b_covis_guidance=True,
        )
    )
    rho = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    ones = torch.ones_like(rho)
    zeros = torch.zeros_like(rho)
    luma = torch.tensor(
        [
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ]
        ],
        dtype=torch.float32,
    )
    b_covis = torch.tensor(
        [
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ]
        ],
        dtype=torch.float32,
    )
    inputs = SSMInputs(
        rho_pro=rho,
        conf_depth=ones,
        conf_covis_sharp=ones,
        b_covis=b_covis,
        err_u=zeros,
        f_flicker=zeros,
        luma=luma,
        u_scale=torch.tensor(1.0, dtype=torch.float32),
        **_canonical_pack_channels(zeros=zeros, ones=ones),
    )
    _, pack = model._pack_inputs(inputs)  # noqa: SLF001
    mask_guidance = pack["mask_guidance_low"]
    hf_guidance = pack["hf_guidance_low"]
    b_covis_low = pack["b_covis_low"]
    assert mask_guidance is not None
    assert hf_guidance is not None
    assert b_covis_low is not None
    assert tuple(mask_guidance.shape) == (1, 1, 4, 2, 2)
    expected = torch.cat([hf_guidance, b_covis_low], dim=2)
    torch.testing.assert_close(mask_guidance, expected, rtol=0.0, atol=0.0)


def test_convex_mask_head_guidance_channel_contract() -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            spatial_layers=1,
            temporal_embed_dim=8,
            temporal_depth=1,
            patch_size=2,
            ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
            guided_upsample_mode="convex",
            mask_use_highres_guidance=True,
            mask_include_b_covis_guidance=False,
        )
    )
    assert model.residual_head.mask_guidance_channels == 8


def test_model_forward_ignores_c_final_for_soft_anchoring() -> None:
    if not torch.cuda.is_available():
        pytest.skip("VideoMamba forward test requires CUDA kernels.", allow_module_level=False)
    device = torch.device("cuda")
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            spatial_layers=1,
            temporal_embed_dim=8,
            temporal_depth=1,
            patch_size=1,
            ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
            guided_upsample_mode="bilinear",
            low_res_factor=1,
        )
    ).to(device).eval()
    rho = torch.ones((1, 2, 2, 2), dtype=torch.float32, device=device)
    ones = torch.ones_like(rho)
    zeros = torch.zeros_like(rho)
    common_kwargs = dict(
        rho_pro=rho,
        conf_depth=ones,
        conf_covis_sharp=ones,
        err_u=zeros,
        f_flicker=zeros,
        rgb=torch.zeros((1, 2, 3, 2, 2), dtype=torch.float32, device=device),
        u_scale=torch.tensor(1.0, dtype=torch.float32, device=device),
        **_canonical_pack_channels(zeros=zeros, ones=ones),
    )
    with torch.no_grad():
        out_zero = model(SSMInputs(**common_kwargs, c_final=zeros)).rho_final
        out_one = model(SSMInputs(**common_kwargs, c_final=ones)).rho_final
    torch.testing.assert_close(out_zero, out_one, rtol=0.0, atol=1e-6)


def test_determinism_loader_requires_precomputed_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires use_precomputed_ssm=True"):
        _DETERMINISM_SCRIPT._load_batch(  # noqa: SLF001
            seq_dir=tmp_path,
            confidence_subdir="pred",
            use_precomputed_ssm=False,
            r_warp_downsample="bilinear",
            r_warp_percentile=0.9,
            r_warp_multiscale_pool="max_pool",
            device=torch.device("cpu"),
            low_res_factor=4,
        )


def test_determinism_loader_requires_precomputed_ssm_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="requires seq/refiner_ssm"):
        _DETERMINISM_SCRIPT._load_batch(  # noqa: SLF001
            seq_dir=tmp_path,
            confidence_subdir="pred",
            use_precomputed_ssm=True,
            r_warp_downsample="bilinear",
            r_warp_percentile=0.9,
            r_warp_multiscale_pool="max_pool",
            device=torch.device("cpu"),
            low_res_factor=4,
        )


def test_determinism_loader_enforces_temporal_feature_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "refiner_ssm").mkdir(parents=True, exist_ok=True)
    np.save(tmp_path / "K.npy", np.eye(3, dtype=np.float32))
    np.save(tmp_path / "poses.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0))
    captured: dict[str, object] = {}

    class _DummyDataset:
        def __init__(self, _seq, cfg) -> None:
            captured["cfg"] = cfg

        def __getitem__(self, _idx: int) -> dict[str, torch.Tensor]:
            zeros = torch.zeros((2, 4, 4), dtype=torch.float32)
            return {
                "rho_pro": zeros,
                "conf_depth": zeros,
                "conf_covis_sharp": zeros,
                "err_u": zeros,
                "f_flicker": zeros,
                "r_warp_feat": zeros,
                "r_warp_feat_low": zeros,
                "r_warp_raw": zeros,
                "r_warp_raw_low": zeros,
                "u_scale": torch.tensor(1.0, dtype=torch.float32),
            }

    monkeypatch.setattr(_DETERMINISM_SCRIPT, "SSMClipDataset", _DummyDataset)
    _ = _DETERMINISM_SCRIPT._load_batch(  # noqa: SLF001
        seq_dir=tmp_path,
        confidence_subdir="pred",
        use_precomputed_ssm=True,
        r_warp_downsample="bilinear",
        r_warp_percentile=0.9,
        r_warp_multiscale_pool="max_pool",
        device=torch.device("cpu"),
        low_res_factor=4,
    )
    cfg = captured["cfg"]
    assert getattr(cfg, "strict_refiner_pack") is True
    assert getattr(cfg, "compute_r_warp") is True
    assert getattr(cfg, "compute_f_flicker") is True
    assert getattr(cfg, "recompute_f_flicker_with_runtime_covis") is False
    assert not hasattr(cfg, "allow_r_warp_hat_fallback")


def test_determinism_loader_disables_runtime_f_flicker_recompute_in_precomputed_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "refiner_ssm").mkdir(parents=True, exist_ok=True)
    captured: dict[str, object] = {}

    class _DummyDataset:
        def __init__(self, _seq, cfg) -> None:
            captured["cfg"] = cfg

        def __getitem__(self, _idx: int) -> dict[str, torch.Tensor]:
            zeros = torch.zeros((2, 4, 4), dtype=torch.float32)
            return {
                "rho_pro": zeros,
                "conf_depth": zeros,
                "conf_covis_sharp": zeros,
                "err_u": zeros,
                "f_flicker": zeros,
                "r_warp_feat": zeros,
                "r_warp_feat_low": zeros,
                "r_warp_raw": zeros,
                "r_warp_raw_low": zeros,
                "u_scale": torch.tensor(1.0, dtype=torch.float32),
            }

    monkeypatch.setattr(_DETERMINISM_SCRIPT, "SSMClipDataset", _DummyDataset)
    _ = _DETERMINISM_SCRIPT._load_batch(  # noqa: SLF001
        seq_dir=tmp_path,
        confidence_subdir="pred",
        use_precomputed_ssm=True,
        r_warp_downsample="bilinear",
        r_warp_percentile=0.9,
        r_warp_multiscale_pool="max_pool",
        device=torch.device("cpu"),
        low_res_factor=4,
    )
    cfg = captured["cfg"]
    assert getattr(cfg, "strict_refiner_pack") is True
    assert getattr(cfg, "recompute_f_flicker_with_runtime_covis") is False
    assert not hasattr(cfg, "allow_r_warp_hat_fallback")


def test_benchmark_sequence_contract_requires_r_warp_sources() -> None:
    seq = SSMSequence(
        name="seq0",
        rgb_dir=Path("/tmp/rgb"),
        depthpro_dir=Path("/tmp/depthpro"),
        confidence_dir=Path("/tmp/conf"),
        prefix="mono",
    )
    with pytest.raises(SystemExit, match="requires either geometry"):
        _BENCHMARK_SCRIPT._validate_sequence_contract(  # noqa: SLF001
            seq,
            use_precomputed_ssm=False,
            confidence_subdir="pred",
            require_quality_targets=False,
        )
    with pytest.raises(SystemExit, match="missing required field 'ssm_dir'"):
        _BENCHMARK_SCRIPT._validate_sequence_contract(  # noqa: SLF001
            seq,
            use_precomputed_ssm=True,
            confidence_subdir="pred",
            require_quality_targets=False,
        )


def test_benchmark_sequence_contract_requires_quality_artifacts(tmp_path: Path) -> None:
    k_path = tmp_path / "K.npy"
    poses_path = tmp_path / "poses.npy"
    np.save(k_path, np.eye(3, dtype=np.float32))
    np.save(poses_path, np.repeat(np.eye(4, dtype=np.float32)[None], 1, axis=0))
    seq = SSMSequence(
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        K_path=k_path,
        poses_path=poses_path,
        prefix="mono",
    )
    with pytest.raises(SystemExit, match="missing required field 'depth_gt_dir'"):
        _BENCHMARK_SCRIPT._validate_sequence_contract(  # noqa: SLF001
            seq,
            use_precomputed_ssm=False,
            confidence_subdir="pred",
            require_quality_targets=True,
        )


def test_train_chunk_rollout_matches_full_grad_when_detach_disabled() -> None:
    class _TinyStateModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.config = SimpleNamespace(c_final_floor=0.0)

        def forward_streaming(self, inputs, state):
            rho = inputs.rho_pro
            if state is None:
                state = torch.zeros((rho.shape[0], 1, 1, 1), dtype=rho.dtype, device=rho.device)
            outs = []
            next_state = state
            for t in range(rho.shape[1]):
                next_state = next_state + self.scale * rho[:, t : t + 1, :1, :1]
                outs.append(rho[:, t : t + 1] + next_state)
            rho_out = torch.cat(outs, dim=1)
            delta = torch.zeros_like(rho_out).unsqueeze(2)
            return SimpleNamespace(rho_final=rho_out, delta_rho_up=delta), next_state

        def forward_offline_window(self, inputs, state):
            return self.forward_streaming(inputs, state)

    def _batch() -> dict[str, torch.Tensor]:
        rho = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2)
        zeros = torch.zeros_like(rho)
        return {
            "rho_pro": rho,
            "conf_depth": zeros,
            "conf_covis_sharp": zeros,
            "err_u": zeros,
            "f_flicker": zeros,
        }

    def _grad_for(chunk_len: int, detach_state_between_chunks: bool) -> float:
        model = _TinyStateModel()
        runtime_cfg = SSMRuntimeConfig(
            scene_cut_rho_threshold=0.0,
            scene_cut_luma_threshold=0.0,
        )
        rho_chunks, _, _ = _TRAIN_SCRIPT._forward_streaming_train_chunks(  # noqa: SLF001
            model=model,
            batch=_batch(),
            state=None,
            start_idx=0,
            chunk_len=chunk_len,
            runtime_cfg=runtime_cfg,
            state_decay=0.0,
            state_decay_interval=0,
            state_reset_interval=0,
            detach_state_between_chunks=detach_state_between_chunks,
            autocast_ctx=contextlib.nullcontext(),
        )
        loss = torch.cat(rho_chunks, dim=1)[:, -1].sum()
        loss.backward()
        assert model.scale.grad is not None
        return float(model.scale.grad.item())

    grad_full = _grad_for(chunk_len=4, detach_state_between_chunks=False)
    grad_chunk_connected = _grad_for(chunk_len=2, detach_state_between_chunks=False)
    grad_chunk_detached = _grad_for(chunk_len=2, detach_state_between_chunks=True)

    assert grad_chunk_connected == pytest.approx(grad_full, rel=1e-6, abs=1e-6)
    assert grad_chunk_detached != pytest.approx(grad_full, rel=1e-4, abs=1e-4)


def test_train_streaming_chunks_reset_state_on_scene_cut_threshold() -> None:
    class _StateAccumulator(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(c_final_floor=0.0)

        def forward_streaming(self, inputs: SSMInputs, state):
            rho = inputs.rho_pro
            if state is None:
                state = torch.zeros(
                    (rho.shape[0], 1, rho.shape[2], rho.shape[3]),
                    device=rho.device,
                )
            state_val = state
            outs = []
            for _ in range(rho.shape[1]):
                state_val = state_val + 1.0
                outs.append(state_val[:, 0])
            rho_out = torch.stack(outs, dim=1)
            delta = torch.zeros_like(rho_out).unsqueeze(2)
            return SimpleNamespace(rho_final=rho_out, delta_rho_up=delta), state_val

        def forward_offline_window(self, inputs: SSMInputs, state):
            return self.forward_streaming(inputs, state)

    rho = (
        torch.tensor([0.0, 0.0, 10.0, 10.0], dtype=torch.float32)
        .view(1, 4, 1, 1)
        .expand(1, 4, 2, 2)
    )
    zeros = torch.zeros_like(rho)
    batch = {
        "rho_pro": rho,
        "conf_depth": zeros,
        "conf_covis_sharp": zeros,
        "err_u": zeros,
        "f_flicker": zeros,
    }
    runtime_cfg = SSMRuntimeConfig(
        scene_cut_rho_threshold=1.0,
        scene_cut_luma_threshold=0.0,
    )
    model = _StateAccumulator()
    rho_chunks, _, _ = _TRAIN_SCRIPT._forward_streaming_train_chunks(  # noqa: SLF001
        model=model,
        batch=batch,
        state=None,
        start_idx=0,
        chunk_len=4,
        runtime_cfg=runtime_cfg,
        state_decay=0.0,
        state_decay_interval=0,
        state_reset_interval=0,
        detach_state_between_chunks=False,
        autocast_ctx=contextlib.nullcontext(),
    )
    rho_out = torch.cat(rho_chunks, dim=1)
    expected = torch.tensor([1.0, 2.0, 1.0, 2.0]).view(1, 4, 1, 1).expand_as(rho_out)
    torch.testing.assert_close(rho_out, expected, rtol=0.0, atol=0.0)


def test_train_streaming_chunk_plan_marks_temporal_boundaries() -> None:
    runtime_cfg = SSMRuntimeConfig(
        scene_cut_rho_threshold=0.0,
        scene_cut_luma_threshold=0.0,
    )
    plan = _TRAIN_SCRIPT._build_streaming_chunk_plan(  # noqa: SLF001
        start_idx=0,
        time=4,
        chunk_len=4,
        runtime_cfg=runtime_cfg,
        state_decay_interval=0,
        state_reset_interval=0,
        scene_cut_boundaries=[2],
    )
    invalid = _TRAIN_SCRIPT._invalid_transition_indices_for_plan(  # noqa: SLF001
        plan,
        time=4,
    )
    assert invalid == [2]
    assert _TRAIN_SCRIPT._plan_ends_with_state_reset(plan, time=4) is False  # noqa: SLF001

    reset_plan = _TRAIN_SCRIPT._build_streaming_chunk_plan(  # noqa: SLF001
        start_idx=0,
        time=4,
        chunk_len=4,
        runtime_cfg=runtime_cfg,
        state_decay_interval=0,
        state_reset_interval=4,
        scene_cut_boundaries=[],
    )
    assert _TRAIN_SCRIPT._plan_ends_with_state_reset(reset_plan, time=4) is True  # noqa: SLF001


def test_train_boundary_temporal_losses_cover_window_edges() -> None:
    cfg = SSMLossConfig(
        lambda_temp=1.0,
        lambda_flicker=0.0,
        lambda_anchor=0.0,
        lambda_drift=0.0,
        lambda_smooth=0.0,
        lambda_edge_align=0.0,
        lambda_edge_static=0.0,
    )
    bsz, time, height, width = 1, 1, 2, 2
    rho_final = torch.full((bsz, time, height, width), 2.0)
    rho_gt = torch.ones_like(rho_final)
    depth_gt = torch.ones_like(rho_final)
    poses = torch.eye(4).view(1, 1, 4, 4).repeat(bsz, time, 1, 1)
    K = torch.eye(3).view(1, 3, 3)
    m_covis_prev = torch.ones(bsz, time, height, width)
    m_gt = torch.ones_like(m_covis_prev)
    losses = {
        "gt": rho_final.new_tensor(0.0),
        "temp": rho_final.new_tensor(0.0),
        "flicker_mc": rho_final.new_tensor(0.0),
        "anchor_total": rho_final.new_tensor(0.0),
        "res_gate": rho_final.new_tensor(0.0),
        "drift": rho_final.new_tensor(0.0),
        "smooth": rho_final.new_tensor(0.0),
        "edge_align": rho_final.new_tensor(0.0),
        "edge_static": rho_final.new_tensor(0.0),
        "total": rho_final.new_tensor(0.0),
    }
    prev_ctx = {
        "rho_final_last": torch.ones(bsz, height, width),
        "rho_gt_last": torch.ones(bsz, height, width),
        "depth_gt_last": torch.ones(bsz, height, width),
        "pose_last": torch.eye(4).view(1, 4, 4).repeat(bsz, 1, 1),
    }
    u = torch.arange(width, dtype=torch.float32).view(1, 1, width).expand(1, height, width)
    v = torch.arange(height, dtype=torch.float32).view(1, height, 1).expand(1, height, width)
    valid = torch.ones((1, height, width), dtype=torch.float32)
    m_map = torch.stack([u, v, valid], dim=1).unsqueeze(1)
    batch = {
        "depth_gt": depth_gt,
        "poses": poses,
        "K": K,
        "m_covis_prev": m_covis_prev,
        "m_gt": m_gt,
        "M_prev": m_map,
        "M_next": m_map,
    }

    out = _TRAIN_SCRIPT._apply_boundary_temporal_losses(  # noqa: SLF001
        losses=losses,
        rho_final=rho_final,
        rho_gt=rho_gt,
        batch=batch,
        loss_cfg=cfg,
        prev_ctx=prev_ctx,
    )
    assert float(out["temp"].item()) >= 0.5
    assert float(out["total"].item()) == pytest.approx(float(out["temp"].item()))


def test_streaming_metrics_omits_mc_for_zero_denom() -> None:
    metrics = _EVAL_SCRIPT._StreamingMetrics(track_curves=False)  # noqa: SLF001
    bsz, time, height, width = 1, 2, 4, 4
    rho = torch.ones(bsz, time, height, width)
    depth = torch.ones_like(rho)
    poses = torch.eye(4).view(1, 1, 4, 4).repeat(bsz, time, 1, 1)
    K = torch.eye(3).view(1, 3, 3)
    mask = torch.zeros_like(rho)
    covis = torch.zeros_like(rho)
    metrics.update(
        rho,
        poses=poses,
        K=K,
        depth_ref=depth,
        mask=mask,
        m_covis_prev=covis,
    )
    finalized = metrics.finalize()
    assert "temporal_stability_mc" not in finalized


def test_benchmark_manual_streaming_requires_luma_or_rgb_for_luma_scene_cut() -> None:
    class _DummyStreamingModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(low_res_factor=1)
            self.training = False

        def train(self, mode: bool = True) -> "_DummyStreamingModel":
            self.training = mode
            return self

        def init_ssm_state(
            self,
            batch_size: int,
            low_res_shape: tuple[int, int],
            *,
            device: torch.device,
            dtype: torch.dtype,
        ) -> list[torch.Tensor]:
            h, w = low_res_shape
            return [torch.zeros((batch_size, 1, h, w), device=device, dtype=dtype)]

        def forward_streaming(
            self,
            inputs: SSMInputs,
            state: list[torch.Tensor],
        ) -> tuple[SimpleNamespace, list[torch.Tensor]]:
            return SimpleNamespace(rho_final=inputs.rho_pro), state

        def forward_offline_window(
            self,
            inputs: SSMInputs,
            state: list[torch.Tensor] | None,
        ) -> tuple[SimpleNamespace, list[torch.Tensor] | None]:
            if state is None:
                return SimpleNamespace(rho_final=inputs.rho_pro), None
            return self.forward_streaming(inputs, state)

    model = _DummyStreamingModel()
    zeros = torch.zeros((1, 4, 2, 2), dtype=torch.float32)
    inputs = SSMInputs(
        rho_pro=zeros,
        conf_depth=zeros,
        conf_covis_sharp=zeros,
        err_u=zeros,
        f_flicker=zeros,
        u_scale=torch.tensor(1.0),
    )
    cfg = SSMRuntimeConfig(
        state_decay=0.0,
        state_decay_interval=0,
        state_reset_interval=0,
        scene_cut_luma_threshold=0.5,
        streaming_chunk_len=4,
    )

    with pytest.raises(ValueError, match="requires luma or rgb"):
        _ = _BENCHMARK_SCRIPT._run_streaming_manual(  # noqa: SLF001
            model,
            inputs,
            cfg,
            train_mode=False,
        )


def test_eval_streaming_resets_state_on_scene_cut_threshold(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depthpro" / "m_gt").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (tmp_path / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    (tmp_path / "refiner_ssm").mkdir(parents=True, exist_ok=True)
    (tmp_path / "depth").mkdir(parents=True, exist_ok=True)
    (tmp_path / "geometry" / "masks").mkdir(parents=True, exist_ok=True)
    (tmp_path / "geometry" / "maps").mkdir(parents=True, exist_ok=True)

    for idx, rho in enumerate((0.0, 0.0, 10.0, 10.0)):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(
            tmp_path / "image" / f"{idx:06d}.png"
        )
        np.save(
            tmp_path / "depthpro" / "invdepth" / f"mono_invdepth_{idx:06d}.npy",
            np.full((4, 4), rho, dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_depth_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_covis_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_c_covis_sharp_bi_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_b_covis_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_e_u_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_z_u_risk_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_support_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_r_temporal_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_r_temporal_max_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_warp_valid_prev_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "confidence" / "labels" / f"mono_warp_valid_next_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "refiner_ssm" / f"mono_f_flicker_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "refiner_ssm" / f"mono_r_warp_raw_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "refiner_ssm" / f"mono_r_warp_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "refiner_ssm" / f"mono_m_dyn_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "refiner_ssm" / f"mono_rho_pro_median_{idx:06d}.npy",
            np.zeros((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "depth" / f"{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "depthpro" / "m_gt" / f"mono_m_gt_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "geometry" / "masks" / f"mono_m_covis_prev_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        np.save(
            tmp_path / "geometry" / "masks" / f"mono_m_covis_next_{idx:06d}.npy",
            np.ones((4, 4), dtype=np.float32),
        )
        m_prev = np.zeros((4, 4, 3), dtype=np.float32)
        m_prev[..., 2] = 1.0
        np.save(
            tmp_path / "geometry" / "maps" / f"mono_M_prev_{idx:06d}.npy",
            m_prev,
        )
        m_next = np.zeros((4, 4, 3), dtype=np.float32)
        m_next[..., 2] = 1.0
        np.save(
            tmp_path / "geometry" / "maps" / f"mono_M_next_{idx:06d}.npy",
            m_next,
        )
    np.save(
        tmp_path / "confidence" / "meta" / "mono_u_scale.npy",
        np.array([1.0], dtype=np.float32),
    )
    np.save(
        tmp_path / "K.npy",
        np.array([[4.0, 0.0, 1.5], [0.0, 4.0, 1.5], [0.0, 0.0, 1.0]], dtype=np.float32),
    )
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)
    np.save(tmp_path / "poses.npy", poses)

    seq = _EVAL_SCRIPT.SSMSequence(  # noqa: SLF001
        name="seq0",
        rgb_dir=tmp_path / "image",
        depthpro_dir=tmp_path / "depthpro",
        confidence_dir=tmp_path / "confidence",
        ssm_dir=tmp_path / "refiner_ssm",
        depth_gt_dir=tmp_path / "depth",
        geometry_dir=tmp_path / "geometry",
        K_path=tmp_path / "K.npy",
        poses_path=tmp_path / "poses.npy",
        prefix="mono",
    )

    class _StateAccumulatorModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(low_res_factor=1, c_final_floor=0.0)
            self.training = False
            self.init_calls = 0

        def eval(self) -> "_StateAccumulatorModel":
            self.training = False
            return self

        def init_ssm_state(
            self,
            batch_size: int,
            low_res_shape: tuple[int, int],
            *,
            device: torch.device,
            dtype: torch.dtype,
        ) -> list[torch.Tensor]:
            self.init_calls += 1
            h, w = low_res_shape
            return [torch.zeros((batch_size, 1, h, w), device=device, dtype=dtype)]

        def forward_streaming(
            self,
            inputs: SSMInputs,
            state: list[torch.Tensor],
        ) -> tuple[SimpleNamespace, list[torch.Tensor]]:
            state_val = state[0]
            outs = []
            for _ in range(inputs.rho_pro.shape[1]):
                state_val = state_val + 1.0
                outs.append(state_val[:, 0])
            return SimpleNamespace(rho_final=torch.stack(outs, dim=1)), [state_val]

        def forward_offline_window(
            self,
            inputs: SSMInputs,
            state: list[torch.Tensor] | None,
        ) -> tuple[SimpleNamespace, list[torch.Tensor] | None]:
            if state is None:
                return SimpleNamespace(rho_final=inputs.rho_pro), None
            return self.forward_streaming(inputs, state)

    args = SimpleNamespace(
        use_precomputed_ssm=True,
        confidence_subdir="labels",
        confidence_prefix="mono",
        covis_sharp_beta=0.5,
        prefer_precomputed_covis_sharp=False,
        r_warp_downsample="bilinear",
        r_warp_percentile=0.9,
        r_warp_multiscale_pool="max_pool",
        state_decay=0.0,
        state_decay_interval=0,
        state_reset_interval=0,
        scene_cut_rho_threshold=1.0,
        scene_cut_luma_threshold=0.0,
        streaming_chunk_len=4,
        curves_out=None,
        ema_alpha=0.0,
    )

    model = _StateAccumulatorModel()
    payload, frames = _EVAL_SCRIPT._evaluate_sequence_streaming(  # noqa: SLF001
        seq=seq,
        args=args,
        device=torch.device("cpu"),
        model=model,
        model_cfg=SSMRefinerConfig(low_res_factor=1, c_final_floor=0.0),
        micro_desc="test",
    )
    assert frames == 4
    assert payload["frames"] == 4
    assert model.init_calls == 2


def test_train_restore_checkpoint_rejects_param_mismatch(tmp_path: Path) -> None:
    model = SSMRefiner(
        SSMRefinerConfig(
            spatial_channels=8,
            spatial_layers=1,
            temporal_embed_dim=8,
            temporal_depth=1,
            patch_size=2,
            ssm_cfg={"d_state": 4, "d_conv": 2, "expand": 1},
            guided_upsample_mode="bilinear",
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    bad_state = dict(model.state_dict())
    bad_state.pop(next(iter(bad_state.keys())))
    ckpt_path = tmp_path / "bad.pt"
    torch.save({"model": bad_state, "optimizer": optimizer.state_dict(), "epoch": 1}, ckpt_path)
    with pytest.raises(RuntimeError, match="Checkpoint/model mismatch during resume"):
        _TRAIN_SCRIPT._restore_checkpoint(  # noqa: SLF001
            ckpt_path,
            model=model,
            optimizer=optimizer,
            scaler=None,
        )


def test_train_rejects_c_final_floor_when_floor_clamps_too_much() -> None:
    conf_depth = torch.full((1, 2, 4, 4), 0.1)
    conf_covis_sharp = torch.full((1, 2, 4, 4), 0.1)

    with pytest.raises(ValueError, match="over-clamps preview confidence mass"):
        _ = _TRAIN_SCRIPT._resolve_c_final_floor(  # noqa: SLF001
            conf_depth,
            conf_covis_sharp,
            requested_floor=0.3,
            max_clamp_fraction=0.5,
        )


def test_train_accepts_c_final_floor_when_within_clamp_budget() -> None:
    conf_depth = torch.full((1, 2, 4, 4), 0.8)
    conf_covis_sharp = torch.full((1, 2, 4, 4), 0.8)

    resolved_floor, stats = _TRAIN_SCRIPT._resolve_c_final_floor(  # noqa: SLF001
        conf_depth,
        conf_covis_sharp,
        requested_floor=0.3,
        max_clamp_fraction=0.5,
    )

    assert resolved_floor == pytest.approx(0.3)
    assert stats["c_final_floor_fraction"] <= 0.5 + 1e-6


def test_curves_out_requires_single_sequence_manifest(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            _manifest_payload(
                [
                    {
                        "name": "a",
                        "rgb_dir": "/tmp/a",
                        "depthpro_dir": "/tmp/a/depthpro",
                        "prefix": "mono",
                    },
                    {
                        "name": "b",
                        "rgb_dir": "/tmp/b",
                        "depthpro_dir": "/tmp/b/depthpro",
                        "prefix": "mono",
                    },
                ]
            )
        )
    )
    ckpt_path = tmp_path / "dummy.pt"
    ckpt_path.write_bytes(b"0")
    cfg_path = tmp_path / "eval.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                f"manifest: {manifest_path}",
                f"checkpoint: {ckpt_path}",
                f"curves_out: {tmp_path / 'curves.npz'}",
            ]
        )
    )
    proc = subprocess.run(
        [sys.executable, "scripts/refiner_ssm/eval_ssm_refiner.py", "--config", str(cfg_path)],
        capture_output=True,
        text=True,
        cwd=str(_REPO_ROOT),
    )
    assert proc.returncode != 0
    assert "--curves-out requires a manifest with exactly one sequence." in proc.stderr


def test_eval_resolve_checkpoint_does_not_fallback_to_parent_latest(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {}}, ckpt_dir / "ssm_refiner_epoch_001.pt")
    missing = ckpt_dir / "ssm_refiner_epoch_999.pt"

    with pytest.raises(SystemExit, match="Checkpoint not found"):
        _EVAL_SCRIPT._resolve_checkpoint(missing)  # noqa: SLF001


def test_eval_manifest_entry_raises_on_missing_explicit_path(tmp_path: Path) -> None:
    seq_root = tmp_path / "seq0"
    (seq_root / "image").mkdir(parents=True, exist_ok=True)
    (seq_root / "depthpro").mkdir(parents=True, exist_ok=True)
    (seq_root / "confidence").mkdir(parents=True, exist_ok=True)
    (seq_root / "geometry").mkdir(parents=True, exist_ok=True)
    (seq_root / "depth").mkdir(parents=True, exist_ok=True)
    (seq_root / "poses.npy").write_bytes(b"0")
    entry = {
        "name": "seq0",
        "rgb_dir": str(seq_root / "image"),
        "depthpro_dir": str(seq_root / "depthpro"),
        "confidence_dir": str(seq_root / "confidence"),
        "geometry_dir": str(seq_root / "geometry"),
        "depth_gt_dir": str(seq_root / "depth"),
        "K_path": str(seq_root / "K.npy"),
        "poses_path": str(seq_root / "poses.npy"),
    }
    with pytest.raises(FileNotFoundError, match="Manifest path does not exist"):
        _EVAL_SCRIPT._sequence_from_entry(entry)  # noqa: SLF001


def test_drift_metric_short_sequence_returns_zero_not_nan() -> None:
    rho = torch.ones(1, 1, 4, 4)
    drift = drift_metric(rho)
    assert float(drift) == pytest.approx(0.0)
    assert not torch.isnan(drift)

    metrics = compute_metrics(rho)
    assert float(metrics["drift"]) == pytest.approx(0.0)


def test_build_joint_ssm_manifest_rejects_split_overlap(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/refiner_ssm/build_joint_ssm_manifest.py",
        "build_joint_ssm_manifest_script_for_split_overlap_tests",
    )
    split_path = tmp_path / "splits.json"
    split_path.write_text(
        json.dumps({"splits": {"train": ["seq_a"], "val": ["seq_a"], "test": ["seq_b"]}})
    )

    with pytest.raises(SystemExit, match="Split leakage detected"):
        module._load_splits(split_path)  # noqa: SLF001


def test_ssm_manifest_rejects_unknown_entry_fields(tmp_path: Path) -> None:
    seq_root = tmp_path / "seq0"
    (seq_root / "image").mkdir(parents=True, exist_ok=True)
    (seq_root / "depthpro").mkdir(parents=True, exist_ok=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            _manifest_payload(
                [
                    {
                        "name": "seq0",
                        "rgb_dir": str(seq_root / "image"),
                        "depthpro_dir": str(seq_root / "depthpro"),
                        "prefix": "mono",
                        "legacy_field": "bad",
                    }
                ]
            )
        )
    )
    with pytest.raises(ValueError, match="unknown fields: legacy_field"):
        load_manifest_entries(manifest)


def test_ssm_manifest_requires_prefix(tmp_path: Path) -> None:
    seq_root = tmp_path / "seq0"
    (seq_root / "image").mkdir(parents=True, exist_ok=True)
    (seq_root / "depthpro").mkdir(parents=True, exist_ok=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            _manifest_payload(
                [
                    {
                        "name": "seq0",
                        "rgb_dir": str(seq_root / "image"),
                        "depthpro_dir": str(seq_root / "depthpro"),
                    }
                ]
            )
        )
    )
    with pytest.raises(ValueError, match="missing 'prefix'"):
        load_manifest_entries(manifest)


def test_ssm_train_manifest_requires_existing_rgb_and_depthpro_paths(tmp_path: Path) -> None:
    seq_root = tmp_path / "seq0"
    seq_root.mkdir(parents=True, exist_ok=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            _manifest_payload(
                [
                    {
                        "name": "seq0",
                        "rgb_dir": str(seq_root / "missing_image"),
                        "depthpro_dir": str(seq_root / "missing_depthpro"),
                        "confidence_dir": str(seq_root / "confidence"),
                        "geometry_dir": str(seq_root / "geometry"),
                        "depth_gt_dir": str(seq_root / "depth"),
                        "K_path": str(seq_root / "K.npy"),
                        "poses_path": str(seq_root / "poses.npy"),
                        "prefix": "mono",
                    }
                ]
            )
        )
    )
    with pytest.raises(FileNotFoundError, match="Manifest path does not exist"):
        load_train_sequences(manifest)


def test_train_eval_temporal_mc_skips_cross_reset_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DummyStreamingDataset:
        def __init__(self, _seq, _cfg) -> None:
            self.n_frames = 3

        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            if idx == 0:
                rho = torch.tensor([0.0, 0.0], dtype=torch.float32).view(2, 1, 1)
                start = 0
            else:
                rho = torch.tensor([10.0], dtype=torch.float32).view(1, 1, 1)
                start = 2
            time = int(rho.shape[0])
            ones = torch.ones_like(rho)
            zeros = torch.zeros_like(rho)
            poses = torch.eye(4, dtype=torch.float32).view(1, 4, 4).repeat(time, 1, 1)
            return {
                "rho_pro": rho,
                "conf_depth": ones,
                "conf_covis_sharp": ones,
                "err_u": zeros,
                "f_flicker": zeros,
                "depth_gt": ones,
                "m_covis_prev": ones,
                "poses": poses,
                "K": torch.eye(3, dtype=torch.float32),
                "index_start": torch.tensor(start, dtype=torch.int32),
            }

    class _IdentityStreamingModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(low_res_factor=1)

        def forward_streaming(self, inputs, state):
            return SimpleNamespace(rho_final=inputs.rho_pro), state

        def forward_offline_window(self, inputs, state):
            return self.forward_streaming(inputs, state)

    monkeypatch.setattr(_TRAIN_SCRIPT, "SSMStreamingDataset", _DummyStreamingDataset)
    args = SimpleNamespace(
        state_decay=0.0,
        state_decay_interval=0,
        state_reset_interval=2,
        scene_cut_rho_threshold=0.0,
        scene_cut_luma_threshold=0.0,
        streaming_chunk_len=0,
        confidence_subdir="pred",
        confidence_prefix="mono",
        covis_sharp_beta=0.5,
        prefer_precomputed_covis_sharp=False,
        rho_diff_scale=0.1,
        rho_diff_scale_per_second=None,
        input_fps=None,
        use_precomputed_ssm=True,
        r_warp_downsample="bilinear",
        r_warp_percentile=0.9,
        r_warp_multiscale_pool="max_pool",
        pose_conditioning_enabled=False,
        stage2b_enable=False,
    )
    metrics = _TRAIN_SCRIPT._evaluate_temporal_stability_mc(  # noqa: SLF001
        model=_IdentityStreamingModel(),
        sequences=[SimpleNamespace(name="seq0")],
        args=args,
        device=torch.device("cpu"),
        window_len=2,
    )
    assert metrics is not None
    assert metrics["temporal_stability_mc"] == pytest.approx(0.0, abs=1e-8)


def test_eval_streaming_metrics_reset_clears_temporal_carry() -> None:
    no_reset = _EVAL_SCRIPT._StreamingMetrics(track_curves=False)  # noqa: SLF001
    with_reset = _EVAL_SCRIPT._StreamingMetrics(track_curves=False)  # noqa: SLF001

    rho_prev = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
    rho_curr = torch.full((1, 1, 1, 1), 5.0, dtype=torch.float32)

    no_reset.update(rho_prev)
    no_reset.update(rho_curr)

    with_reset.update(rho_prev)
    with_reset.reset_temporal_context()
    with_reset.update(rho_curr)

    assert no_reset.finalize()["temporal_stability"] > 0.0
    assert with_reset.finalize()["temporal_stability"] == pytest.approx(0.0, abs=1e-8)
