from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from pose_ssm.checkpoint_io import save_pose_checkpoint
from pose_ssm.config import PoseCheckpointMetadata
from pose_ssm.manifest_schema import POSE_MANIFEST_SCHEMA_VERSION, build_pose_manifest_payload
from pose_ssm.model import MambaRGBDPose, MambaRGBDPoseConfig, PoseSSMOutput


class _DummyPoseModel(torch.nn.Module):
    def __init__(self, _cfg: MambaRGBDPoseConfig | None = None) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros((6,), dtype=torch.float32))
        self.cfg = _cfg or MambaRGBDPoseConfig(d_model=16, d_state=8, d_conv=2, expand=1)

    def forward(
        self,
        rgb_prev: torch.Tensor,
        invdepth_prev: torch.Tensor,
        rgb_curr: torch.Tensor,
        invdepth_curr: torch.Tensor,
    ) -> PoseSSMOutput:
        _ = invdepth_prev, rgb_curr, invdepth_curr
        pose_rel = self.bias.unsqueeze(0).expand(rgb_prev.shape[0], -1)
        return PoseSSMOutput(
            pose_rel=pose_rel,
            pose_mu=torch.zeros((rgb_prev.shape[0],), dtype=pose_rel.dtype, device=pose_rel.device),
            pose_logvar=torch.zeros(
                (rgb_prev.shape[0],),
                dtype=pose_rel.dtype,
                device=pose_rel.device,
            ),
        )


def _load_script_module(relative_path: str, module_name: str):
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / relative_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_tiny_pose_sequence(root: Path) -> dict[str, Any]:
    seq_dir = root / "seq0"
    image_dir = seq_dir / "image"
    invdepth_dir = seq_dir / "depthpro" / "invdepth"
    labels_dir = seq_dir / "confidence" / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    invdepth_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(2):
        rgb = np.full((16, 16, 3), fill_value=16 * (idx + 1), dtype=np.uint8)
        Image.fromarray(rgb).save(image_dir / f"{idx:06d}.png")
        np.save(invdepth_dir / f"mono_invdepth_{idx:06d}.npy", np.ones((16, 16), dtype=np.float32))
    np.save(labels_dir / "mono_r_warp_teacher_000001.npy", np.zeros((16, 16), dtype=np.float32))
    np.save(
        seq_dir / "K.npy",
        np.array([[12.0, 0.0, 7.5], [0.0, 12.0, 7.5], [0.0, 0.0, 1.0]], dtype=np.float32),
    )
    poses = np.stack([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)], axis=0)
    np.save(seq_dir / "poses.npy", poses)

    return {
        "dataset": "unit",
        "name": "seq0",
        "rgb_dir": str(image_dir),
        "depthpro_dir": str(seq_dir / "depthpro"),
        "confidence_dir": str(seq_dir / "confidence"),
        "intrinsics_npy": str(seq_dir / "K.npy"),
        "poses_npy": str(seq_dir / "poses.npy"),
        "prefix": "mono",
    }


def _write_pose_manifest(path: Path, sequence_entry: dict[str, Any]) -> None:
    payload = build_pose_manifest_payload(
        [sequence_entry],
        meta={"dataset": "unit", "split": "train"},
    )
    path.write_text(json.dumps(payload, indent=2))


def _write_pose_checkpoint(path: Path) -> None:
    model_cfg = MambaRGBDPoseConfig(d_model=16, d_state=8, d_conv=2, expand=1)
    model = MambaRGBDPose(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_pose_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        epoch=0,
        config=dict(vars(model_cfg)),
        metadata=dict(vars(PoseCheckpointMetadata())),
    )


def test_train_script_writes_strict_checkpoint_contract(tmp_path: Path, monkeypatch) -> None:
    train_mod = _load_script_module("scripts/pose_ssm/train_pose_ssm.py", "pose_train_test_mod")
    seq_entry = _write_tiny_pose_sequence(tmp_path)
    manifest = tmp_path / "pose_manifest.json"
    _write_pose_manifest(manifest, seq_entry)
    monkeypatch.setattr(train_mod, "MambaRGBDPose", _DummyPoseModel)
    monkeypatch.setattr(
        train_mod,
        "_resolve_cuda_device",
        lambda _device_arg: torch.device("cpu"),
    )

    save_dir = tmp_path / "ckpts"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_pose_ssm.py",
            "--manifest",
            str(manifest),
            "--save-dir",
            str(save_dir),
            "--epochs",
            "1",
            "--warmup-epochs",
            "0",
            "--batch-size",
            "1",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--d-model",
            "16",
            "--d-state",
            "8",
            "--d-conv",
            "2",
            "--expand",
            "1",
        ],
    )
    train_mod.main()

    checkpoint_path = save_dir / "pose_ssm_epoch000.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert "config" in checkpoint
    assert checkpoint["metadata"]["schema_version"] == "pose_ssm/v2"
    assert checkpoint["metadata"]["module"] == "pose_ssm"


def test_precompute_script_emits_pose_artifacts(tmp_path: Path, monkeypatch) -> None:
    precompute_mod = _load_script_module(
        "scripts/pose_ssm/precompute_pose_ssm_predictions.py",
        "pose_precompute_test_mod",
    )
    seq_entry = _write_tiny_pose_sequence(tmp_path)
    manifest = tmp_path / "pose_manifest.json"
    _write_pose_manifest(manifest, seq_entry)
    ckpt_path = tmp_path / "pose_ckpt_unused.pt"
    monkeypatch.setattr(
        precompute_mod,
        "_load_pose_model",
        lambda _path, _device: _DummyPoseModel().to(_device).eval(),
    )
    monkeypatch.setattr(
        precompute_mod,
        "_resolve_cuda_device",
        lambda _device_arg: torch.device("cpu"),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "precompute_pose_ssm_predictions.py",
            "--manifest",
            str(manifest),
            "--ckpt",
            str(ckpt_path),
            "--device",
            "cpu",
            "--max-frames",
            "2",
        ],
    )
    precompute_mod.main()

    pred_dir = tmp_path / "seq0" / "confidence" / "pred"
    pose0 = np.load(pred_dir / "mono_pose_rel_000000.npy")
    pose1 = np.load(pred_dir / "mono_pose_rel_000001.npy")
    warp_prev0 = np.load(pred_dir / "mono_r_warp_hat_prev_000000.npy")
    warp_prev1 = np.load(pred_dir / "mono_r_warp_hat_prev_000001.npy")
    warp_next0 = np.load(pred_dir / "mono_r_warp_hat_next_000000.npy")
    pose_mu0 = np.load(pred_dir / "mono_pose_mu_000000.npy")
    pose_logvar0 = np.load(pred_dir / "mono_pose_logvar_000000.npy")
    w_pose0 = np.load(pred_dir / "mono_w_pose_000000.npy")
    valid_temporal0 = np.load(pred_dir / "mono_warp_valid_temporal_000000.npy")
    r_temporal0 = np.load(pred_dir / "mono_r_temporal_000000.npy")
    assert pose0.shape == (6,)
    assert pose1.shape == (6,)
    assert warp_prev0.shape == (16, 16)
    assert warp_prev1.shape == (16, 16)
    assert warp_next0.shape == (16, 16)
    assert pose_mu0.shape == ()
    assert pose_logvar0.shape == ()
    assert w_pose0.shape == (16, 16)
    assert valid_temporal0.shape == (16, 16)
    assert r_temporal0.shape == (16, 16)


def test_eval_script_writes_expected_metrics_schema(tmp_path: Path, monkeypatch) -> None:
    eval_mod = _load_script_module("scripts/pose_ssm/eval_pose_ssm.py", "pose_eval_test_mod")
    seq_entry = _write_tiny_pose_sequence(tmp_path)
    manifest = tmp_path / "pose_manifest.json"
    _write_pose_manifest(manifest, seq_entry)
    ckpt_path = tmp_path / "pose_ckpt_unused.pt"
    monkeypatch.setattr(
        eval_mod,
        "_load_model",
        lambda _path, _device: _DummyPoseModel().to(_device).eval(),
    )
    monkeypatch.setattr(
        eval_mod,
        "_resolve_cuda_device",
        lambda _device_arg: torch.device("cpu"),
    )
    out_path = tmp_path / "eval_pose_ssm.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_pose_ssm.py",
            "--manifest",
            str(manifest),
            "--ckpt",
            str(ckpt_path),
            "--batch-size",
            "1",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--out",
            str(out_path),
        ],
    )
    eval_mod.main()

    payload = json.loads(out_path.read_text())
    assert set(payload) == {
        "translation_mae",
        "translation_rmse",
        "rotation_mae",
        "rotation_rmse",
        "r_warp_static_corr_mean",
        "dynamic_spike_rate",
        "dynamic_spike_ratio_mean",
        "num_pairs",
    }
    assert payload["num_pairs"] == 1


def test_precompute_loader_rejects_missing_checkpoint_metadata(tmp_path: Path) -> None:
    precompute_mod = _load_script_module(
        "scripts/pose_ssm/precompute_pose_ssm_predictions.py",
        "pose_precompute_bad_ckpt_mod",
    )
    model_cfg = MambaRGBDPoseConfig(d_model=16, d_state=8, d_conv=2, expand=1)
    model = MambaRGBDPose(model_cfg)
    bad_ckpt = tmp_path / "bad_pose_ckpt.pt"
    torch.save({"model": model.state_dict(), "config": dict(vars(model_cfg))}, bad_ckpt)

    with pytest.raises(ValueError, match="metadata"):
        _ = precompute_mod._load_pose_model(bad_ckpt, torch.device("cpu"))  # noqa: SLF001


def test_pose_manifest_builder_emits_pose_schema(tmp_path: Path, monkeypatch) -> None:
    builder_mod = _load_script_module(
        "scripts/pose_ssm/build_pose_ssm_manifest.py",
        "pose_manifest_builder_mod",
    )
    _ = _write_tiny_pose_sequence(tmp_path)
    out_dir = tmp_path / "manifests"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_pose_ssm_manifest.py",
            "--out-dir",
            str(out_dir),
            "--out-prefix",
            "pose_unit",
            "--tartanair-root",
            str(tmp_path),
            "--tartanair-split-default",
            "train",
            "--prefix",
            "mono",
            "--require-warp-teacher",
            "true",
        ],
    )
    builder_mod.main()

    manifest_path = out_dir / "pose_unit_train.json"
    payload = json.loads(manifest_path.read_text())
    assert payload["meta"]["schema_version"] == POSE_MANIFEST_SCHEMA_VERSION
    seq = payload["sequences"][0]
    assert "intrinsics_npy" in seq
    assert "poses_npy" in seq


def test_train_script_parse_bool_handles_false_variants() -> None:
    train_mod = _load_script_module("scripts/pose_ssm/train_pose_ssm.py", "pose_train_bool_mod")
    assert train_mod._parse_bool("false") is False  # noqa: SLF001
    assert train_mod._parse_bool("0") is False  # noqa: SLF001
    assert train_mod._parse_bool("yes") is True  # noqa: SLF001
