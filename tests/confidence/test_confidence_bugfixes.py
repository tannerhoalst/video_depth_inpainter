# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportOptionalMemberAccess=false
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from confidence.manifest_schema import CONFIDENCE_MANIFEST_SCHEMA_VERSION
from confidence.utils.conf_calibration import apply_calibration
from confidence.utils.conf_features import (
    build_confidence_feature_stack,
    local_contrast_normalize,
)
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _confidence_manifest_payload(sequences: list[dict[str, object]]) -> dict[str, object]:
    return {
        "meta": {"schema_version": CONFIDENCE_MANIFEST_SCHEMA_VERSION},
        "sequences": sequences,
    }


def _load_script_module(
    rel_path: str,
    module_name: str,
    injected_modules: dict[str, ModuleType] | None = None,
) -> ModuleType:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import module from {path}")

    backups: dict[str, ModuleType | None] = {}
    if injected_modules:
        for name, module in injected_modules.items():
            backups[name] = sys.modules.get(name)
            sys.modules[name] = module

    try:
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, previous in backups.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def test_precompute_sequence_passes_fixed_scales_to_label_stage(tmp_path: Path) -> None:
    captured: dict[str, float] = {}

    labels_mod = ModuleType("precompute_dataset_confidence_labels")

    def _precompute_labels_for_sequence(**kwargs: object) -> None:
        captured["u_scale"] = float(kwargs["fixed_u_scale"])
        captured["m_scale"] = float(kwargs["fixed_m_scale"])

    labels_mod.precompute_labels_for_sequence = _precompute_labels_for_sequence  # type: ignore[attr-defined]

    depthpro_mod = ModuleType("precompute_dataset_depthpro")
    depthpro_mod.process_dataset_dir = lambda *args, **kwargs: None  # type: ignore[attr-defined]

    geometry_mod = ModuleType("precompute_dataset_geometry")

    def _precompute_geometry(**kwargs: object) -> None:
        out_dir = Path(kwargs["out_dir"])
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)
        (out_dir / "maps").mkdir(parents=True, exist_ok=True)

    geometry_mod.precompute_geometry = _precompute_geometry  # type: ignore[attr-defined]

    module = _load_script_module(
        "scripts/confidence/precompute_confidence_sequence.py",
        "precompute_confidence_sequence_script_for_tests",
        injected_modules={
            "precompute_dataset_confidence_labels": labels_mod,
            "precompute_dataset_depthpro": depthpro_mod,
            "precompute_dataset_geometry": geometry_mod,
        },
    )

    seq_dir = tmp_path / "sequence"
    (seq_dir / "image").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depth").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    np.save(seq_dir / "K.npy", np.eye(3, dtype=np.float32))
    np.save(seq_dir / "poses.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 1, axis=0))
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(seq_dir / "image" / "000000.png")
    np.save(seq_dir / "depthpro" / "mono_depth_000000.npy", np.ones((4, 4), dtype=np.float32))
    np.save(
        seq_dir / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((4, 4), dtype=np.float32),
    )

    cfg = module.SequenceConfig(
        seq_dir=seq_dir,
        skip_depthpro=True,
        u_scale=1.0,
        m_scale=2.0,
    )
    module.precompute_sequence(cfg)
    assert captured["u_scale"] == pytest.approx(1.0)
    assert captured["m_scale"] == pytest.approx(2.0)


def test_local_contrast_normalize_even_kernel_keeps_shape() -> None:
    y = torch.rand(8, 8)
    y_norm = local_contrast_normalize(y, ksize=4)
    assert y_norm.shape == y.shape
    assert torch.isfinite(y_norm).all()

    inv = torch.rand(8, 8)
    g_inv = torch.rand(8, 8)
    rgb = torch.rand(3, 8, 8)
    features = build_confidence_feature_stack(
        inv_t=inv,
        g_inv_t=g_inv,
        rgb_t=rgb,
        rho_resid_prev_filled=torch.zeros_like(inv),
        rho_resid_next_filled=torch.zeros_like(inv),
        y_resid_prev_filled=torch.zeros_like(inv),
        y_resid_next_filled=torch.zeros_like(inv),
        valid_prev_mc=torch.ones_like(inv),
        valid_next_mc=torch.ones_like(inv),
    )
    assert features.shape == (12, 8, 8)


def test_compute_u_scale_accepts_sequence_root(tmp_path: Path) -> None:
    labels_mod = ModuleType("precompute_dataset_confidence_labels")
    module = _load_script_module(
        "scripts/confidence/compute_u_scale.py",
        "compute_u_scale_script_for_tests",
        injected_modules={"precompute_dataset_confidence_labels": labels_mod},
    )

    seq_root = tmp_path / "seq_root"
    (seq_root / "image").mkdir(parents=True, exist_ok=True)
    seqs = module._iter_sequence_dirs([seq_root], split_json=None, split="train")
    assert seqs == [seq_root]

    corpus_root = tmp_path / "corpus"
    seq_a = corpus_root / "seq_a"
    seq_b = corpus_root / "seq_b"
    misc = corpus_root / "misc"
    (seq_a / "image").mkdir(parents=True, exist_ok=True)
    (seq_b / "image").mkdir(parents=True, exist_ok=True)
    misc.mkdir(parents=True, exist_ok=True)
    seqs_nested = module._iter_sequence_dirs([corpus_root], split_json=None, split="train")
    assert seqs_nested == [seq_a, seq_b]


def test_eval_histogram_uses_configured_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script_module(
        "scripts/confidence/eval_confidence_net.py",
        "eval_confidence_net_script_for_tests",
    )

    class _DummyAx:
        def __init__(self) -> None:
            self.xlim = None
            self.xlabel = None

        def bar(self, *args: object, **kwargs: object) -> None:
            return None

        def set_xlim(self, lo: float, hi: float) -> None:
            self.xlim = (float(lo), float(hi))

        def set_xlabel(self, value: str) -> None:
            self.xlabel = value

        def set_ylabel(self, value: str) -> None:
            return None

        def set_title(self, value: str) -> None:
            return None

    class _DummyFig:
        def __init__(self, ax: _DummyAx) -> None:
            self._ax = ax

        def add_subplot(self, *args: object, **kwargs: object) -> _DummyAx:
            return self._ax

        def tight_layout(self) -> None:
            return None

        def savefig(self, *args: object, **kwargs: object) -> None:
            return None

    class _DummyPlt:
        def __init__(self) -> None:
            self.last_ax: _DummyAx | None = None

        def figure(self, *args: object, **kwargs: object) -> _DummyFig:
            self.last_ax = _DummyAx()
            return _DummyFig(self.last_ax)

        def close(self, *args: object, **kwargs: object) -> None:
            return None

    dummy = _DummyPlt()
    monkeypatch.setattr(module, "_require_matplotlib", lambda: dummy)

    edges = np.array([0.2, 0.6, 1.0], dtype=np.float32)
    counts = np.array([2, 1], dtype=np.int64)

    module._plot_histogram(
        edges,
        counts,
        tmp_path / "hist_eu.png",
        "label e_u",
        xlabel="label e_u (px)",
        xlim=None,
    )
    assert dummy.last_ax is not None
    assert dummy.last_ax.xlim == pytest.approx((0.2, 1.0))
    assert dummy.last_ax.xlabel == "label e_u (px)"

    module._plot_histogram(
        edges,
        counts,
        tmp_path / "hist_cfinal.png",
        "c_final",
        xlabel="c_final",
        xlim=(0.0, 1.0),
    )
    assert dummy.last_ax is not None
    assert dummy.last_ax.xlim == (0.0, 1.0)
    assert dummy.last_ax.xlabel == "c_final"


def test_precompute_geometry_error_message_mentions_valid_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_geometry.py",
        "precompute_dataset_geometry_script_for_tests",
    )

    args = ModuleType("args")
    args.depth_dir = None
    args.roots = [tmp_path]
    args.out_dir = tmp_path / "out"
    args.poses_npz = None
    args.poses_txt = None
    args.poses_dir = None
    args.intrinsics_npy = None
    args.fx = None
    args.fy = None
    args.cx = None
    args.cy = None
    args.prefix = "mono"
    args.occlusion_tol = 0.0
    args.min_depth = 1e-4
    monkeypatch.setattr(module, "parse_args", lambda: args)

    with pytest.raises(SystemExit, match="outputs are written to each sequence's geometry"):
        module.main()


def test_label_gt_path_resolution_supports_png_and_npz(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_confidence_labels.py",
        "precompute_dataset_confidence_labels_script_for_tests",
    )

    gt_dir = tmp_path / "depth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = tmp_path / "image" / "000000.png"
    rgb_path.parent.mkdir(parents=True, exist_ok=True)
    rgb_path.write_bytes(b"x")

    gt_png = gt_dir / "000000.png"
    gt_png.write_bytes(b"x")
    resolved_png = module._resolve_gt_depth_path(gt_dir, rgb_path, 0, "mono")
    assert resolved_png == gt_png

    gt_png.unlink()
    gt_npz = gt_dir / "mono_depth_000000.npz"
    np.savez(gt_npz, depth=np.ones((2, 2), dtype=np.float32))
    resolved_npz = module._resolve_gt_depth_path(gt_dir, rgb_path, 0, "mono")
    assert resolved_npz == gt_npz


def test_depthpro_gt_match_supports_prefixed_depth_names(tmp_path: Path) -> None:
    depth_pro_mod = ModuleType("depth_pro")
    depth_pro_mod.DepthPro = type("DepthPro", (), {})  # type: ignore[attr-defined]
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_depthpro.py",
        "precompute_dataset_depthpro_script_for_tests",
        injected_modules={"depth_pro": depth_pro_mod},
    )

    gt_dir = tmp_path / "depth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    prefixed = gt_dir / "mono_depth_000123.npy"
    np.save(prefixed, np.ones((2, 2), dtype=np.float32))
    matched = module.find_matching_gt("000123", gt_dir, prefix="mono")
    assert matched == prefixed


def test_depthpro_resolve_f_px_prefers_intrinsics_when_available(tmp_path: Path) -> None:
    depth_pro_mod = ModuleType("depth_pro")
    depth_pro_mod.DepthPro = type("DepthPro", (), {})  # type: ignore[attr-defined]
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_depthpro.py",
        "precompute_dataset_depthpro_script_for_fpx_tests",
        injected_modules={"depth_pro": depth_pro_mod},
    )

    intrinsics = tmp_path / "K.npy"
    K = np.array([[555.0, 0.0, 0.0], [0.0, 555.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    np.save(intrinsics, K)

    assert module._resolve_f_px(intrinsics, 320.0) == pytest.approx(555.0)  # noqa: SLF001
    assert module._resolve_f_px(None, 320.0) == pytest.approx(320.0)  # noqa: SLF001


def test_depthpro_dataset_precompute_passes_resolved_f_px_to_model(tmp_path: Path) -> None:
    depth_pro_mod = ModuleType("depth_pro")
    depth_pro_mod.DepthPro = type("DepthPro", (), {})  # type: ignore[attr-defined]
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_depthpro.py",
        "precompute_dataset_depthpro_script_for_process_fpx_tests",
        injected_modules={"depth_pro": depth_pro_mod},
    )

    rgb_dir = tmp_path / "image"
    out_dir = tmp_path / "depthpro"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(rgb_dir / "000000.png")

    class _DummyModel:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def infer(self, inp: torch.Tensor, f_px: float) -> dict[str, torch.Tensor]:
            self.calls.append(float(f_px))
            h, w = int(inp.shape[-2]), int(inp.shape[-1])
            return {"depth": torch.ones((1, h, w), dtype=torch.float32, device=inp.device)}

    model = _DummyModel()
    module.process_dataset_dir(
        rgb_dir=rgb_dir,
        out_dir=out_dir,
        gt_dir=None,
        prefix="mono",
        save_invdepth=True,
        gt_scale=1.0,
        output_format="npy",
        model=model,
        autocast_dtype=torch.float32,
        device=torch.device("cpu"),
        f_px=432.0,
    )
    assert model.calls == [pytest.approx(432.0)]


def test_depthpro_dataset_precompute_fails_fast_when_gt_is_missing(tmp_path: Path) -> None:
    depth_pro_mod = ModuleType("depth_pro")
    depth_pro_mod.DepthPro = type("DepthPro", (), {})  # type: ignore[attr-defined]
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_depthpro.py",
        "precompute_dataset_depthpro_script_for_missing_gt_tests",
        injected_modules={"depth_pro": depth_pro_mod},
    )

    rgb_dir = tmp_path / "image"
    gt_dir = tmp_path / "depth"
    out_dir = tmp_path / "depthpro"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(rgb_dir / "000000.png")

    class _DummyModel:
        def infer(self, inp: torch.Tensor, f_px: float) -> dict[str, torch.Tensor]:
            h, w = int(inp.shape[-2]), int(inp.shape[-1])
            return {"depth": torch.ones((1, h, w), dtype=torch.float32, device=inp.device)}

    with pytest.raises(FileNotFoundError, match="Missing GT depth for frame 0"):
        module.process_dataset_dir(
            rgb_dir=rgb_dir,
            out_dir=out_dir,
            gt_dir=gt_dir,
            prefix="mono",
            save_invdepth=True,
            gt_scale=1.0,
            output_format="npy",
            model=_DummyModel(),
            autocast_dtype=torch.float32,
            device=torch.device("cpu"),
            f_px=320.0,
        )


def test_covis_targets_do_not_inject_positive_mass_when_mask_is_all_zero() -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_confidence_labels.py",
        "precompute_dataset_confidence_labels_script_for_covis_tests",
    )

    h, w = 8, 8
    mask = np.zeros((h, w), dtype=np.float32)
    depth = np.ones((h, w), dtype=np.float32)
    depth[:, w // 2 :] = 2.0
    m_gt = np.ones((h, w), dtype=np.float32)
    c_covis, b_covis, _ = module.compute_covis_targets(
        mask=mask,
        band_px=2.0,
        smooth_eps=0.0,
        depth=depth,
        m_gt=m_gt,
        depth_edge_quantile=0.9,
        eps=1e-8,
    )
    assert float(c_covis.max()) == pytest.approx(0.0)
    assert float(b_covis.max()) == pytest.approx(0.0)


def test_precompute_labels_requires_maps_and_poses(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_confidence_labels.py",
        "precompute_dataset_confidence_labels_script_for_frame0_covis_contract",
    )
    seq_dir = tmp_path / "seq"
    (seq_dir / "image").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depth").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depthpro").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(seq_dir / "image" / "000000.png")
    np.save(seq_dir / "depthpro" / "mono_depth_000000.npy", np.ones((4, 4), dtype=np.float32))
    np.save(seq_dir / "depth" / "000000.npy", np.ones((4, 4), dtype=np.float32))

    with pytest.raises(FileNotFoundError):
        module.precompute_labels_for_sequence(
            seq_dir=seq_dir,
            prefix="mono",
            eps=1e-8,
            eps_u=1e-2,
            eps_m=1e-3,
            eps_d=1e-6,
            e_u_cap=35.0,
            delta_u_tol=1.5,
            delta_rel_tol=0.1,
            covis_band_px=8.0,
            covis_smooth_eps=0.02,
            covis_depth_edge_quantile=0.9,
            fixed_u_scale=1.0,
            fixed_m_scale=1.0,
        )


def test_geometry_root_mode_accepts_sequence_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_geometry.py",
        "precompute_dataset_geometry_script_for_root_tests",
    )

    seq = tmp_path / "seq"
    (seq / "image").mkdir(parents=True, exist_ok=True)
    (seq / "depth").mkdir(parents=True, exist_ok=True)
    np.save(seq / "depth" / "000000.npy", np.ones((2, 2), dtype=np.float32))
    np.save(seq / "K.npy", np.eye(3, dtype=np.float32))
    np.save(seq / "poses.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 1, axis=0))

    calls: list[dict[str, object]] = []

    def _fake_precompute_geometry(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(module, "precompute_geometry", _fake_precompute_geometry)

    args = ModuleType("args")
    args.depth_dir = None
    args.roots = [seq]
    args.out_dir = None
    args.poses_npz = None
    args.poses_txt = None
    args.poses_dir = None
    args.intrinsics_npy = None
    args.fx = None
    args.fy = None
    args.cx = None
    args.cy = None
    args.prefix = "mono"
    args.occlusion_tol = 0.0
    args.min_depth = 1e-4
    monkeypatch.setattr(module, "parse_args", lambda: args)

    module.main()
    assert len(calls) == 1
    assert Path(calls[0]["depth_dir"]) == seq / "depth"


def test_geometry_root_mode_reports_missing_depth_instead_of_silent_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_geometry.py",
        "precompute_dataset_geometry_script_for_missing_depth_tests",
    )

    seq = tmp_path / "seq"
    (seq / "image").mkdir(parents=True, exist_ok=True)
    np.save(seq / "K.npy", np.eye(3, dtype=np.float32))
    np.save(seq / "poses.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 1, axis=0))

    called = {"count": 0}

    def _fake_precompute_geometry(**kwargs: object) -> None:
        called["count"] += 1

    monkeypatch.setattr(module, "precompute_geometry", _fake_precompute_geometry)

    args = ModuleType("args")
    args.depth_dir = None
    args.roots = [seq]
    args.out_dir = None
    args.poses_npz = None
    args.poses_txt = None
    args.poses_dir = None
    args.intrinsics_npy = None
    args.fx = None
    args.fy = None
    args.cx = None
    args.cy = None
    args.prefix = "mono"
    args.occlusion_tol = 0.0
    args.min_depth = 1e-4
    monkeypatch.setattr(module, "parse_args", lambda: args)

    with pytest.raises(SystemExit) as exc_info:
        module.main()
    assert exc_info.value.code == 1
    assert called["count"] == 0


def test_labels_root_mode_accepts_sequence_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_confidence_labels.py",
        "precompute_dataset_confidence_labels_script_for_root_tests",
    )

    seq = tmp_path / "seq"
    (seq / "image").mkdir(parents=True, exist_ok=True)
    (seq / "depth").mkdir(parents=True, exist_ok=True)
    (seq / "depthpro").mkdir(parents=True, exist_ok=True)
    (seq / "geometry" / "masks").mkdir(parents=True, exist_ok=True)
    (seq / "geometry" / "maps").mkdir(parents=True, exist_ok=True)
    np.save(seq / "K.npy", np.eye(3, dtype=np.float32))
    np.save(seq / "poses.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 1, axis=0))

    calls: list[dict[str, object]] = []

    def _fake_precompute_labels_for_sequence(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(
        module,
        "precompute_labels_for_sequence",
        _fake_precompute_labels_for_sequence,
    )

    args = ModuleType("args")
    args.roots = [seq]
    args.prefix = "mono"
    args.delta_u_tol = 1.5
    args.delta_rel_tol = 0.1
    args.eps = 1e-8
    args.eps_u = 1e-2
    args.eps_m = 1e-3
    args.eps_d = 1e-6
    args.e_u_cap = 35.0
    args.covis_band_px = 8.0
    args.covis_smooth_eps = 0.02
    args.covis_depth_edge_quantile = 0.9
    args.u_scale = 1.0
    args.m_scale = 1.0
    monkeypatch.setattr(module, "parse_args", lambda: args)

    module.main()
    assert len(calls) == 1
    assert Path(calls[0]["seq_dir"]) == seq


def test_labels_root_mode_reports_missing_depth_instead_of_silent_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_dataset_confidence_labels.py",
        "precompute_dataset_confidence_labels_script_for_missing_depth_tests",
    )

    seq = tmp_path / "seq"
    (seq / "image").mkdir(parents=True, exist_ok=True)
    (seq / "depthpro").mkdir(parents=True, exist_ok=True)
    (seq / "geometry" / "masks").mkdir(parents=True, exist_ok=True)
    (seq / "geometry" / "maps").mkdir(parents=True, exist_ok=True)
    np.save(seq / "K.npy", np.eye(3, dtype=np.float32))
    np.save(seq / "poses.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 1, axis=0))

    called = {"count": 0}

    def _fake_precompute_labels_for_sequence(**kwargs: object) -> None:
        called["count"] += 1

    monkeypatch.setattr(
        module,
        "precompute_labels_for_sequence",
        _fake_precompute_labels_for_sequence,
    )

    args = ModuleType("args")
    args.roots = [seq]
    args.prefix = "mono"
    args.delta_u_tol = 1.5
    args.delta_rel_tol = 0.1
    args.eps = 1e-8
    args.eps_u = 1e-2
    args.eps_m = 1e-3
    args.eps_d = 1e-6
    args.e_u_cap = 35.0
    args.covis_band_px = 8.0
    args.covis_smooth_eps = 0.02
    args.covis_depth_edge_quantile = 0.9
    args.u_scale = 1.0
    args.m_scale = 1.0
    monkeypatch.setattr(module, "parse_args", lambda: args)

    with pytest.raises(SystemExit) as exc_info:
        module.main()
    assert exc_info.value.code == 1
    assert called["count"] == 0


def test_manifest_entry_includes_upgraded_artifact_paths(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/build_confidence_manifest.py",
        "build_confidence_manifest_script_for_tests",
    )

    seq = tmp_path / "seq"
    (seq / "image").mkdir(parents=True, exist_ok=True)
    (seq / "depthpro").mkdir(parents=True, exist_ok=True)
    (seq / "depthpro" / "invdepth").mkdir(parents=True, exist_ok=True)
    (seq / "depthpro" / "m_gt").mkdir(parents=True, exist_ok=True)
    (seq / "geometry" / "maps").mkdir(parents=True, exist_ok=True)
    (seq / "confidence" / "mc").mkdir(parents=True, exist_ok=True)
    (seq / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (seq / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    np.save(seq / "K.npy", np.eye(3, dtype=np.float32))
    np.save(seq / "poses.npy", np.repeat(np.eye(4, dtype=np.float32)[None], 1, axis=0))
    np.save(seq / "depthpro" / "mono_depth_000000.npy", np.ones((2, 2), dtype=np.float32))
    np.save(seq / "depthpro" / "mono_g_invdepth_000000.npy", np.ones((2, 2), dtype=np.float32))
    np.save(
        seq / "depthpro" / "invdepth" / "mono_invdepth_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(seq / "depthpro" / "m_gt" / "mono_m_gt_000000.npy", np.ones((2, 2), dtype=np.uint8))
    m_map = np.zeros((2, 2, 3), dtype=np.float32)
    m_map[..., 2] = 1.0
    np.save(seq / "geometry" / "maps" / "mono_M_prev_000000.npy", m_map)
    np.save(seq / "geometry" / "maps" / "mono_M_next_000000.npy", m_map)
    np.save(
        seq / "confidence" / "labels" / "mono_c_covis_prev_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_c_covis_next_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_covis_boundary_000000.npy",
        np.zeros((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_covis_dist_000000.npy",
        np.zeros((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_e_u_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_y_u_000000.npy",
        np.zeros((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_m_eu_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_e_rel_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_y_m_000000.npy",
        np.zeros((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_valid_prev_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_valid_next_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "labels" / "mono_valid_temporal_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "mc" / "mono_rho_resid_prev_filled_000000.npy",
        np.zeros((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "mc" / "mono_rho_resid_next_filled_000000.npy",
        np.zeros((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "mc" / "mono_mc_valid_prev_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(
        seq / "confidence" / "mc" / "mono_mc_valid_next_000000.npy",
        np.ones((2, 2), dtype=np.float32),
    )
    np.save(seq / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))
    np.save(seq / "confidence" / "meta" / "mono_m_scale.npy", np.array([1.0], dtype=np.float32))

    entry = module._sequence_entry(seq, include_incomplete=False)
    assert entry is not None
    assert entry["confidence_dir"] == str(seq / "confidence")
    assert entry["u_scale"] == str(seq / "confidence" / "meta" / "mono_u_scale.npy")
    assert entry["m_scale"] == str(seq / "confidence" / "meta" / "mono_m_scale.npy")
    assert entry["mc_dir"] == str(seq / "confidence" / "mc")
    assert entry["mprev_dir"] == str(seq / "geometry" / "maps")
    assert entry["mnext_dir"] == str(seq / "geometry" / "maps")


def test_manifest_entry_skips_incomplete_artifacts_when_strict(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/build_confidence_manifest.py",
        "build_confidence_manifest_script_for_strictness_tests",
    )

    seq = tmp_path / "seq"
    (seq / "image").mkdir(parents=True, exist_ok=True)
    (seq / "depthpro").mkdir(parents=True, exist_ok=True)
    (seq / "confidence" / "labels").mkdir(parents=True, exist_ok=True)
    (seq / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    np.save(seq / "K.npy", np.eye(3, dtype=np.float32))
    np.save(seq / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))
    np.save(seq / "confidence" / "meta" / "mono_m_scale.npy", np.array([1.0], dtype=np.float32))

    assert module._sequence_entry(seq, include_incomplete=False) is None
    assert module._sequence_entry(seq, include_incomplete=True) is not None


def test_manifest_collect_split_raises_for_missing_sequences() -> None:
    module = _load_script_module(
        "scripts/confidence/build_confidence_manifest.py",
        "build_confidence_manifest_script_for_split_tests",
    )
    sequences = [
        {
            "name": "seq_present",
            "rgb_dir": "/tmp/rgb",
            "depthpro_dir": "/tmp/depthpro",
            "labels_dir": "/tmp/labels",
            "baseline": 0.065,
            "intrinsics_npy": "/tmp/K.npy",
        }
    ]
    splits = {"train": ["seq_present", "seq_missing"]}
    with pytest.raises(SystemExit, match="Split references sequences missing"):
        module._collect_split("train", splits, sequences, split_default="train")


def test_prediction_manifest_infers_confidence_dir_from_labels_dir(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_confidence_predictions.py",
        "precompute_confidence_predictions_script_for_manifest_contract_tests",
    )
    seq = tmp_path / "seq0"
    (seq / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    np.save(seq / "confidence" / "meta" / "mono_m_scale.npy", np.array([1.0], dtype=np.float32))
    np.save(seq / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            _confidence_manifest_payload(
                [
                    {
                        "name": "seq0",
                        "rgb_dir": str(seq / "image"),
                        "depthpro_dir": str(seq / "depthpro"),
                        "labels_dir": str(seq / "confidence" / "labels"),
                        "mc_dir": str(seq / "confidence" / "mc"),
                        "mprev_dir": str(seq / "geometry" / "maps"),
                        "mnext_dir": str(seq / "geometry" / "maps"),
                        "prefix": "mono",
                    }
                ]
            )
        )
    )
    specs = module._parse_manifest(manifest)  # noqa: SLF001
    assert len(specs) == 1
    assert specs[0].confidence_dir == tmp_path / "seq0" / "confidence"


def test_prediction_manifest_requires_labels_dir(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_confidence_predictions.py",
        "precompute_confidence_predictions_script_for_rgb_fallback_tests",
    )
    seq = tmp_path / "seq0"
    (seq / "confidence" / "meta").mkdir(parents=True, exist_ok=True)
    np.save(seq / "confidence" / "meta" / "mono_m_scale.npy", np.array([1.0], dtype=np.float32))
    np.save(seq / "confidence" / "meta" / "mono_u_scale.npy", np.array([1.0], dtype=np.float32))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            _confidence_manifest_payload(
                [
                    {
                        "name": "seq0",
                        "rgb_dir": str(seq / "image"),
                        "depthpro_dir": str(seq / "depthpro"),
                        "mc_dir": str(seq / "confidence" / "mc"),
                        "mprev_dir": str(seq / "geometry" / "maps"),
                        "mnext_dir": str(seq / "geometry" / "maps"),
                        "prefix": "mono",
                    }
                ]
            )
        )
    )
    with pytest.raises(ValueError, match="missing required field 'labels_dir'"):
        module._parse_manifest(manifest)  # noqa: SLF001


def test_prediction_manifest_requires_explicit_prefix(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_confidence_predictions.py",
        "precompute_confidence_predictions_script_for_prefix_contract_tests",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            _confidence_manifest_payload(
                [
                    {
                        "name": "seq0",
                        "rgb_dir": str(tmp_path / "seq0" / "image"),
                        "depthpro_dir": str(tmp_path / "seq0" / "depthpro"),
                        "confidence_dir": str(tmp_path / "seq0" / "confidence"),
                    }
                ]
            )
        )
    )
    with pytest.raises(ValueError, match="missing required field 'prefix'"):
        module._parse_manifest(manifest)  # noqa: SLF001


def test_prediction_manifest_requires_schema_version(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_confidence_predictions.py",
        "precompute_confidence_predictions_script_for_schema_contract_tests",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "name": "seq0",
                        "rgb_dir": str(tmp_path / "seq0" / "image"),
                        "depthpro_dir": str(tmp_path / "seq0" / "depthpro"),
                        "confidence_dir": str(tmp_path / "seq0" / "confidence"),
                        "prefix": "mono",
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="missing required 'meta' object"):
        module._parse_manifest(manifest)  # noqa: SLF001


def test_manifest_parse_args_rejects_unknown_config_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script_module(
        "scripts/confidence/build_confidence_manifest.py",
        "build_confidence_manifest_script_for_unknown_key_tests",
    )
    cfg_path = tmp_path / "manifest_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "out_dir": str(tmp_path / "out"),
                "tartanair_root": str(tmp_path / "prepared"),
                "unexpected_key": 1,
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_confidence_manifest.py",
            "--config",
            str(cfg_path),
        ],
    )
    with pytest.raises(SystemExit, match="Unknown config keys"):
        module.parse_args()


@pytest.mark.parametrize(
    ("script_path", "module_name"),
    [
        (
            "scripts/confidence/train_confidence_net.py",
            "train_confidence_net_script_for_unknown_key_tests",
        ),
        (
            "scripts/confidence/calibrate_confidence_net.py",
            "calibrate_confidence_net_script_for_unknown_key_tests",
        ),
        (
            "scripts/confidence/eval_confidence_net.py",
            "eval_confidence_net_script_for_unknown_key_tests",
        ),
    ],
)
def test_confidence_parse_args_rejects_unknown_config_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    script_path: str,
    module_name: str,
) -> None:
    module = _load_script_module(script_path, module_name)
    cfg_path = tmp_path / "unknown_keys.json"
    cfg_path.write_text(json.dumps({"manifest": "dummy.json", "unknown_key": 1}))
    script_name = Path(script_path).name
    monkeypatch.setattr(sys, "argv", [script_name, "--config", str(cfg_path)])
    with pytest.raises(SystemExit, match="Unknown config keys"):
        module.parse_args()


def test_train_masked_losses_align_target_channel_dimension() -> None:
    module = _load_script_module(
        "scripts/confidence/train_confidence_net.py",
        "train_confidence_net_script_for_masked_losses_tests",
    )

    pred = torch.tensor([[[[1.0]]], [[[3.0]]]], dtype=torch.float32)
    target = torch.tensor([[[0.0]], [[4.0]]], dtype=torch.float32)
    mask = torch.ones((2, 1, 1), dtype=torch.float32)

    l1 = module.masked_l1(pred, target, mask)
    huber = module.masked_huber(pred, target, mask, delta=10.0)

    assert l1.item() == pytest.approx(1.0)
    assert huber.item() == pytest.approx(0.5)


def test_train_multi_dataset_requires_manifest_mgt_dir(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/train_confidence_net.py",
        "train_confidence_net_script_for_sigma_contract_tests",
    )

    labels_dir = tmp_path / "confidence" / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            _confidence_manifest_payload(
                [
                    {
                        "dataset": "toy",
                        "name": "seq",
                        "rgb_dir": str(tmp_path / "image"),
                        "depthpro_dir": str(tmp_path / "depthpro"),
                        "labels_dir": str(labels_dir),
                        "baseline": 0.065,
                        "intrinsics": [320.0, 320.0, 320.0, 320.0],
                        "prefix": "mono",
                    }
                ]
            )
        )
    )

    args = ModuleType("args")
    args.manifest = manifest
    args.augment = False
    args.augment_config = None
    args.u_scale = None
    args.u_scale_path = None
    args.rho_scale = 2.0
    args.batch_size = 2
    args.batches_per_epoch = 1
    args.dataset_weights = None
    args.seed = 0

    with pytest.raises(ValueError, match="missing required manifest field 'mgt_dir'"):
        module.create_multi_dataset_and_sampler(args)


def test_train_multi_dataset_requires_manifest_prefix(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/train_confidence_net.py",
        "train_confidence_net_script_for_prefix_contract_tests",
    )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(_confidence_manifest_payload([{"dataset": "toy", "name": "seq"}]))
    )

    args = ModuleType("args")
    args.manifest = manifest
    args.augment = False
    args.augment_config = None
    args.u_scale = None
    args.u_scale_path = None
    args.rho_scale = 2.0
    args.batch_size = 2
    args.batches_per_epoch = 1
    args.dataset_weights = None
    args.seed = 0

    with pytest.raises(ValueError, match="missing required manifest field 'prefix'"):
        module.create_multi_dataset_and_sampler(args)


@pytest.mark.parametrize(
    ("script_path", "module_name"),
    [
        (
            "scripts/confidence/calibrate_confidence_net.py",
            "calibrate_confidence_net_script_for_sigma_contract_tests",
        ),
        (
            "scripts/confidence/eval_confidence_net.py",
            "eval_confidence_net_script_for_sigma_contract_tests",
        ),
    ],
)
def test_calib_eval_multi_dataset_requires_manifest_sigma_rho(
    tmp_path: Path,
    script_path: str,
    module_name: str,
) -> None:
    module = _load_script_module(script_path, module_name)

    labels_dir = tmp_path / "confidence" / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            _confidence_manifest_payload(
                [
                    {
                        "dataset": "toy",
                        "name": "seq",
                        "rgb_dir": str(tmp_path / "image"),
                        "depthpro_dir": str(tmp_path / "depthpro"),
                        "labels_dir": str(labels_dir),
                        "baseline": 0.065,
                        "intrinsics": [320.0, 320.0, 320.0, 320.0],
                        "prefix": "mono",
                    }
                ]
            )
        )
    )

    args = ModuleType("args")
    args.manifest = manifest
    args.u_scale = None
    args.u_scale_path = None
    args.rho_scale = 2.0

    with pytest.raises(ValueError, match="missing required manifest field 'sigma_rho'"):
        module._create_multi_dataset(args)  # noqa: SLF001


@pytest.mark.parametrize(
    ("script_path", "module_name"),
    [
        (
            "scripts/confidence/calibrate_confidence_net.py",
            "calibrate_confidence_net_script_for_prefix_contract_tests",
        ),
        (
            "scripts/confidence/eval_confidence_net.py",
            "eval_confidence_net_script_for_prefix_contract_tests",
        ),
    ],
)
def test_calib_eval_multi_dataset_requires_manifest_prefix(
    tmp_path: Path,
    script_path: str,
    module_name: str,
) -> None:
    module = _load_script_module(script_path, module_name)

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(_confidence_manifest_payload([{"dataset": "toy", "name": "seq"}]))
    )

    args = ModuleType("args")
    args.manifest = manifest
    args.u_scale = None
    args.u_scale_path = None
    args.rho_scale = 2.0

    with pytest.raises(ValueError, match="missing required manifest field 'prefix'"):
        module._create_multi_dataset(args)  # noqa: SLF001


def test_precompute_predictions_splits_allows_disabled_calibration() -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_confidence_predictions_splits.py",
        "precompute_confidence_predictions_splits_script_for_calibration_tests",
    )

    assert module._ensure_optional_path("") is None  # noqa: SLF001
    assert module._ensure_optional_path(None) is None  # noqa: SLF001

    args = ModuleType("args")
    args.out_subdir = "pred"
    args.ckpt = Path("checkpoints/confidence/confnet_epoch019.pt")
    args.calibration = None
    args.device = "cuda"
    args.precision = "auto"
    args.rho_scale = 2.0
    args.local_norm_ksize = 5
    args.batch_size = 1
    args.max_frames = 0
    args.eu_log_eps = 1e-3
    args.covis_sharp_beta = 0.5
    args.occlusion_tol = 0.01
    args.min_depth = 1e-4

    cmd = module._build_command(Path("manifest.json"), Path("runner.py"), args)  # noqa: SLF001
    calib_idx = cmd.index("--calibration") + 1
    assert cmd[calib_idx] == ""


def test_precompute_predictions_splits_default_manifest_template_is_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script_module(
        "scripts/confidence/precompute_confidence_predictions_splits.py",
        "precompute_confidence_predictions_splits_script_for_default_manifest_template_tests",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["precompute_confidence_predictions_splits.py"],
    )
    args = module.parse_args()  # noqa: SLF001
    assert args.manifest_template == "manifests/confidence/tartanairv2_{split}.json"
    assert args.precision == "auto"


def test_build_confidence_manifest_rejects_split_overlap(tmp_path: Path) -> None:
    module = _load_script_module(
        "scripts/confidence/build_confidence_manifest.py",
        "build_confidence_manifest_script_for_split_overlap_tests",
    )
    split_path = tmp_path / "splits.json"
    split_path.write_text(
        json.dumps({"splits": {"train": ["seq_a"], "val": ["seq_a"], "test": ["seq_b"]}})
    )

    with pytest.raises(SystemExit, match="Split leakage detected"):
        module._load_splits(split_path, None)  # noqa: SLF001


def test_apply_calibration_rejects_invalid_numeric_values() -> None:
    outputs = {"c_covis_sharp_prev": torch.full((1, 1, 1, 1), 0.5, dtype=torch.float32)}
    calib = {"temperature": {"c_covis_sharp_prev": "not_a_number"}}
    with pytest.raises(ValueError, match="temperature.c_covis_sharp_prev"):
        apply_calibration(outputs, calib)
