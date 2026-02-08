from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from confidence.utils.conf_features import (
    build_confidence_feature_stack,
    local_contrast_normalize,
)
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]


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


def test_precompute_sequence_uses_sequence_baseline_file(tmp_path: Path) -> None:
    captured: dict[str, float] = {}

    labels_mod = ModuleType("precompute_dataset_confidence_labels")

    def _load_baseline(path: Path, default: float) -> float:
        if not path.exists():
            return float(default)
        return float(path.read_text().strip())

    def _precompute_labels(**kwargs: object) -> None:
        captured["baseline"] = float(kwargs["baseline"])

    labels_mod.load_baseline = _load_baseline  # type: ignore[attr-defined]
    labels_mod.precompute_labels = _precompute_labels  # type: ignore[attr-defined]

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
    (seq_dir / "baseline.txt").write_text("0.123\n")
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
        baseline_default=0.065,
    )
    module.precompute_sequence(cfg)
    assert captured["baseline"] == pytest.approx(0.123)


def test_local_contrast_normalize_even_kernel_keeps_shape() -> None:
    y = torch.rand(8, 8)
    y_norm = local_contrast_normalize(y, ksize=4)
    assert y_norm.shape == y.shape
    assert torch.isfinite(y_norm).all()

    inv = torch.rand(8, 8)
    g_inv = torch.rand(8, 8)
    rgb = torch.rand(3, 8, 8)
    features = build_confidence_feature_stack(
        inv_prev=inv,
        inv_t=inv,
        inv_next=inv,
        g_inv_prev=g_inv,
        g_inv_t=g_inv,
        g_inv_next=g_inv,
        rgb_prev=rgb,
        rgb_t=rgb,
        rgb_next=rgb,
        local_norm_ksize=4,
    )
    assert features.shape == (10, 8, 8)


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
