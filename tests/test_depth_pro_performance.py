from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from depth_pro import DepthPro
from torch import nn


def _load_benchmark_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_depth_pro.py"
    spec = importlib.util.spec_from_file_location("benchmark_depth_pro_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


benchmark_depth_pro = _load_benchmark_module()


class _Encoder(nn.Module):
    img_size = 2

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image


class _Decoder(nn.Module):
    def forward(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return encoded, encoded


class _Fov(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, image: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        del features
        self.calls += 1
        return torch.full((image.shape[0],), 60.0)


def _minimal_depth_pro() -> DepthPro:
    model = DepthPro.__new__(DepthPro)
    nn.Module.__init__(model)
    model.encoder = _Encoder()
    model.decoder = _Decoder()
    model.head = nn.Identity()
    model.fov = _Fov()
    model._channels_last = False
    model._autocast_dtype = None
    return model


def test_fixed_focal_inference_skips_fov_network() -> None:
    model = _minimal_depth_pro()
    image = torch.ones((1, 1, 2, 2))

    prediction = model.infer(image, f_px=2.0)

    assert model.fov.calls == 0
    assert prediction["focallength_px"].item() == 2.0


def test_auto_focal_inference_runs_fov_network() -> None:
    model = _minimal_depth_pro()
    image = torch.ones((1, 1, 2, 2))

    model.infer(image, f_px=None)

    assert model.fov.calls == 1


def test_compile_for_inference_replaces_the_invoked_forward(
    monkeypatch: Any,
) -> None:
    model = _minimal_depth_pro()
    original_forward = model.forward
    compiled_calls: list[bool] = []

    def fake_compile(callable_: Any, **kwargs: Any) -> Any:
        assert callable_.__self__ is model
        assert kwargs == {"mode": "reduce-overhead", "fullgraph": False}

        def compiled(image: torch.Tensor, *, estimate_focal_length: bool = True):
            compiled_calls.append(estimate_focal_length)
            return original_forward(
                image,
                estimate_focal_length=estimate_focal_length,
            )

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    model.compile_for_inference()
    model.compile_for_inference()
    model.infer(torch.ones((1, 1, 2, 2)), f_px=2.0)

    assert compiled_calls == [False]


def test_nsight_reexecution_removes_parent_only_option() -> None:
    child = benchmark_depth_pro._without_nsight_parent_args(  # noqa: SLF001
        [
            "--output",
            "report.json",
            "--nsight-output=traces/depth",
            "--iterations",
            "4",
        ]
    )

    assert child == ["--output", "report.json", "--iterations", "4", "--_nsight-child"]
