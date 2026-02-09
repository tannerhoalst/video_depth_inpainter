#!/usr/bin/env python3
"""Customize TartanAir v2 camera models for standardized intrinsics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def _parse_csv_list(value: str) -> List[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def _rot_x(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def _rot_y(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def _rot_z(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def _euler_to_matrix(order: str, angles_deg: List[float]) -> np.ndarray:
    if len(angles_deg) != 3:
        raise ValueError("Expected 3 Euler angles.")
    order = order.lower()
    axes = {"x": _rot_x, "y": _rot_y, "z": _rot_z}
    R = np.eye(3, dtype=np.float32)
    for axis, deg in zip(order, angles_deg):
        if axis not in axes:
            raise ValueError(f"Invalid axis '{axis}' in order '{order}'")
        R = R @ axes[axis](math.radians(deg))
    return R


def _compute_pinhole_intrinsics(width: int, height: int, fov_x_deg: float) -> Dict[str, float]:
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    fx = (width * 0.5) / math.tan(math.radians(fov_x_deg) * 0.5)
    fy = fx
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy}


def _build_model_params(args: argparse.Namespace) -> List[Dict[str, object]]:
    if args.model_json:
        payload = json.loads(Path(args.model_json).read_text())
        if isinstance(payload, dict) and "models" in payload:
            payload = payload["models"]
        if not isinstance(payload, list):
            raise ValueError(
                'model JSON must be a list of camera model dicts or {"models": [...]}.'
            )
        return payload

    model_name = args.model
    if model_name not in {"pinhole", "doublesphere"}:
        raise ValueError(
            "Only pinhole or doublesphere are supported via CLI. Use --model-json for others."
        )

    width = int(args.width)
    height = int(args.height)
    if args.fx is None or args.fy is None or args.cx is None or args.cy is None:
        intr = _compute_pinhole_intrinsics(width, height, float(args.fov_x_deg))
        fx = args.fx if args.fx is not None else intr["fx"]
        fy = args.fy if args.fy is not None else intr["fy"]
        cx = args.cx if args.cx is not None else intr["cx"]
        cy = args.cy if args.cy is not None else intr["cy"]
    else:
        fx, fy, cx, cy = float(args.fx), float(args.fy), float(args.cx), float(args.cy)

    params: Dict[str, object] = {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": width,
        "height": height,
    }
    if model_name == "doublesphere":
        if args.alpha is None or args.xi is None or args.fov_degree is None:
            raise ValueError("--alpha, --xi, and --fov-degree are required for doublesphere.")
        params.update(
            {
                "alpha": float(args.alpha),
                "xi": float(args.xi),
                "fov_degree": float(args.fov_degree),
            }
        )

    R_raw_new = _euler_to_matrix(args.rotation_order, list(args.rotation_deg))
    return [
        {
            "name": model_name,
            "raw_side": args.raw_side,
            "params": params,
            "R_raw_new": R_raw_new.tolist(),
        }
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Customize TartanAir v2 camera models.")
    p.add_argument("--root", type=Path, required=True, help="TartanAir v2 root directory.")
    p.add_argument("--env", type=str, default="", help="Comma-separated env names.")
    p.add_argument(
        "--difficulty", type=str, default="", help="Comma-separated difficulties: easy,hard."
    )
    p.add_argument(
        "--trajectory-id",
        type=str,
        default="",
        help="Comma-separated trajectory IDs (e.g., P000,P001).",
    )
    p.add_argument(
        "--modality", type=str, default="image,depth", help="Comma-separated modalities."
    )
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--model-json", type=Path, help="JSON list of camera model dicts.")
    p.add_argument(
        "--model", type=str, default="pinhole", help="Camera model name (pinhole or doublesphere)."
    )
    p.add_argument("--raw-side", type=str, default="left", choices=["left", "right"])
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=640)
    p.add_argument("--fx", type=float, help="Focal length fx (pixels).")
    p.add_argument("--fy", type=float, help="Focal length fy (pixels).")
    p.add_argument("--cx", type=float, help="Principal point cx (pixels).")
    p.add_argument("--cy", type=float, help="Principal point cy (pixels).")
    p.add_argument(
        "--fov-x-deg", type=float, default=90.0, help="Fallback horizontal FOV (degrees)."
    )
    p.add_argument("--alpha", type=float, help="DoubleSphere alpha.")
    p.add_argument("--xi", type=float, help="DoubleSphere xi.")
    p.add_argument("--fov-degree", type=float, help="DoubleSphere fov_degree.")
    p.add_argument("--rotation-order", type=str, default="xyz", help="Euler order for R_raw_new.")
    p.add_argument("--rotation-deg", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if str(args.device).lower() != "cuda":
        raise SystemExit(
            "TartanAir customize requires CUDA for production performance. "
            f"Got --device={args.device!r}."
        )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required but not available in this environment.")

    try:
        import tartanair as ta  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Failed to import tartanair: {exc}") from exc

    ta.init(str(args.root))

    envs = _parse_csv_list(args.env)
    diffs = _parse_csv_list(args.difficulty)
    trajs = _parse_csv_list(args.trajectory_id)
    mods = _parse_csv_list(args.modality)

    model_params = _build_model_params(args)
    ta.customize(
        env=envs,
        difficulty=diffs,
        trajectory_id=trajs,
        modality=mods,
        new_camera_models_params=model_params,
        num_workers=int(args.num_workers),
        device=str(args.device),
    )


if __name__ == "__main__":
    main()
