#!/usr/bin/env python3
"""Download TartanAir v2 subsets using the tartanair API."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List


def _parse_csv_list(value: str) -> List[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download TartanAir v2 data via the tartanair API.")
    p.add_argument("--root", type=Path, required=True, help="TartanAir v2 root directory.")
    p.add_argument("--env", type=str, default="", help="Comma-separated env names (empty = all).")
    p.add_argument("--difficulty", type=str, default="", help="Comma-separated difficulties: easy,hard (empty = all).")
    p.add_argument(
        "--modalities",
        type=str,
        default="image,depth",
        help="Comma-separated modalities (e.g., image,depth,seg,imu,lidar,flow).",
    )
    p.add_argument(
        "--cameras",
        type=str,
        default="lcam_front",
        help="Comma-separated camera names (e.g., lcam_front,lcam_left).",
    )
    p.add_argument("--config", type=Path, help="Optional YAML config (tartanair format).")
    p.add_argument("--all", action="store_true", help="Download the entire dataset.")
    p.add_argument("--unzip", action="store_true", help="Unzip after download.")
    p.add_argument("--num-workers", type=int, default=4, help="Download workers.")
    p.add_argument("--delete-zip", action="store_true", help="Delete top-level .zip files after unzip.")
    return p.parse_args()


def _delete_zip_files(root: Path) -> None:
    for path in root.glob("*.zip"):
        path.unlink()


def main() -> None:
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)

    try:
        import tartanair as ta  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Failed to import tartanair: {exc}") from exc

    ta.init(str(args.root))

    if args.all:
        payload = ta.get_all_data()
        ta.download_multi_thread(
            **payload,
            unzip=bool(args.unzip),
            num_workers=int(args.num_workers),
        )
    else:
        envs = _parse_csv_list(args.env)
        diffs = _parse_csv_list(args.difficulty)
        mods = _parse_csv_list(args.modalities)
        cams = _parse_csv_list(args.cameras)
        config_path = str(args.config) if args.config else None
        ta.download_multi_thread(
            env=envs,
            difficulty=diffs,
            modality=mods,
            camera_name=cams,
            config=config_path,
            unzip=bool(args.unzip),
            num_workers=int(args.num_workers),
        )

    if args.delete_zip and args.unzip:
        _delete_zip_files(args.root)


if __name__ == "__main__":
    main()
