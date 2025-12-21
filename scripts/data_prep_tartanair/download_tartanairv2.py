#!/usr/bin/env python3

"""Download TartanAir-V2 using the tartanair Python package.

Example:
  source .venv/bin/activate
  python scripts/data_prep_tartanair/download_tartanairv2.py \\
    --root /mnt/vrdata/depth_ground_truth/tartanair \\
    --scenes ArchVizTinyHouseDay,Office2 \\
    --difficulties easy \\
    --modalities image,depth \\
    --cameras lcam_front \\
    --workers 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import inspect
from typing import List, Optional, Sequence


def _parse_csv(value: Optional[str]) -> List[str]:
    if value is None:
        return []
    parts = [p.strip() for p in value.split(",")]
    return [p for p in parts if p]


def _normalize_difficulties(diffs: Sequence[str]) -> List[str]:
    out: List[str] = []
    for d in diffs:
        low = d.lower()
        if low in {"easy", "hard"}:
            out.append(low)
        else:
            out.append(d)
    return out


def _resolve_all(label: str, items: List[str], all_values: Sequence[str]) -> List[str]:
    if not items:
        return items
    if any(x.lower() == "all" for x in items):
        if not all_values:
            raise SystemExit(f"Requested {label}=all, but tartanair returned no values for {label}.")
        return list(all_values)
    return items


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download TartanAir-V2 with tartanair.")
    p.add_argument(
        "--root",
        required=True,
        help="Download root passed to tartanair.init().",
    )
    p.add_argument(
        "--scenes",
        required=True,
        help="Comma-separated env names (e.g., ArchVizTinyHouseDay) or 'all'.",
    )
    p.add_argument(
        "--difficulties",
        default="easy",
        help="Comma-separated list or 'all' (default: easy).",
    )
    p.add_argument(
        "--modalities",
        default="image,depth",
        help="Comma-separated list or 'all' (default: image,depth).",
    )
    p.add_argument(
        "--cameras",
        default="lcam_front",
        help="Comma-separated list or 'all' (default: lcam_front).",
    )
    p.add_argument(
        "--trajectory-ids",
        help="Comma-separated list like P000,P001 (default: all).",
    )
    p.add_argument("--workers", type=int, default=4, help="Number of download workers (default: 4).")
    p.add_argument(
        "--delete-zip",
        dest="delete_zip",
        action="store_true",
        default=True,
        help="Delete zip files after unzip (default).",
    )
    p.add_argument(
        "--keep-zip",
        dest="delete_zip",
        action="store_false",
        help="Keep zip files after unzip.",
    )
    p.add_argument("--dry-run", action="store_true", help="Print resolved config and exit.")
    p.add_argument("--unzip", dest="unzip", action="store_true", help="Unzip after download (default).")
    p.add_argument("--no-unzip", dest="unzip", action="store_false", help="Leave zip files on disk.")
    p.set_defaults(unzip=True)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    root = Path(args.root).expanduser()
    root.mkdir(parents=True, exist_ok=True)

    try:
        import tartanair as ta
    except ImportError as exc:
        print(
            "tartanair is not installed. Activate .venv and run: pip install tartanair",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    if args.delete_zip and not args.unzip:
        raise SystemExit("--delete-zip requires --unzip.")

    ta.init(str(root))

    scenes = _parse_csv(args.scenes)
    if not scenes:
        raise SystemExit("No scenes provided. Use --scenes <env1,env2> or --scenes all.")
    difficulties = _normalize_difficulties(_parse_csv(args.difficulties))
    modalities = _parse_csv(args.modalities)
    cameras = _parse_csv(args.cameras)
    traj_ids = _parse_csv(args.trajectory_ids) if args.trajectory_ids else []

    wants_all = any(x.lower() == "all" for x in scenes + difficulties + modalities + cameras)
    all_data = ta.get_all_data() if wants_all else {}

    scenes = _resolve_all("scenes", scenes, all_data.get("env", []))
    difficulties = _resolve_all("difficulties", difficulties, all_data.get("difficulty", []))
    modalities = _resolve_all("modalities", modalities, all_data.get("modality", []))
    cameras = _resolve_all("cameras", cameras, all_data.get("camera_name", []))

    if traj_ids and any(x.lower() == "all" for x in traj_ids):
        traj_ids = []

    download_kwargs = {
        "env": scenes,
        "difficulty": difficulties,
        "modality": modalities,
        "camera_name": cameras,
    }
    if traj_ids:
        download_kwargs["trajectory_id"] = traj_ids

    print("TartanAir-V2 download config:")
    print(f"  root: {root}")
    print(f"  scenes: {scenes}")
    print(f"  difficulties: {difficulties}")
    print(f"  modalities: {modalities}")
    print(f"  cameras: {cameras}")
    print(f"  trajectory_ids: {traj_ids if traj_ids else 'all'}")
    print(f"  workers: {args.workers}")
    print(f"  unzip: {args.unzip}")
    print(f"  delete_zip: {args.delete_zip}")

    if args.dry_run:
        return

    download_fn = ta.download
    supports_delete = False
    params = {}
    accepts_kwargs = False
    try:
        sig = inspect.signature(download_fn)
        params = sig.parameters
        supports_delete = "delete_zip" in params
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        print("Note: could not inspect tartanair.download(); passing minimal arguments.")
        params = {}
        supports_delete = False
        accepts_kwargs = False

    if args.delete_zip and not supports_delete:
        print("Note: tartanair.download() does not support delete_zip; will clean up zips after download.")

    preexisting_zips = set()
    if args.delete_zip and not supports_delete:
        preexisting_zips = {p for p in root.rglob("*.zip") if p.is_file()}

    def _choose_param(names: Sequence[str]) -> Optional[str]:
        for name in names:
            if name in params:
                return name
        if accepts_kwargs:
            return names[0]
        return None

    call_kwargs = dict(download_kwargs)
    if params or accepts_kwargs:
        unzip_name = _choose_param(["unzip"])
        if unzip_name:
            call_kwargs[unzip_name] = args.unzip
        else:
            print("Note: tartanair.download() does not accept unzip in this version; ignoring.")

        if supports_delete:
            call_kwargs["delete_zip"] = args.delete_zip

        workers_name = _choose_param(
            ["num_workers", "workers", "n_workers", "num_processes"]
        )
        if workers_name:
            call_kwargs[workers_name] = args.workers
        else:
            print("Note: tartanair.download() does not accept a workers argument; ignoring.")

    download_fn(**call_kwargs)

    if args.delete_zip and not supports_delete:
        post_zips = [p for p in root.rglob("*.zip") if p.is_file()]
        new_zips = [p for p in post_zips if p not in preexisting_zips]
        if new_zips:
            for zp in new_zips:
                try:
                    zp.unlink()
                except OSError as exc:
                    print(f"Warning: failed to delete {zp}: {exc}")
            print(f"Deleted {len(new_zips)} zip files.")
        else:
            print("No new zip files found to delete.")


if __name__ == "__main__":
    main()
