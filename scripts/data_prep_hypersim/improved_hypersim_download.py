#!/usr/bin/env python3

# cd /home/thoalst/dev/ml-hypersim/contrib/99991
# python3 -m venv hypersim-env
# source hypersim-env/bin/activate
# pip install -r requirements.txt
# python improved_hypersim_download.py

import argparse
import csv
import json
import os
import random
import re
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

# ==========================
# USER CONFIGURATION
# ==========================

DEFAULT_TARGET_DIR = Path("/mnt/vrdata/depth_ground_truth/hypersim")
# Recommended: 40-80 total scenes split across train/val/test.
DEFAULT_TOTAL_SCENES = 80
DEFAULT_VAL_RATIO = 0.125
DEFAULT_TEST_RATIO = 0.125
DEFAULT_REQUIRED_CAMS = ["cam_00"]
DEFAULT_EXCLUDE_BY_CAM = {
    "cam_00": {"ai_051_005", "ai_055_010"},
}

# Files we want to extract
KEEP_KEYWORDS = [
    "color.hdf5",
    "depth_meters.hdf5",
    "camera_keyframe",         # include positions/orientations/intrinsics if present
    "metadata_camera_parameters.csv",
    "metadata_cameras.csv",
    "metadata_scene.csv",
]

BASE_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes"
SPLIT_URL = (
    "https://raw.githubusercontent.com/apple/ml-hypersim/main/evermotion_dataset/analysis/"
    "metadata_images_split_scene_v1.csv"
)

CHUNK_SIZE = 1024 * 1024   # 1MB chunks
MAX_RETRIES = 5


def _write(msg: str) -> None:
    tqdm.write(msg)

# ==========================
# HELPER FUNCTIONS
# ==========================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download a subset of Hypersim scenes.")
    p.add_argument("--root", type=Path, default=DEFAULT_TARGET_DIR, help="Target root for Hypersim scenes.")
    p.add_argument("--scenes", type=str, help="Comma-separated scene list (overrides split sampling).")
    p.add_argument("--scenes-file", type=Path, help="Text file with one scene per line.")
    p.add_argument("--exclude-scenes", type=str, help="Comma-separated scene list to exclude.")
    p.add_argument("--exclude-scenes-file", type=Path, help="Text file with one scene per line to exclude.")
    p.add_argument("--split-file", type=Path, help="CSV with scene splits (metadata_images_split_scene_v1.csv).")
    p.add_argument("--split-url", type=str, default=SPLIT_URL, help="URL to download split CSV if missing.")
    p.add_argument("--total-scenes", type=int, help="Total scenes to select when sampling.")
    p.add_argument("--train-scenes", type=int, help="Train scene count.")
    p.add_argument("--val-scenes", type=int, help="Val scene count.")
    p.add_argument("--test-scenes", type=int, help="Test scene count.")
    p.add_argument(
        "--required-cams",
        type=str,
        default="cam_00",
        help="Comma-separated camera names required per scene (default: cam_00). Use empty string to disable.",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed for sampling/splitting.")
    p.add_argument("--split-out", type=Path, help="Write JSON split list to this path.")
    p.add_argument("--keep-zip", action="store_true", help="Keep downloaded ZIPs.")
    p.add_argument("--no-fill-missing", action="store_true", help="Do not replace scenes missing required cams.")
    p.add_argument(
        "--skip-existing-scenes",
        action="store_true",
        help="Skip downloads for scenes that already exist on disk.",
    )
    p.add_argument("--dry-run", action="store_true", help="Print selected scenes and exit.")
    p.add_argument("--workers", type=int, default=1, help="Reserved for future parallelism.")
    return p.parse_args()


def download_with_resume(url, out_path, progress: tqdm | None = None):
    """Download a file with resume, progress bar, and retry logic."""
    out_path = str(out_path)
    temp_path = out_path + ".part"

    # Check existing partial file
    resume_byte_pos = os.path.getsize(temp_path) if os.path.exists(temp_path) else 0
    headers = {}
    if resume_byte_pos > 0:
        headers["Range"] = f"bytes={resume_byte_pos}-"

    # Start request
    for attempt in range(MAX_RETRIES):
        local_progress = None
        try:
            response = requests.get(url, headers=headers, stream=True, timeout=30)
            total_size = int(response.headers.get("content-length", 0)) + resume_byte_pos

            mode = "ab" if resume_byte_pos > 0 else "wb"

            if progress is None:
                local_progress = tqdm(
                    total=total_size,
                    initial=resume_byte_pos,
                    unit="B",
                    unit_scale=True,
                    desc=os.path.basename(out_path),
                    dynamic_ncols=True,
                )
                pbar = local_progress
            else:
                progress.reset(total=total_size)
                progress.n = resume_byte_pos
                progress.unit = "B"
                progress.unit_scale = True
                progress.unit_divisor = 1024
                progress.refresh()
                pbar = progress

            with open(temp_path, mode) as f:
                for chunk in response.iter_content(CHUNK_SIZE):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

            # Move into place
            os.rename(temp_path, out_path)
            if local_progress is not None:
                local_progress.close()
            return True

        except Exception as e:
            if local_progress is not None:
                local_progress.close()
            _write(f"!! ERROR downloading {url} (attempt {attempt+1}/{MAX_RETRIES}): {e}")
            time.sleep(2)

    _write(f"!! FAILED to download {url}")
    return False


def extract_selected(zip_path, scene_name, target_dir, progress: tqdm | None = None):
    """Extract only files that contain needed keywords."""
    with zipfile.ZipFile(zip_path, "r") as z:
        entries = [
            entry
            for entry in z.infolist()
            if not entry.is_dir() and any(key in entry.filename for key in KEEP_KEYWORDS)
        ]
        if progress is not None:
            progress.reset(total=len(entries))
            progress.set_description(scene_name)
            progress.unit = "file"
            progress.unit_scale = False
            progress.refresh()

        for entry in entries:
            # Build output path
            out_path = os.path.join(str(target_dir), entry.filename)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            # Extract
            with z.open(entry) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            if progress is not None:
                progress.update(1)


def _read_scenes_file(path: Path) -> list[str]:
    scenes = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        scenes.append(line)
    return scenes


def _parse_scenes_arg(value: str) -> list[str]:
    return [s.strip() for s in value.split(",") if s.strip()]


def _parse_cams(value: str | None) -> list[str]:
    if value is None:
        return []
    raw = value.strip()
    if not raw or raw.lower() in {"none", "null", "off"}:
        return []
    return [c.strip() for c in raw.split(",") if c.strip()]


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen = set()
    out: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _normalize_scene(value: str) -> str:
    match = re.search(r"(ai_\\d+_\\d+)", value)
    return match.group(1) if match else value.strip()


def _scene_has_any_data(scene_dir: Path) -> bool:
    if not scene_dir.exists():
        return False
    if not (scene_dir / "_detail" / "metadata_scene.csv").exists():
        return False
    images_dir = scene_dir / "images"
    if not images_dir.exists():
        return False
    if not any(images_dir.rglob("*.color.hdf5")):
        return False
    if not any(images_dir.rglob("*.depth_meters.hdf5")):
        return False
    return True


def _scene_has_cam(scene_dir: Path, cam: str) -> bool:
    if not scene_dir.exists():
        return False
    images_dir = scene_dir / "images"
    color_dir = images_dir / f"scene_{cam}_final_hdf5"
    depth_dir = images_dir / f"scene_{cam}_geometry_hdf5"
    if not color_dir.exists() or not depth_dir.exists():
        return False
    if not any(color_dir.glob("*.color.hdf5")):
        return False
    if not any(depth_dir.glob("*.depth_meters.hdf5")):
        return False

    detail_cam_dir = scene_dir / "_detail" / cam
    if not detail_cam_dir.exists():
        return False
    required = [
        "camera_keyframe_positions.hdf5",
        "camera_keyframe_orientations.hdf5",
        "camera_keyframe_frame_indices.hdf5",
    ]
    return all((detail_cam_dir / name).exists() for name in required)


def _pick_column(
    headers: list[str],
    preferred: list[str],
    contains: str | None = None,
    exclude: list[str] | None = None,
) -> str | None:
    for name in preferred:
        if name in headers:
            return name
    if contains:
        for name in headers:
            if contains in name and not (exclude and any(x in name for x in exclude)):
                return name
    return None


def _load_split_csv(path: Path) -> dict[str, list[str]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit(f"Split CSV has no header: {path}")
        headers = [h.strip() for h in reader.fieldnames]
        scene_key = _pick_column(headers, ["scene_name", "scene"], contains="scene", exclude=["type"])
        split_key = _pick_column(headers, ["split", "partition", "subset"], contains="split")
        if scene_key is None or split_key is None:
            raise SystemExit(f"Could not find scene/split columns in {path} (headers: {headers})")

        splits: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        for row in reader:
            scene_raw = row.get(scene_key, "")
            split_raw = row.get(split_key, "")
            if not scene_raw or not split_raw:
                continue
            scene = _normalize_scene(scene_raw)
            split = split_raw.strip().lower()
            if split.startswith("train"):
                splits["train"].add(scene)
            elif split.startswith("val"):
                splits["val"].add(scene)
            elif split.startswith("test"):
                splits["test"].add(scene)

    return {k: sorted(v) for k, v in splits.items()}


def _download_split_csv(url: str, out_path: Path) -> Path:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(resp.content)
    return out_path


def _resolve_counts(
    total: int | None,
    train: int | None,
    val: int | None,
    test: int | None,
    default_total: int,
) -> tuple[int, int, int, int]:
    if total is None:
        if train is not None and val is not None and test is not None:
            total = train + val + test
        else:
            total = default_total

    val_count = val if val is not None else max(1, int(round(total * DEFAULT_VAL_RATIO)))
    test_count = test if test is not None else max(1, int(round(total * DEFAULT_TEST_RATIO)))
    train_count = train if train is not None else total - val_count - test_count

    if train_count <= 0:
        raise SystemExit(f"Invalid split counts: train={train_count}, val={val_count}, test={test_count}")
    if train_count + val_count + test_count != total:
        raise SystemExit(
            f"Split counts do not sum to total ({total}): train={train_count}, val={val_count}, test={test_count}"
        )
    return total, train_count, val_count, test_count


def _write_splits(path: Path, splits: dict[str, list[str]], seed: int, total: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "total_scenes": total,
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    path.write_text(json.dumps(payload, indent=2))
    for split_name, scenes in splits.items():
        (path.parent / f"{split_name}.txt").write_text("\n".join(scenes) + "\n")


def _filter_excluded_splits(splits: dict[str, list[str]], exclude: set[str]) -> list[str]:
    removed: list[str] = []
    for split_name, scenes in splits.items():
        kept: list[str] = []
        for scene in scenes:
            if scene in exclude:
                removed.append(scene)
                continue
            kept.append(scene)
        splits[split_name] = kept
    return removed


def _find_missing_by_split(
    splits: dict[str, list[str]],
    target_dir: Path,
    required_cams: list[str],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    missing_by_split = {k: [] for k in splits}
    missing_detail: dict[str, list[str]] = {}
    if not required_cams:
        return missing_by_split, missing_detail
    for split_name, scenes in splits.items():
        for scene in scenes:
            scene_dir = target_dir / scene
            missing = [cam for cam in required_cams if not _scene_has_cam(scene_dir, cam)]
            if missing:
                missing_by_split[split_name].append(scene)
                missing_detail[scene] = missing
    return missing_by_split, missing_detail


# ==========================
# MAIN
# ==========================

def main():
    args = parse_args()

    target_dir = args.root
    os.makedirs(target_dir, exist_ok=True)

    explicit_scenes: list[str] = []
    if args.scenes:
        explicit_scenes.extend(_parse_scenes_arg(args.scenes))
    if args.scenes_file:
        explicit_scenes.extend(_read_scenes_file(args.scenes_file))
    explicit_scenes = _dedupe_keep_order(explicit_scenes)
    required_cams = _parse_cams(args.required_cams)

    exclude_scenes: set[str] = set()
    if required_cams:
        for cam in required_cams:
            exclude_scenes.update(DEFAULT_EXCLUDE_BY_CAM.get(cam, set()))
    if args.exclude_scenes:
        exclude_scenes.update(_parse_scenes_arg(args.exclude_scenes))
    if args.exclude_scenes_file:
        exclude_scenes.update(_read_scenes_file(args.exclude_scenes_file))

    split_pool: dict[str, list[str]] | None = None
    target_counts: dict[str, int] | None = None

    if explicit_scenes:
        if exclude_scenes:
            explicit_scenes = [s for s in explicit_scenes if s not in exclude_scenes]
        default_total = len(explicit_scenes)
        total, train_count, val_count, test_count = _resolve_counts(
            args.total_scenes, args.train_scenes, args.val_scenes, args.test_scenes, default_total
        )
        if total > len(explicit_scenes):
            raise SystemExit(f"Requested {total} scenes, but only {len(explicit_scenes)} provided.")
        rng = random.Random(args.seed)
        scenes = explicit_scenes[:]
        rng.shuffle(scenes)
        scenes = scenes[:total]
        splits = {
            "train": scenes[:train_count],
            "val": scenes[train_count : train_count + val_count],
            "test": scenes[train_count + val_count : total],
        }
    else:
        default_total = DEFAULT_TOTAL_SCENES
        total, train_count, val_count, test_count = _resolve_counts(
            args.total_scenes, args.train_scenes, args.val_scenes, args.test_scenes, default_total
        )

        split_path = args.split_file
        if split_path is None:
            split_path = target_dir / "metadata_images_split_scene_v1.csv"
            if not split_path.exists() and args.split_url:
                try:
                    split_path = _download_split_csv(args.split_url, split_path)
                except Exception as exc:  # noqa: BLE001
                    raise SystemExit(
                        f"Failed to download split file ({args.split_url}): {exc}. "
                        "Provide --split-file or --scenes."
                    )
        if split_path is None or not split_path.exists():
            raise SystemExit("No split file available; provide --split-file or --scenes.")

        split_pool = _load_split_csv(split_path)
        if exclude_scenes:
            for split_name, scenes in split_pool.items():
                split_pool[split_name] = [s for s in scenes if s not in exclude_scenes]

        rng = random.Random(args.seed)
        if train_count > len(split_pool["train"]):
            raise SystemExit(f"Not enough train scenes in split file ({len(split_pool['train'])})")
        if val_count > len(split_pool["val"]):
            raise SystemExit(f"Not enough val scenes in split file ({len(split_pool['val'])})")
        if test_count > len(split_pool["test"]):
            raise SystemExit(f"Not enough test scenes in split file ({len(split_pool['test'])})")

        splits = {
            "train": rng.sample(split_pool["train"], train_count),
            "val": rng.sample(split_pool["val"], val_count),
            "test": rng.sample(split_pool["test"], test_count),
        }

    target_counts = {"train": train_count, "val": val_count, "test": test_count}

    split_out = args.split_out
    if split_out is None:
        split_out = target_dir / "splits" / f"hypersim_{total}_scenes.json"
    _write_splits(split_out, splits, args.seed, total)

    scenes = splits["train"] + splits["val"] + splits["test"]

    if args.dry_run:
        return

    def _filter_existing(scene_list: list[str]) -> list[str]:
        if not args.skip_existing_scenes:
            return scene_list
        return [scene for scene in scene_list if not _scene_has_any_data(target_dir / scene)]

    initial_downloads = _filter_existing(scenes)
    scene_progress = tqdm(
        total=len(initial_downloads),
        desc="Scenes",
        unit="scene",
        position=0,
        leave=True,
        dynamic_ncols=True,
    )
    scene_detail = tqdm(
        total=0,
        desc="Scene",
        unit="B",
        unit_scale=True,
        position=1,
        leave=False,
        dynamic_ncols=True,
    )

    def _download_scene(scene: str) -> bool:
        url = f"{BASE_URL}/{scene}.zip"
        zip_path = os.path.join(str(target_dir), f"{scene}.zip")
        scene_detail.set_description(scene)
        success = download_with_resume(url, zip_path, progress=scene_detail)
        if not success:
            _write(f"Skipping {scene} because download failed.")
            return False
        extract_selected(zip_path, scene, target_dir, progress=scene_detail)
        if not args.keep_zip:
            os.remove(zip_path)
        return True

    def _download_scenes(scene_list: list[str]) -> None:
        for scene in scene_list:
            if _download_scene(scene):
                scene_progress.update(1)
            else:
                scene_progress.total = max(0, scene_progress.total - 1)
                scene_progress.refresh()

    splits_changed = False
    try:
        _download_scenes(initial_downloads)

        if required_cams:
            missing_by_split, missing_detail = _find_missing_by_split(splits, target_dir, required_cams)
            missing_total = sum(len(v) for v in missing_by_split.values())
            if missing_total:
                _write(f"[warn] {missing_total} scenes missing required cams: {sorted(required_cams)}")
                examples = list(missing_detail.items())[:5]
                if examples:
                    for scene, cams in examples:
                        _write(f"  - {scene}: missing {','.join(cams)}")
                for split_name, missing_scenes in missing_by_split.items():
                    if missing_scenes:
                        splits[split_name] = [s for s in splits[split_name] if s not in missing_scenes]
                splits_changed = True

            fill_missing = not args.no_fill_missing
            if fill_missing and split_pool is not None:
                rng = random.Random(args.seed)
                selected = set(splits["train"] + splits["val"] + splits["test"])
                rounds = 0
                while rounds < 3:
                    rounds += 1
                    needed_by_split = {
                        name: max(0, target_counts[name] - len(splits[name])) for name in splits
                    }
                    needed_total = sum(needed_by_split.values())
                    if needed_total == 0:
                        break

                    new_scenes: list[str] = []
                    for split_name, needed in needed_by_split.items():
                        if needed <= 0:
                            continue
                        candidates = [
                            s for s in split_pool[split_name]
                            if s not in selected and s not in exclude_scenes
                        ]
                        if not candidates:
                            _write(f"[warn] no replacement candidates available for {split_name}")
                            continue
                        picks = rng.sample(candidates, min(needed, len(candidates)))
                        splits[split_name].extend(picks)
                        new_scenes.extend(picks)
                        selected.update(picks)
                        if len(picks) < needed:
                            _write(f"[warn] only {len(picks)}/{needed} replacements available for {split_name}")

                    if not new_scenes:
                        break

                    splits_changed = True
                    replacement_downloads = _filter_existing(new_scenes)
                    if replacement_downloads:
                        scene_progress.total += len(replacement_downloads)
                        scene_progress.refresh()
                        _download_scenes(replacement_downloads)

                    missing_by_split, missing_detail = _find_missing_by_split(splits, target_dir, required_cams)
                    missing_total = sum(len(v) for v in missing_by_split.values())
                    if missing_total:
                        _write(f"[warn] {missing_total} replacement scenes missing required cams.")
                        examples = list(missing_detail.items())[:5]
                        if examples:
                            for scene, cams in examples:
                                _write(f"  - {scene}: missing {','.join(cams)}")
                        for split_name, missing_scenes in missing_by_split.items():
                            if missing_scenes:
                                splits[split_name] = [
                                    s for s in splits[split_name] if s not in missing_scenes
                                ]
                                for scene in missing_scenes:
                                    selected.discard(scene)

            final_missing_by_split, _final_detail = _find_missing_by_split(splits, target_dir, required_cams)
            final_missing = sum(len(v) for v in final_missing_by_split.values())
            if splits_changed:
                total = sum(len(v) for v in splits.values())
                _write_splits(split_out, splits, args.seed, total)
            if final_missing:
                _write(f"[warn] {final_missing} scenes still missing required cams in the final split.")
            deficit = sum(max(0, target_counts[name] - len(splits[name])) for name in splits)
            if deficit:
                _write(f"[warn] {deficit} scenes short of the requested split counts.")
    finally:
        scene_detail.close()
        scene_progress.close()


if __name__ == "__main__":
    main()
