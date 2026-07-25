#!/usr/bin/env python3
"""Direct downloader for TartanAir v2 using Hugging Face Hub."""

from __future__ import annotations

import argparse
import queue
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set

try:
    import requests
    from huggingface_hub import HfApi, hf_hub_url
    from tqdm import tqdm
except ImportError:
    raise SystemExit("Error: Please install huggingface_hub (pip install huggingface_hub)")

from temporal_depth.config import load_config

# --- V2 Repository ID ---
REPO_ID = "theairlabcmu/tartanair2"
REPO_TYPE = "dataset"
CHUNK_SIZE = 4 * 1024 * 1024


@dataclass(frozen=True)
class DownloadTask:
    path_in_repo: str
    size: int


def _apply_config_defaults(parser: argparse.ArgumentParser, defaults: Dict[str, object]) -> None:
    if not defaults:
        return
    valid = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid)
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown)}")
    parser.set_defaults(**defaults)


def _ensure_path(value: object) -> Path:
    if isinstance(value, Path):
        return value
    if value is None:
        raise SystemExit("Missing required path value.")
    return Path(str(value))


def _split_csv(value: object) -> List[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    raise SystemExit(f"Expected string or list for CSV fields, got {type(value).__name__}")


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    pre_args, _ = pre.parse_known_args()
    defaults = load_config(pre_args.config)

    p = argparse.ArgumentParser(description="Direct download for TartanAir from Hugging Face.")
    p.add_argument("--config", type=Path, help="Optional YAML/JSON config.")
    p.add_argument("--root", type=Path, help="Root directory to save data.")
    p.add_argument("--env", type=str, help="Comma-separated environments (e.g. Office,Downtown).")
    p.add_argument("--difficulty", type=str, default="easy", help="Comma-separated: easy, hard.")
    p.add_argument(
        "--modalities",
        type=str,
        default="image,depth",
        help="Comma-separated: image, depth, flow, etc.",
    )
    p.add_argument(
        "--cameras",
        type=str,
        default="lcam_front",
        help="Comma-separated: lcam_front, lcam_right, etc.",
    )
    p.add_argument("--num-workers", type=int, default=4, help="Number of parallel downloads.")
    p.add_argument("--keep-zips", action="store_true", help="Keep zip files after extraction.")
    # No legacy flags: keep CLI strict.
    _apply_config_defaults(p, defaults)
    return p.parse_args()


def get_target_filenames(modalities: List[str], cameras: List[str]) -> Set[str]:
    """Generates the zip filenames we are looking for (e.g., 'image_lcam_front')."""
    targets = set()
    for mod in modalities:
        for cam in cameras:
            targets.add(f"{mod}_{cam}")
    return targets


def filter_files_for_env(
    all_files: Dict[str, int], env: str, difficulty: str, targets: Set[str]
) -> List[DownloadTask]:
    """Filters the full file list for a specific Env and Difficulty."""
    found_paths: List[DownloadTask] = []
    diff_lower = difficulty.lower()

    for path, size in all_files.items():
        if not path.endswith(".zip"):
            continue

        parts = path.split("/")

        # V2 Structure often: Env/Data_difficulty/modality_camera.zip
        if len(parts) < 3:
            continue

        # Check Environment (Case sensitive usually)
        if parts[0] != env:
            continue

        folder_name = parts[1].lower()  # e.g., "data_easy", "easy"
        filename = parts[-1]
        name_no_ext = filename.replace(".zip", "")

        # Check difficulty match
        if diff_lower not in folder_name:
            continue

        # Check target match (modality_camera)
        if name_no_ext in targets:
            found_paths.append(DownloadTask(path_in_repo=path, size=int(size or 0)))

    return found_paths


def _list_repo_files_with_sizes() -> Dict[str, int]:
    api = HfApi()
    info = api.dataset_info(REPO_ID, files_metadata=True)
    siblings = info.siblings or []
    return {sibling.rfilename: int(sibling.size or 0) for sibling in siblings}


def _download_and_extract(
    task: DownloadTask,
    local_root: Path,
    keep_zips: bool,
    session: requests.Session,
    worker_bar: tqdm,
) -> str | None:
    destination_zip = local_root / task.path_in_repo
    extract_dir = destination_zip.parent
    extract_dir.mkdir(parents=True, exist_ok=True)

    parts = task.path_in_repo.split("/")
    name = Path(task.path_in_repo).stem
    if len(parts) >= 2:
        scene_label = f"{parts[0]}/{parts[1]}/{name}"
    else:
        scene_label = name

    total = task.size if task.size > 0 else None
    worker_bar.reset(total=total)
    worker_bar.set_description_str(scene_label)
    worker_bar.refresh()

    try:
        url = hf_hub_url(repo_id=REPO_ID, filename=task.path_in_repo, repo_type=REPO_TYPE)
        with session.get(url, stream=True, timeout=30) as response:
            response.raise_for_status()
            with open(destination_zip, "wb") as handle:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    worker_bar.update(len(chunk))

        with zipfile.ZipFile(destination_zip, "r") as zip_ref:
            zip_ref.extractall(extract_dir)

        if not keep_zips:
            destination_zip.unlink(missing_ok=True)
        return None
    except Exception as exc:
        if destination_zip.exists():
            try:
                destination_zip.unlink()
            except OSError:
                pass
        return f"Failed: {task.path_in_repo} | Error: {exc}"
    finally:
        worker_bar.set_description_str("idle")
        worker_bar.refresh()


def _worker_loop(
    task_queue: queue.Queue,
    local_root: Path,
    keep_zips: bool,
    macro_bar: tqdm,
    worker_bar: tqdm,
) -> None:
    session = requests.Session()
    while True:
        task = task_queue.get()
        if task is None:
            task_queue.task_done()
            break
        error = _download_and_extract(task, local_root, keep_zips, session, worker_bar)
        if error:
            tqdm.write(error)
        else:
            macro_bar.update(1)
        task_queue.task_done()
    session.close()


def main():
    args = parse_args()
    if args.root is None:
        raise SystemExit("Provide --root (or set root in --config).")
    args.root = _ensure_path(args.root)

    envs = _split_csv(args.env)
    if not envs:
        raise SystemExit("Provide --env (or set env in --config).")
    diffs = _split_csv(args.difficulty)
    mods = _split_csv(args.modalities)
    cams = _split_csv(args.cameras)

    targets = get_target_filenames(mods, cams)
    download_tasks = []

    try:
        all_repo_files = _list_repo_files_with_sizes()
    except Exception as e:
        raise SystemExit(f"Failed to list repo files: {e}")

    download_tasks: List[DownloadTask] = []
    seen = set()
    for env in envs:
        for diff in diffs:
            tasks = filter_files_for_env(all_repo_files, env, diff, targets)
            for task in tasks:
                if task.path_in_repo in seen:
                    continue
                seen.add(task.path_in_repo)
                download_tasks.append(task)

    if not download_tasks:
        raise SystemExit("No files found to download. Please check your environment names.")

    worker_count = max(1, min(args.num_workers, len(download_tasks)))
    task_queue: queue.Queue = queue.Queue()
    for task in download_tasks:
        task_queue.put(task)
    for _ in range(worker_count):
        task_queue.put(None)

    with tqdm(
        total=len(download_tasks),
        desc="Scenes",
        unit="scene",
        position=0,
        dynamic_ncols=True,
        leave=True,
    ) as macro_bar:
        worker_bars = [
            tqdm(
                total=0,
                desc=f"worker-{idx + 1}",
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                position=idx + 1,
                dynamic_ncols=True,
                leave=True,
            )
            for idx in range(worker_count)
        ]
        threads = []
        for idx in range(worker_count):
            thread = threading.Thread(
                target=_worker_loop,
                args=(task_queue, args.root, args.keep_zips, macro_bar, worker_bars[idx]),
                daemon=True,
            )
            thread.start()
            threads.append(thread)

        task_queue.join()
        for thread in threads:
            thread.join()
        for bar in worker_bars:
            bar.close()


if __name__ == "__main__":
    main()
