#!/usr/bin/env python3
"""
Direct Downloader for TartanAir v2 using Hugging Face Hub.
Compatible with older huggingface_hub versions.
"""

import argparse
import os
import zipfile
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Set

try:
    from huggingface_hub import hf_hub_download, list_repo_files
except ImportError:
    raise SystemExit("Error: Please install huggingface_hub (pip install huggingface_hub)")

# --- V2 Repository ID ---
REPO_ID = "theairlabcmu/tartanair2" 
REPO_TYPE = "dataset"

def parse_args():
    p = argparse.ArgumentParser(description="Direct download for TartanAir from Hugging Face.")
    p.add_argument("--root", type=Path, required=True, help="Root directory to save data.")
    p.add_argument("--env", type=str, required=True, help="Comma-separated environments (e.g. Office,Downtown).")
    p.add_argument("--difficulty", type=str, default="easy", help="Comma-separated: easy, hard.")
    p.add_argument("--modalities", type=str, default="image,depth", help="Comma-separated: image, depth, flow, etc.")
    p.add_argument("--cameras", type=str, default="lcam_front", help="Comma-separated: lcam_front, lcam_right, etc.")
    p.add_argument("--num-workers", type=int, default=4, help="Number of parallel downloads.")
    p.add_argument("--keep-zips", action="store_true", help="Keep zip files after extraction.")
    # Legacy flags
    p.add_argument("--source", type=str, default="huggingface", help="Ignored.")
    p.add_argument("--config", type=str, help="Ignored.")
    return p.parse_args()

def get_target_filenames(modalities: List[str], cameras: List[str]) -> Set[str]:
    """Generates the zip filenames we are looking for (e.g., 'image_lcam_front')."""
    targets = set()
    for mod in modalities:
        for cam in cameras:
            targets.add(f"{mod}_{cam}")
    return targets

def filter_files_for_env(all_files: List[str], env: str, difficulty: str, targets: Set[str]) -> List[str]:
    """
    Filters the full file list for a specific Env and Difficulty.
    """
    found_paths = []
    diff_lower = difficulty.lower()
    
    for path in all_files:
        if not path.endswith(".zip"):
            continue
            
        parts = path.split("/")
        
        # V2 Structure often: Env/Data_difficulty/modality_camera.zip
        if len(parts) < 3:
            continue
            
        # Check Environment (Case sensitive usually)
        if parts[0] != env:
            continue
            
        folder_name = parts[1].lower() # e.g., "data_easy", "easy"
        filename = parts[-1]
        name_no_ext = filename.replace(".zip", "")

        # Check difficulty match
        if diff_lower not in folder_name:
            continue

        # Check target match (modality_camera)
        if name_no_ext in targets:
            found_paths.append(path)

    return found_paths

def download_and_extract(path_in_repo: str, local_root: Path, keep_zips: bool):
    print(f"Downloading (caching): {path_in_repo}")
    try:
        # Standard download (goes to ~/.cache/huggingface first)
        # This avoids the 'local_dir' argument that Pylance was complaining about
        cached_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=path_in_repo,
            repo_type=REPO_TYPE
        )
        
        # Construct the final destination path
        # e.g. /mnt/.../ArchVizTinyHouseDay/Data_easy/image_lcam_front.zip
        destination_zip = local_root / path_in_repo
        extract_dir = destination_zip.parent
        extract_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Extracting to: {extract_dir}")
        with zipfile.ZipFile(cached_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)
            
        # If user wants to keep the zip in the data folder, copy it from cache
        if keep_zips:
            shutil.copy2(cached_path, destination_zip)
            
        return f"Success: {path_in_repo}"
    except Exception as e:
        return f"Failed: {path_in_repo} | Error: {e}"

def main():
    args = parse_args()
    
    envs = [e.strip() for e in args.env.split(",") if e.strip()]
    diffs = [d.strip() for d in args.difficulty.split(",") if d.strip()]
    mods = [m.strip() for m in args.modalities.split(",") if m.strip()]
    cams = [c.strip() for c in args.cameras.split(",") if c.strip()]
    
    targets = get_target_filenames(mods, cams)
    download_tasks = []

    print(f"--- Fetching file list from Hugging Face ({REPO_ID}) ---")
    try:
        # Fetch ALL files once
        all_repo_files = list_repo_files(repo_id=REPO_ID, repo_type=REPO_TYPE)
        print(f"Found {len(all_repo_files)} total files in repository.")
    except Exception as e:
        try:
             all_repo_files = list_repo_files(repo_id=REPO_ID)
        except Exception as e2:
             raise SystemExit(f"Failed to list repo files: {e} | {e2}")

    print(f"--- Filtering targets ---")
    for env in envs:
        for diff in diffs:
            paths = filter_files_for_env(all_repo_files, env, diff, targets)
            if not paths:
                print(f"Warning: No matching files found for {env} (Diff: {diff})")
            download_tasks.extend(paths)

    if not download_tasks:
        print("No files found to download. Please check your environment names.")
        return

    print(f"\n--- Starting Download of {len(download_tasks)} files ---")
    
    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        future_to_file = {
            executor.submit(download_and_extract, p, args.root, args.keep_zips): p 
            for p in download_tasks
        }
        
        for future in as_completed(future_to_file):
            result = future.result()
            print(result)

    print("\nAll tasks completed.")

if __name__ == "__main__":
    main()