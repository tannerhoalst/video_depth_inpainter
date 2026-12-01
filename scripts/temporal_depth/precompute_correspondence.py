#!/usr/bin/env python3
"""Precompute resumable frozen bidirectional-flow artifacts for a training corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from temporal_depth.config import load_config
from tqdm import tqdm

from temporal_depth import (
    FrozenBidirectionalRAFT,
    FrozenRAFTConfig,
    SequenceManifestEntry,
    load_training_manifest,
    precompute_flow_sequence,
)


def _required_pair_count(entry: SequenceManifestEntry, radius: int) -> int:
    boundaries = entry.shot_boundaries
    return sum(
        min(radius, stop - low - 1)
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
        for low in range(start, stop)
    )


def _parse_args() -> argparse.Namespace:
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=Path)
    preliminary_args, _ = preliminary.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", action="append", dest="splits")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--storage-downsample", type=int, default=4)
    parser.add_argument("--weights", default="C_T_SKHT_V2")
    parser.add_argument("--resume", action="store_true")
    defaults = load_config(preliminary_args.config)
    if defaults:
        known = {action.dest for action in parser._actions}
        unknown = set(defaults) - known
        if unknown:
            raise ValueError(f"Unknown correspondence configuration keys: {sorted(unknown)}.")
        parser.set_defaults(**defaults)
    args = parser.parse_args()
    if args.manifest is None:
        parser.error("--manifest is required either directly or through --config.")
    return args


def main() -> None:
    args = _parse_args()
    manifest = load_training_manifest(args.manifest)
    splits = args.splits or ["train", "calibration", "validation", "test"]
    entries = [
        entry
        for split in splits
        for entry in manifest.entries(split)
        if entry.training_camera is None
    ]
    if not entries:
        print("Selected splits require no cached RAFT correspondence.")
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA correspondence preprocessing requested without CUDA.")
    provider = FrozenBidirectionalRAFT(FrozenRAFTConfig(weights=args.weights))
    with tqdm(
        total=2,
        desc="RAFT provider setup",
        unit="check",
        dynamic_ncols=True,
    ) as setup_progress:
        actual_checkpoint_sha256 = provider.checkpoint_sha256(device)
        if actual_checkpoint_sha256 != manifest.flow_provider.checkpoint_sha256:
            raise ValueError(
                "RAFT checkpoint identity does not match the training manifest: "
                f"expected {manifest.flow_provider.checkpoint_sha256}, "
                f"got {actual_checkpoint_sha256}."
            )
        setup_progress.update()
        actual_config_sha256 = provider.config_sha256()
        if actual_config_sha256 != manifest.flow_provider.config_sha256:
            raise ValueError(
                "RAFT configuration identity does not match the training manifest: "
                f"expected {manifest.flow_provider.config_sha256}, "
                f"got {actual_config_sha256}."
            )
        setup_progress.update()
    counts = {"computed": 0, "reused": 0}
    with tqdm(
        total=sum(_required_pair_count(entry, args.radius) for entry in entries),
        desc="Bidirectional flow corpus",
        unit="pair",
        dynamic_ncols=True,
        mininterval=0.2,
    ) as progress:
        for entry in entries:
            def update(status: str) -> None:
                counts[status] += 1
                progress.set_postfix(
                    sequence=entry.sequence_id,
                    computed=counts["computed"],
                    reused=counts["reused"],
                    storage=f"1/{args.storage_downsample}",
                    refresh=False,
                )
                progress.update()

            precompute_flow_sequence(
                entry,
                provider,
                manifest.flow_provider,
                device=device,
                radius=args.radius,
                storage_downsample=args.storage_downsample,
                resume=args.resume,
                progress=update,
            )
    print(
        "Bidirectional flow corpus complete: "
        f"{counts['computed']} computed, {counts['reused']} reused."
    )


if __name__ == "__main__":
    main()
