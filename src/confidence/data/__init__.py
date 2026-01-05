"""Dataset utilities for confidence training."""

from .collate import safe_collate
from .multi_sampler import MultiDatasetSequenceBatchSampler, MultiSequenceConfidenceDataset, SequenceMeta
from .hypersim import HypersimSequence, HypersimFrameDataset, build_splits as hypersim_splits
from .tartanairv2 import TartanAirSequence, TartanAirFrameDataset, build_splits as tartanair_splits

# Backward-compatible alias for the original Hypersim split helper.
build_splits = hypersim_splits

__all__ = [
    "build_splits",
    "hypersim_splits",
    "tartanair_splits",
    "HypersimSequence",
    "HypersimFrameDataset",
    "TartanAirSequence",
    "TartanAirFrameDataset",
    "MultiDatasetSequenceBatchSampler",
    "MultiSequenceConfidenceDataset",
    "SequenceMeta",
    "safe_collate",
]
