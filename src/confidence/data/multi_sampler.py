"""Multi-sequence / multi-dataset dataset wrapper + sampler utilities.

Goal: avoid overfitting a single large scene by sampling uniformly over sequences
(environments), and optionally balance datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, cast

import torch
from torch.utils.data import Dataset, Sampler


@dataclass(frozen=True)
class SequenceMeta:
    """Metadata for a single temporal sequence/environment."""

    dataset_key: str  # e.g., "hypersim"
    sequence_key: str  # e.g., "Office", "ai_001_001"


class MultiSequenceConfidenceDataset(Dataset):
    """Concatenates multiple datasets and annotates each sample with ids.

    Adds:
      - dataset_id: int32 scalar (mapped via dataset_keys)
      - sequence_id: int32 scalar (0..num_sequences-1)
    """

    def __init__(self, sequences: Sequence[Tuple[Dataset, SequenceMeta]]):
        if not sequences:
            raise ValueError("Must provide at least one sequence dataset.")

        self._datasets: List[Dataset] = []
        self._meta: List[SequenceMeta] = []
        self._lengths: List[int] = []
        self._offsets: List[int] = []

        offset = 0
        for ds, meta in sequences:
            n = int(cast(Any, ds).__len__())
            if n <= 0:
                raise ValueError(f"Sequence {meta.sequence_key} is empty.")
            self._datasets.append(ds)
            self._meta.append(meta)
            self._lengths.append(int(n))
            self._offsets.append(offset)
            offset += int(n)

        dataset_keys: List[str] = []
        for m in self._meta:
            if m.dataset_key not in dataset_keys:
                dataset_keys.append(m.dataset_key)
        self.dataset_keys = dataset_keys
        self._dataset_id_by_sequence = [self.dataset_keys.index(m.dataset_key) for m in self._meta]

    @property
    def num_sequences(self) -> int:
        return len(self._datasets)

    @property
    def sequence_lengths(self) -> List[int]:
        return list(self._lengths)

    @property
    def sequence_offsets(self) -> List[int]:
        return list(self._offsets)

    @property
    def sequence_dataset_ids(self) -> List[int]:
        return list(self._dataset_id_by_sequence)

    def __len__(self) -> int:
        return sum(self._lengths)

    def _locate(self, global_index: int) -> Tuple[int, int]:
        if global_index < 0 or global_index >= len(self):
            raise IndexError(global_index)
        # Linear scan is fine for small #sequences; keep simple.
        for seq_id, (off, n) in enumerate(zip(self._offsets, self._lengths)):
            if off <= global_index < off + n:
                return seq_id, global_index - off
        raise RuntimeError("Failed to locate global index.")

    def __getitem__(self, index: int):
        seq_id, local_index = self._locate(int(index))
        sample = self._datasets[seq_id][local_index]
        if isinstance(sample, dict):
            sample = dict(sample)
            sample["dataset_id"] = torch.tensor(
                self._dataset_id_by_sequence[seq_id], dtype=torch.int32
            )
            sample["sequence_id"] = torch.tensor(seq_id, dtype=torch.int32)
        return sample


def _parse_weights(spec: Optional[str]) -> Dict[str, float]:
    """Parse 'key=0.8,other=0.2' into dict."""
    if spec is None or not str(spec).strip():
        return {}
    out: Dict[str, float] = {}
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid weight '{part}', expected key=value.")
        k, v = part.split("=", 1)
        k = k.strip()
        v = float(v.strip())
        if v < 0:
            raise ValueError(f"Weight for {k} must be non-negative.")
        out[k] = v
    return out


class MultiDatasetSequenceBatchSampler(Sampler[List[int]]):
    """Samples batches by:
      1) choose dataset_key by dataset_weights
      2) choose sequence/environment uniformly within that dataset
      3) choose frames uniformly within that sequence

    This yields batches that come from a single dataset and a single sequence,
    which keeps batches homogeneous for any per-dataset behavior.
    """

    def __init__(
        self,
        dataset: MultiSequenceConfidenceDataset,
        batch_size: int,
        num_batches: int,
        dataset_weights: Optional[Dict[str, float]] = None,
        seed: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if num_batches <= 0:
            raise ValueError("num_batches must be > 0")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self._epoch = 0

        self._seq_lengths = dataset.sequence_lengths
        self._seq_offsets = dataset.sequence_offsets
        self._seq_dataset_ids = dataset.sequence_dataset_ids

        # sequences grouped by dataset_id
        dataset_to_sequences: Dict[int, List[int]] = {}
        for seq_id, did in enumerate(self._seq_dataset_ids):
            dataset_to_sequences.setdefault(did, []).append(seq_id)
        self._dataset_to_sequences = dataset_to_sequences

        # dataset selection probabilities (over dataset_ids)
        weights = dataset_weights or {}
        probs = []
        for did, key in enumerate(dataset.dataset_keys):
            probs.append(float(weights.get(key, 1.0)))
        probs_t = torch.tensor(probs, dtype=torch.float32)
        if torch.all(probs_t == 0):
            raise ValueError("All dataset weights are zero.")
        self._dataset_probs = probs_t / probs_t.sum()

    @staticmethod
    def parse_dataset_weights(spec: Optional[str]) -> Dict[str, float]:
        return _parse_weights(spec)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        g = torch.Generator()
        g.manual_seed(self.seed + self._epoch)

        for _ in range(self.num_batches):
            did = int(
                torch.multinomial(self._dataset_probs, 1, replacement=True, generator=g).item()
            )
            seq_ids = self._dataset_to_sequences[did]
            seq_choice = int(torch.randint(0, len(seq_ids), (1,), generator=g).item())
            seq_id = int(seq_ids[seq_choice])

            n = int(self._seq_lengths[seq_id])
            off = int(self._seq_offsets[seq_id])

            if n >= self.batch_size:
                local = torch.randperm(n, generator=g)[: self.batch_size]
            else:
                local = torch.randint(0, n, (self.batch_size,), generator=g)

            yield (off + local).tolist()


__all__ = [
    "SequenceMeta",
    "MultiSequenceConfidenceDataset",
    "MultiDatasetSequenceBatchSampler",
]
