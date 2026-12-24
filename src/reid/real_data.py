"""Loader for the public jaguar re-identification dataset (Phase 3 deliverable).

The Hugging Face dataset `jaguaridentification/jaguars` stores photographs as
Parquet shards with three columns: `filename`, `label` (the jaguar's name),
and `image` (a struct containing JPEG `bytes`). The rest of this repository
works with ordinary image paths, so this module decodes the embedded bytes
into a local cache directory once and returns file paths.

Only `pyarrow` is needed for reading Parquet; the pure helpers here
(`identity_counts`, `decode_image_bytes`, `safe_label`) are testable without
it. Downloaded data is never committed (see .gitignore).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class JaguarDataset:
    """Paths and identity labels for a loaded subset of the jaguar dataset."""

    image_paths: List[str]
    labels: List[str]
    filenames: List[str]

    def __len__(self) -> int:
        return len(self.image_paths)

    @property
    def identity_counts(self) -> Dict[str, int]:
        """Number of images per identity, in descending order."""
        return dict(Counter(self.labels).most_common())

    @property
    def long_tail_ratio(self) -> float:
        """Head count divided by tail count (1.0 = perfectly balanced)."""
        counts = self.identity_counts
        if not counts:
            return 0.0
        return max(counts.values()) / min(counts.values())


def identity_counts(labels: Sequence[str]) -> Dict[str, int]:
    """Count images per identity, largest identity first."""
    return dict(Counter(str(label) for label in labels).most_common())


def safe_label(label: str) -> str:
    """Turn a jaguar name into a portable directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(label)).strip("_")
    return cleaned or "unknown"


def decode_image_bytes(cell: object) -> bytes:
    """Extract JPEG bytes from a Hugging Face image struct or a raw bytes blob."""
    if isinstance(cell, dict):
        raw = cell.get("bytes")
    elif isinstance(cell, (bytes, bytearray, memoryview)):
        raw = cell
    else:
        raise ValueError(
            "Expected a Hugging Face image struct with 'bytes' or raw bytes, "
            f"got {type(cell).__name__}"
        )
    if not raw:
        raise ValueError("Image cell contains no bytes")
    return bytes(raw)


def discover_parquet_files(
    data_dir: Union[str, Path], split: str = "cropped_head"
) -> List[Path]:
    """Find parquet shards for a split inside `data_dir`, in shard order."""
    root = Path(data_dir)
    if not root.exists():
        return []
    files = sorted(root.glob(f"{split}-*.parquet"))
    return files


def load_jaguar_dataset(
    parquet_paths: Sequence[Union[str, Path]],
    image_dir: Union[str, Path],
    max_per_identity: Optional[int] = None,
) -> JaguarDataset:
    """Decode parquet shards into a path/label dataset (idempotent cache).

    Parameters
    ----------
    parquet_paths:
        One or more parquet shards from `jaguaridentification/jaguars`.
    image_dir:
        Directory where decoded JPEGs are cached, grouped by identity name.
        Already-present files are reused, so repeated calls are cheap.
    max_per_identity:
        Optional per-identity cap for quick smoke tests. Applied in shard
        order (deterministic for a fixed list of shards).
    """
    import pyarrow.parquet as pq

    if not parquet_paths:
        raise ValueError("No parquet paths given; download the dataset shards first")
    if max_per_identity is not None and max_per_identity <= 0:
        raise ValueError(f"max_per_identity must be positive, got {max_per_identity}")

    cache_root = Path(image_dir)
    image_paths: List[str] = []
    labels: List[str] = []
    filenames: List[str] = []
    seen: Counter = Counter()

    for path in parquet_paths:
        table = pq.read_table(path, columns=["filename", "label", "image"])
        names = table.column("filename").to_pylist()
        row_labels = table.column("label").to_pylist()
        cells = table.column("image").to_pylist()
        for filename, label, cell in zip(names, row_labels, cells):
            label = str(label)
            if max_per_identity is not None and seen[label] >= max_per_identity:
                continue
            dest = cache_root / safe_label(label) / str(filename)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(decode_image_bytes(cell))
            image_paths.append(str(dest))
            labels.append(label)
            filenames.append(str(filename))
            seen[label] += 1

    if not image_paths:
        raise ValueError("No images were decoded from the given parquet shards")
    return JaguarDataset(
        image_paths=image_paths, labels=labels, filenames=filenames
    )


def describe_dataset(dataset: JaguarDataset) -> Dict[str, object]:
    """Summary of the real long-tail distribution for journaling."""
    counts = dataset.identity_counts
    vals = np.array(list(counts.values()), dtype=float)
    names = list(counts.keys())
    return {
        "n_images": len(dataset),
        "n_identities": len(counts),
        "min_count": int(vals.min()),
        "max_count": int(vals.max()),
        "median_count": float(np.median(vals)),
        "long_tail_ratio": float(vals.max() / vals.min()),
        "head_identity": names[0],
        "tail_identity": names[-1],
    }
