"""Dataset loader for preprocessed rehab .npy files.

Supports:
  - Object-array .npy files: each element is {"x": (seq_len, feat), "y": int}
  - Plain float .npy: shape (N, seq_len, feat) paired with a labels file
  - Split-aware loading: auto-detects _train / _val / _test suffixed files
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ── File discovery ────────────────────────────────────────────────────────────

def list_dataset_files(dataset_path: str, extensions: Tuple[str, ...] = (".npy", ".json")) -> List[str]:
    """Walk dataset_path and return all files matching extensions."""
    files: List[str] = []
    for root, _dirs, filenames in os.walk(dataset_path):
        for fname in filenames:
            if any(fname.endswith(ext) for ext in extensions):
                files.append(os.path.join(root, fname))
    return sorted(files)


def find_split_files(processed_dir: str, stem: str = "processed_data") -> Dict[str, Optional[str]]:
    """Return paths to train/val/test splits if they exist, else None."""
    base = Path(processed_dir)
    splits = {}
    for split in ("train", "val", "test"):
        p = base / f"{stem}_{split}.npy"
        splits[split] = str(p) if p.exists() else None
    # Fallback: combined file
    combined = base / f"{stem}.npy"
    splits["all"] = str(combined) if combined.exists() else None
    return splits


# ── Record loading ────────────────────────────────────────────────────────────

def load_records(npy_path: str) -> List[Dict[str, Any]]:
    """Load a .npy file into a list of {"x": np.ndarray, "y": int} dicts."""
    data = np.load(npy_path, allow_pickle=True)

    # Object array of dicts
    if data.dtype == object:
        records = []
        for item in data.flat:
            if isinstance(item, dict) and "x" in item and "y" in item:
                records.append({"x": np.asarray(item["x"], dtype=np.float32), "y": int(item["y"])})
        return records

    # Float array (N, seq_len, feat) — needs paired labels file
    if data.ndim == 3:
        labels_path = npy_path.replace(".npy", "_labels.npy")
        if os.path.exists(labels_path):
            labels = np.load(labels_path, allow_pickle=False).astype(int)
        else:
            labels = np.zeros(len(data), dtype=int)
        return [{"x": data[i].astype(np.float32), "y": int(labels[i])} for i in range(len(data))]

    return []


# ── Dataset statistics ────────────────────────────────────────────────────────

def dataset_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return basic statistics for a loaded record list."""
    if not records:
        return {"count": 0}

    labels = [r["y"] for r in records]
    shapes = [r["x"].shape for r in records]
    unique, counts = np.unique(labels, return_counts=True)

    return {
        "count":        len(records),
        "label_dist":   {int(k): int(v) for k, v in zip(unique, counts)},
        "seq_len":      shapes[0][0] if shapes else None,
        "feature_dim":  shapes[0][1] if shapes else None,
        "class_balance": round(min(counts) / max(counts), 4) if len(counts) > 1 else 1.0,
    }


# ── Torch Dataset wrapper ─────────────────────────────────────────────────────

def make_torch_dataset(records: List[Dict[str, Any]]):
    """Wrap records in a torch Dataset. Returns None if torch is not installed."""
    try:
        import torch
        from torch.utils.data import Dataset

        class RehabWindowDataset(Dataset):
            def __init__(self, recs: List[Dict[str, Any]]) -> None:
                self.recs = recs

            def __len__(self) -> int:
                return len(self.recs)

            def __getitem__(self, idx: int):
                r = self.recs[idx]
                return torch.tensor(r["x"], dtype=torch.float32), torch.tensor(r["y"], dtype=torch.long)

        return RehabWindowDataset(records)
    except ImportError:
        return None
