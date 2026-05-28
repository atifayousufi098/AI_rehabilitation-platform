from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DatasetEnhancerConfig:
    seq_len: int = 30
    camera_base_dim: int = 99
    imu_base_dim: int = 10

    # Feature engineering can already expand dims; dataset enhancer stays agnostic.
    # It only assumes tensors are shape [T, Dc] and [T, Di].

    noise_std_camera: float = 0.01
    noise_std_imu: float = 0.02

    temporal_jitter_prob: float = 0.25
    temporal_jitter_max_shift: int = 3  # frames

    # For balancing correct/incorrect samples
    pos_neg_balance: bool = True


def _ensure_seq_len(x: np.ndarray, seq_len: int) -> np.ndarray:
    if x.shape[0] == seq_len:
        return x
    if x.shape[0] < seq_len:
        pad = np.repeat(x[-1:, :], repeats=seq_len - x.shape[0], axis=0)
        return np.concatenate([x, pad], axis=0)
    return x[:seq_len]


def add_noise(x: np.ndarray, std: float) -> np.ndarray:
    if std <= 0:
        return x
    noise = np.random.normal(loc=0.0, scale=std, size=x.shape).astype(np.float32)
    return (x + noise).astype(np.float32)


def temporal_jitter(seq: np.ndarray, max_shift: int) -> np.ndarray:
    """Simple temporal jitter via frame shift and edge padding."""
    if max_shift <= 0 or seq.shape[0] <= 1:
        return seq
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift == 0:
        return seq

    t, d = seq.shape
    out = np.empty_like(seq)
    if shift > 0:
        out[:shift] = seq[0:1]
        out[shift:] = seq[:-shift]
    else:
        out[shift:] = seq[-1:]
        out[:shift] = seq[-shift:]
    return out


class SequenceAugmenter:
    def __init__(self, cfg: DatasetEnhancerConfig):
        self.cfg = cfg

    def __call__(
        self,
        camera_seq: np.ndarray,
        imu_seq: np.ndarray,
        y: Optional[int] = None,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Ensure correct lengths
        camera_seq = _ensure_seq_len(np.asarray(camera_seq, dtype=np.float32), self.cfg.seq_len)
        imu_seq = _ensure_seq_len(np.asarray(imu_seq, dtype=np.float32), self.cfg.seq_len)

        if np.random.rand() < self.cfg.temporal_jitter_prob:
            camera_seq = temporal_jitter(camera_seq, self.cfg.temporal_jitter_max_shift)
            imu_seq = temporal_jitter(imu_seq, self.cfg.temporal_jitter_max_shift)

        camera_seq = add_noise(camera_seq, self.cfg.noise_std_camera)
        imu_seq = add_noise(imu_seq, self.cfg.noise_std_imu)

        return camera_seq.astype(np.float32), imu_seq.astype(np.float32)


class BalancedSequenceDataset(Dataset):
    """Wrap an existing dataset of dicts and returns balanced samples if desired.

    Expected underlying samples:
      {
        "camera": np.ndarray [T, Dc],
        "imu": np.ndarray [T, Di],
        "y": int (e.g., correctness class 0/1)
        ...
      }
    """

    def __init__(self, base_dataset: Dataset, cfg: DatasetEnhancerConfig):
        self.base = base_dataset
        self.cfg = cfg
        self.augmenter = SequenceAugmenter(cfg)

        self.indices_by_class: Dict[int, List[int]] = {}
        labels: List[int] = []
        for i in range(len(base_dataset)):
            sample = base_dataset[i]
            y = int(sample["y"])
            labels.append(y)
            self.indices_by_class.setdefault(y, []).append(i)

        self._all_indices = list(range(len(base_dataset)))

        if self.cfg.pos_neg_balance and len(self.indices_by_class) >= 2:
            # Make epoch length equal to original size; sampler draws uniformly between classes.
            self._epoch_len = len(base_dataset)
        else:
            self._epoch_len = len(base_dataset)

    def __len__(self) -> int:
        return self._epoch_len

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.cfg.pos_neg_balance and len(self.indices_by_class) >= 2:
            # Alternate sampling between majority/minority classes for balance.
            classes = sorted(self.indices_by_class.keys())
            target_class = classes[idx % len(classes)]
            pool = self.indices_by_class[target_class]
            base_idx = pool[np.random.randint(0, len(pool))]
        else:
            base_idx = idx

        sample = self.base[base_idx]
        camera = sample["camera"]
        imu = sample["imu"]
        y = int(sample["y"])

        camera_aug, imu_aug = self.augmenter(camera, imu, y)

        return {
            "camera": torch.from_numpy(camera_aug),
            "imu": torch.from_numpy(imu_aug),
            "y": torch.tensor(y, dtype=torch.long),
            **{k: v for k, v in sample.items() if k not in {"camera", "imu", "y"}},
        }

