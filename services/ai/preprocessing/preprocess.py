"""Real preprocessing pipeline: raw recordings → training-ready .npy windows.

Raw recording formats supported:
  JSON: {"label": "correct"|"incorrect", "frames": [{"landmarks": [...], ...}, ...]}
  NPY:  numpy object array of dicts with same structure, or (frames, 99) float array

Output:
  datasets/processed/<split>.npy  — object array of {"x": (seq_len,99), "y": int}
  datasets/processed/meta_<split>.json — statistics for reproducibility
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

LANDMARK_DIM = 99   # 33 MediaPipe landmarks × 3 (x, y, z)


@dataclass
class PreprocessConfig:
    raw_dir: str = "datasets/raw"
    output_dir: str = "datasets/processed"
    output_name: str = "processed_data.npy"
    seq_len: int = 30
    stride: int = 5
    feature_dim: int = LANDMARK_DIM
    normalize: bool = True          # per-sequence z-score
    augment: bool = False           # horizontal flip augmentation
    val_split: float = 0.15
    test_split: float = 0.10
    seed: int = 42
    min_frames: int = 10            # discard recordings shorter than this


@dataclass
class PreprocessMeta:
    total_recordings: int = 0
    skipped_recordings: int = 0
    total_windows: int = 0
    label_counts: Dict[str, int] = field(default_factory=dict)
    train_size: int = 0
    val_size: int = 0
    test_size: int = 0
    config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_recordings": self.total_recordings,
            "skipped_recordings": self.skipped_recordings,
            "total_windows": self.total_windows,
            "label_counts": self.label_counts,
            "train_size": self.train_size,
            "val_size": self.val_size,
            "test_size": self.test_size,
            "config": self.config,
        }


# ── Landmark extraction ───────────────────────────────────────────────────────

def _flatten_landmarks(landmarks: Any) -> Optional[np.ndarray]:
    """Convert any MediaPipe landmark representation to a flat (99,) array."""
    if landmarks is None:
        return None

    # Already a flat array of correct size
    if isinstance(landmarks, np.ndarray):
        flat = landmarks.flatten().astype(np.float32)
        if flat.size == LANDMARK_DIM:
            return flat
        # Shape (33, 3) or (33, 4) — take first 3 cols
        if landmarks.ndim == 2 and landmarks.shape[0] == 33:
            return landmarks[:, :3].flatten().astype(np.float32)
        return None

    # List of dicts: [{"x":..,"y":..,"z":..}, ...]
    if isinstance(landmarks, list) and len(landmarks) >= 33:
        try:
            coords: List[float] = []
            for lm in landmarks[:33]:
                if isinstance(lm, dict):
                    coords.extend([float(lm.get("x", 0)), float(lm.get("y", 0)), float(lm.get("z", 0))])
                elif hasattr(lm, "x"):
                    coords.extend([float(lm.x), float(lm.y), float(lm.z)])
                else:
                    coords.extend([float(lm[0]), float(lm[1]), float(lm[2])])
            if len(coords) == LANDMARK_DIM:
                return np.array(coords, dtype=np.float32)
        except Exception:
            return None

    return None


def _extract_frame_vector(frame: Any) -> Optional[np.ndarray]:
    """Extract a 99-dim feature vector from one frame dict or array."""
    if isinstance(frame, np.ndarray):
        return _flatten_landmarks(frame)

    if isinstance(frame, dict):
        # Try all common key names
        for key in ("landmarks", "pose_landmarks", "keypoints", "features"):
            if key in frame:
                result = _flatten_landmarks(frame[key])
                if result is not None:
                    return result

        # Frame is already a flat feature vector stored as values
        if "x" in frame and len(frame) == LANDMARK_DIM:
            return np.array(list(frame.values()), dtype=np.float32)

    return None


# ── Sliding windows ───────────────────────────────────────────────────────────

def _sliding_windows(
    sequence: np.ndarray,    # (T, feature_dim)
    seq_len: int,
    stride: int,
) -> np.ndarray:             # (N, seq_len, feature_dim)
    T = len(sequence)
    if T < seq_len:
        return np.empty((0, seq_len, sequence.shape[-1]), dtype=np.float32)
    indices = range(0, T - seq_len + 1, stride)
    return np.stack([sequence[i:i + seq_len] for i in indices]).astype(np.float32)


# ── Normalisation ─────────────────────────────────────────────────────────────

def _normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """Per-sequence z-score normalisation (seq_len, feature_dim)."""
    mean = seq.mean(axis=0, keepdims=True)
    std  = seq.std(axis=0, keepdims=True) + 1e-8
    return (seq - mean) / std


# ── Raw recording loaders ─────────────────────────────────────────────────────

def _label_from_path(path: Path) -> Optional[int]:
    """Infer label from directory or filename. Returns 1=correct, 0=incorrect, None=unknown."""
    parts = path.parts
    for part in reversed(parts):
        part_lower = part.lower()
        if "correct" in part_lower and "incorrect" not in part_lower:
            return 1
        if "incorrect" in part_lower or "wrong" in part_lower or "bad" in part_lower:
            return 0
    return None


def load_raw_recording(path: Path) -> Tuple[Optional[np.ndarray], Optional[int]]:
    """Load a raw recording file. Returns (frames_array, label) or (None, None)."""
    suffix = path.suffix.lower()

    if suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Failed to parse JSON %s: %s", path, e)
            return None, None

        # Infer label
        raw_label = data.get("label", data.get("class", data.get("category", "")))
        if isinstance(raw_label, str):
            raw_label = raw_label.lower().strip()
            if raw_label in ("correct", "1", "true", "good"):
                label = 1
            elif raw_label in ("incorrect", "0", "false", "bad", "wrong"):
                label = 0
            else:
                label = _label_from_path(path)
        elif isinstance(raw_label, int):
            label = int(bool(raw_label))
        else:
            label = _label_from_path(path)

        if label is None:
            logger.debug("Cannot determine label for %s", path)
            return None, None

        frames_raw = data.get("frames", data.get("data", data.get("sequence", [])))
        if not isinstance(frames_raw, list) or len(frames_raw) == 0:
            return None, None

        vectors = []
        for fr in frames_raw:
            vec = _extract_frame_vector(fr)
            if vec is not None:
                vectors.append(vec)

        if not vectors:
            return None, None
        return np.stack(vectors, axis=0), label

    elif suffix == ".npy":
        try:
            data = np.load(str(path), allow_pickle=True)
        except Exception as e:
            logger.warning("Failed to load NPY %s: %s", path, e)
            return None, None

        label = _label_from_path(path)

        # Object array of dicts
        if data.dtype == object:
            if data.ndim == 0:
                data = data.item()
            if isinstance(data, dict):
                raw_label = data.get("label")
                if isinstance(raw_label, str):
                    label = 1 if "correct" in raw_label.lower() and "incorrect" not in raw_label.lower() else 0
                frames_raw = data.get("frames", data.get("data", []))
                vectors = [v for fr in frames_raw if (v := _extract_frame_vector(fr)) is not None]
                if not vectors:
                    return None, None
                return np.stack(vectors).astype(np.float32), label
            # Array of frame dicts
            if data.ndim == 1:
                vectors = []
                for item in data:
                    if isinstance(item, dict):
                        vec = _extract_frame_vector(item)
                        if vec is not None:
                            vectors.append(vec)
                    elif isinstance(item, np.ndarray):
                        vec = _flatten_landmarks(item)
                        if vec is not None:
                            vectors.append(vec)
                if vectors:
                    return np.stack(vectors).astype(np.float32), label
            return None, None

        # Plain float array (T, feature_dim) or (T, 33, 3)
        if data.ndim == 2 and data.shape[-1] == LANDMARK_DIM:
            return data.astype(np.float32), label
        if data.ndim == 3 and data.shape[1] == 33 and data.shape[2] >= 3:
            return data[:, :, :3].reshape(len(data), -1).astype(np.float32), label

        return None, None

    return None, None


# ── Augmentation ──────────────────────────────────────────────────────────────

def _flip_horizontal(seq: np.ndarray) -> np.ndarray:
    """Mirror x coordinates of all 33 landmarks. seq shape: (T, 99)."""
    flipped = seq.copy()
    for i in range(33):
        flipped[:, i * 3] = 1.0 - seq[:, i * 3]   # flip x (MediaPipe x ∈ [0,1])
    return flipped


# ── Main pipeline ─────────────────────────────────────────────────────────────

def preprocess(cfg: PreprocessConfig) -> PreprocessMeta:
    """Full preprocessing pipeline. Returns metadata summary."""
    from services.ai.preprocessing.label_encoder import LABEL_NAMES

    rng = np.random.default_rng(cfg.seed)
    meta = PreprocessMeta(config=cfg.__dict__.copy())

    raw_dir    = Path(cfg.raw_dir)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover raw files
    raw_files: List[Path] = []
    for ext in ("*.json", "*.npy"):
        raw_files.extend(sorted(raw_dir.rglob(ext)))

    if not raw_files:
        logger.warning("No raw files found in %s — generating synthetic fallback dataset.", raw_dir)
        records = _synthetic_fallback(cfg, rng)
        _save_split(records, output_dir, cfg.output_name, rng, cfg, meta)
        return meta

    all_records: List[Dict[str, Any]] = []
    label_counts: Dict[int, int] = {0: 0, 1: 0}

    for path in raw_files:
        meta.total_recordings += 1
        frames, label = load_raw_recording(path)

        if frames is None or label is None or len(frames) < cfg.min_frames:
            meta.skipped_recordings += 1
            logger.debug("Skipped %s (frames=%s, label=%s)", path.name, len(frames) if frames is not None else None, label)
            continue

        windows = _sliding_windows(frames, cfg.seq_len, cfg.stride)
        if len(windows) == 0:
            meta.skipped_recordings += 1
            continue

        for win in windows:
            if cfg.normalize:
                win = _normalize_sequence(win)
            all_records.append({"x": win, "y": label})
            label_counts[label] = label_counts.get(label, 0) + 1

            if cfg.augment and label == 1:
                flipped = _flip_horizontal(win)
                all_records.append({"x": flipped, "y": label})
                label_counts[label] += 1

    meta.total_windows = len(all_records)
    meta.label_counts  = {LABEL_NAMES.get(k, str(k)): v for k, v in label_counts.items()}

    if not all_records:
        logger.warning("No valid windows extracted — generating synthetic fallback.")
        all_records = _synthetic_fallback(cfg, rng)

    _save_split(all_records, output_dir, cfg.output_name, rng, cfg, meta)

    meta_path = output_dir / f"meta_{Path(cfg.output_name).stem}.json"
    meta_path.write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
    logger.info("Preprocessing complete: %d windows from %d recordings.", meta.total_windows, meta.total_recordings - meta.skipped_recordings)
    return meta


def _synthetic_fallback(cfg: PreprocessConfig, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """Generate synthetic training data when no real recordings are available."""
    n = 200
    records = []
    for _ in range(n):
        label = int(rng.integers(0, 2))
        x = rng.normal(size=(cfg.seq_len, cfg.feature_dim)).astype(np.float32)
        records.append({"x": x, "y": label})
    return records


def _save_split(
    records: List[Dict[str, Any]],
    output_dir: Path,
    output_name: str,
    rng: np.random.Generator,
    cfg: PreprocessConfig,
    meta: PreprocessMeta,
) -> None:
    indices = np.arange(len(records))
    rng.shuffle(indices)

    n        = len(indices)
    n_test   = max(1, int(n * cfg.test_split))
    n_val    = max(1, int(n * cfg.val_split))
    n_train  = n - n_val - n_test

    train_idx = indices[:n_train]
    val_idx   = indices[n_train:n_train + n_val]
    test_idx  = indices[n_train + n_val:]

    def _save(idx: np.ndarray, name: str) -> None:
        subset = np.array([records[i] for i in idx], dtype=object)
        np.save(str(output_dir / name), subset, allow_pickle=True)

    stem = Path(output_name).stem
    _save(train_idx, f"{stem}_train.npy")
    _save(val_idx,   f"{stem}_val.npy")
    _save(test_idx,  f"{stem}_test.npy")

    # Also save combined for backward compat
    all_arr = np.array(records, dtype=object)
    np.save(str(output_dir / output_name), all_arr, allow_pickle=True)

    meta.train_size = int(len(train_idx))
    meta.val_size   = int(len(val_idx))
    meta.test_size  = int(len(test_idx))

    print(f"[Preprocess] Saved {len(records)} windows → {output_dir}")
    print(f"  train={meta.train_size}  val={meta.val_size}  test={meta.test_size}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess raw rehab recordings → training .npy")
    parser.add_argument("--raw-dir",      default="datasets/raw")
    parser.add_argument("--output-dir",   default="datasets/processed")
    parser.add_argument("--output",       default="processed_data.npy")
    parser.add_argument("--seq-len",      type=int,   default=30)
    parser.add_argument("--stride",       type=int,   default=5)
    parser.add_argument("--feature-dim",  type=int,   default=99)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--augment",      action="store_true")
    parser.add_argument("--seed",         type=int,   default=42)
    args = parser.parse_args()

    cfg = PreprocessConfig(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        output_name=args.output,
        seq_len=args.seq_len,
        stride=args.stride,
        feature_dim=args.feature_dim,
        normalize=not args.no_normalize,
        augment=args.augment,
        seed=args.seed,
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    meta = preprocess(cfg)
    print("Metadata:", json.dumps(meta.to_dict(), indent=2))


if __name__ == "__main__":
    main()
