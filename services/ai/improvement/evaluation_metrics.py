from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class TemporalStabilityConfig:
    # how to compute temporal stability: use windowed agreement
    window_size: int = 5
    stride: int = 1


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def precision_recall_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int,
) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)

    precisions = []
    recalls = []
    f1s = []

    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    precisions = np.asarray(precisions)
    recalls = np.asarray(recalls)
    f1s = np.asarray(f1s)

    # macro avg
    macro = {
        "precision": float(precisions.mean()),
        "recall": float(recalls.mean()),
        "f1": float(f1s.mean()),
    }

    # weighted avg by support
    support = cm.sum(axis=1).astype(np.float64)
    support = support / max(1.0, support.sum())
    weighted = {
        "precision": float((precisions * support).sum()),
        "recall": float((recalls * support).sum()),
        "f1": float((f1s * support).sum()),
    }

    return {"macro": macro, "weighted": weighted, "per_class": {"precision": precisions, "recall": recalls, "f1": f1s}, "cm": cm}


def temporal_stability_score(
    y_pred_seq: Sequence[int],
    cfg: TemporalStabilityConfig = TemporalStabilityConfig(),
) -> float:
    """Temporal stability score: agreement rate across sliding windows.

    Input: y_pred_seq length T (frame/window predictions).
    Output: 0..1 where 1 means highly consistent predictions.
    """
    seq = list(map(int, y_pred_seq))
    t = len(seq)
    if t == 0:
        return 0.0
    if t < cfg.window_size:
        # if very short, just use whether all equal
        return 1.0 if len(set(seq)) == 1 else 0.0

    agrees = []
    for start in range(0, t - cfg.window_size + 1, cfg.stride):
        window = seq[start : start + cfg.window_size]
        agrees.append(1.0 if len(set(window)) == 1 else 0.0)

    return float(np.mean(agrees)) if agrees else 0.0


def per_exercise_performance(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    movement_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if movement_ids is None:
        return {}

    buckets: Dict[str, List[int]] = defaultdict(list)
    for i, mid in enumerate(movement_ids):
        buckets[str(mid)].append(i)

    out: Dict[str, Any] = {}
    for mid, idxs in buckets.items():
        yt = [y_true[i] for i in idxs]
        yp = [y_pred[i] for i in idxs]
        acc = float(np.mean(np.asarray(yt) == np.asarray(yp))) if idxs else 0.0
        out[mid] = {"accuracy": acc, "n": len(idxs)}
    return out


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    num_classes: int,
    movement_ids: Optional[Sequence[str]] = None,
    y_pred_temporal: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    y_true_np = np.asarray(y_true)
    y_pred_np = np.asarray(y_pred)

    acc = float((y_true_np == y_pred_np).mean()) if len(y_true_np) else 0.0

    pr = precision_recall_f1(y_true_np, y_pred_np, num_classes=num_classes)

    per_ex = per_exercise_performance(y_true_np, y_pred_np, movement_ids=movement_ids)

    temporal_scores = []
    if y_pred_temporal is not None:
        for seq in y_pred_temporal:
            temporal_scores.append(temporal_stability_score(seq))

    temporal = float(np.mean(temporal_scores)) if temporal_scores else None

    return {
        "accuracy": acc,
        "precision_recall_f1": pr,
        "confusion_matrix": pr["cm"].tolist(),
        "per_exercise": per_ex,
        "temporal_stability_score": temporal,
    }


def print_metrics(metrics: Dict[str, Any]) -> None:
    print("=== Evaluation Metrics ===")
    print(f"Accuracy: {metrics.get('accuracy')}")

    pr = metrics.get("precision_recall_f1", {})
    macro = pr.get("macro", {})
    weighted = pr.get("weighted", {})

    if macro:
        print(f"Macro Precision/Recall/F1: {macro.get('precision'):.4f} / {macro.get('recall'):.4f} / {macro.get('f1'):.4f}")
    if weighted:
        print(
            "Weighted Precision/Recall/F1: "
            f"{weighted.get('precision'):.4f} / {weighted.get('recall'):.4f} / {weighted.get('f1'):.4f}"
        )

    cm = metrics.get("confusion_matrix")
    if cm is not None:
        print("Confusion Matrix:")
        print(np.asarray(cm))

    if metrics.get("per_exercise"):
        print("Per-Exercise Performance:")
        for mid, v in metrics["per_exercise"].items():
            print(f" - {mid}: acc={v['accuracy']:.4f}, n={v['n']}")

    if metrics.get("temporal_stability_score") is not None:
        print(f"Temporal Stability Score: {metrics['temporal_stability_score']:.4f}")

