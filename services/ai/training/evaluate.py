"""Model evaluation — accuracy, F1, precision, recall, confusion matrix."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from services.ai.training.dataset import RehabDataset, get_default_processed_dir
from services.ai.training.model import RehabClassifier


@dataclass
class EvalConfig:
    checkpoint_path: str = ""
    processed_dir: str = field(default_factory=get_default_processed_dir)
    batch_size: int = 32
    seq_len: int = 30
    feature_dim: int = 99
    device: str = "cpu"
    class_names: List[str] = field(default_factory=lambda: ["incorrect", "correct"])


@dataclass
class EvalResult:
    accuracy: float
    precision: Dict[str, float]
    recall: Dict[str, float]
    f1: Dict[str, float]
    macro_f1: float
    confusion_matrix: List[List[int]]
    class_names: List[str]
    num_samples: int
    per_sample: List[Dict]

    def summary(self) -> str:
        lines = [
            f"Samples : {self.num_samples}",
            f"Accuracy: {self.accuracy:.4f}  ({self.accuracy*100:.2f}%)",
            f"Macro F1: {self.macro_f1:.4f}",
            "",
            f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}",
            "-" * 46,
        ]
        for c in self.class_names:
            lines.append(
                f"{c:<12} {self.precision[c]:>10.4f} "
                f"{self.recall[c]:>10.4f} {self.f1[c]:>10.4f}"
            )
        lines += ["", "Confusion Matrix (rows=true, cols=pred):"]
        header = "       " + "".join(f"{c[:6]:>8}" for c in self.class_names)
        lines.append(header)
        for i, row in enumerate(self.confusion_matrix):
            row_str = f"{self.class_names[i][:6]:<7}" + "".join(f"{v:>8}" for v in row)
            lines.append(row_str)
        return "\n".join(lines)


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Tuple[float, Dict, Dict, Dict, float, List[List[int]]]:
    n = len(class_names)
    cm: List[List[int]] = [[0] * n for _ in range(n)]
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[int(t)][int(p)] += 1

    precision, recall, f1 = {}, {}, {}
    for i, c in enumerate(class_names):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i][j] for j in range(n)) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1v  = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        precision[c], recall[c], f1[c] = prec, rec, f1v

    accuracy = float(np.mean(y_true == y_pred))
    macro_f1 = float(np.mean(list(f1.values())))
    return accuracy, precision, recall, f1, macro_f1, cm


def evaluate(cfg: EvalConfig) -> EvalResult:
    device = torch.device(cfg.device)

    dataset = RehabDataset(
        processed_dir=cfg.processed_dir,
        seq_len=cfg.seq_len,
        feature_dim=cfg.feature_dim,
    )
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    if cfg.checkpoint_path and os.path.exists(cfg.checkpoint_path):
        ckpt = torch.load(cfg.checkpoint_path, map_location=device, weights_only=False)
        mc = ckpt.get("config", {})
        model = RehabClassifier(
            input_size=int(mc.get("input_size", cfg.feature_dim)),
            hidden_size=int(mc.get("hidden_size", 128)),
            num_classes=int(mc.get("num_classes", 2)),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = RehabClassifier(input_size=cfg.feature_dim).to(device)

    model.eval()
    all_true, all_pred, all_conf = [], [], []

    with torch.inference_mode():
        for x_batch, y_batch in loader:
            logits = model(x_batch.to(device))
            probs  = torch.softmax(logits, dim=1)
            conf, pred = torch.max(probs, dim=1)
            all_true.extend(y_batch.tolist())
            all_pred.extend(pred.cpu().tolist())
            all_conf.extend(conf.cpu().tolist())

    y_true = np.array(all_true)
    y_pred = np.array(all_pred)

    accuracy, precision, recall, f1, macro_f1, cm = _compute_metrics(
        y_true, y_pred, cfg.class_names
    )

    per_sample = [
        {"true": int(t), "pred": int(p), "confidence": round(float(c), 4)}
        for t, p, c in zip(y_true, y_pred, all_conf)
    ]

    return EvalResult(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        macro_f1=macro_f1,
        confusion_matrix=cm,
        class_names=cfg.class_names,
        num_samples=len(y_true),
        per_sample=per_sample,
    )


# Keep legacy entry point intact
def evaluate_model(checkpoint_path: str) -> None:
    cfg = EvalConfig(checkpoint_path=checkpoint_path)
    try:
        result = evaluate(cfg)
        print(result.summary())
    except FileNotFoundError as e:
        print(f"Dataset not found: {e}")
        print(f"Accuracy: N/A (no dataset)")


def main() -> None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(current_dir, "checkpoints", "rehab_model.pth")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Run train.py first.")
    evaluate_model(checkpoint_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--data-dir",   default=get_default_processed_dir())
    parser.add_argument("--device",     default="cpu")
    args = parser.parse_args()
    cfg = EvalConfig(checkpoint_path=args.checkpoint, processed_dir=args.data_dir, device=args.device)
    try:
        print(evaluate(cfg).summary())
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
