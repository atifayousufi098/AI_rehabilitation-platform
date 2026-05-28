from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F


# ---------------------------
# Helpers
# ---------------------------

def _project_root() -> Path:
    # services/ai/inference/predict.py -> services/ai/inference -> services/ai -> services -> <root>
    return Path(__file__).resolve().parents[3]


def _default_checkpoint_path() -> Path:
    return _project_root() / "services" / "ai" / "training" / "checkpoints" / "rehab_model.pth"


def _ensure_batch(x: torch.Tensor) -> torch.Tensor:
    """Ensure input has batch dimension.

    Expected tensor shape for RehabClassifier checkpoint used in this repo:
      [B, T, F]

    Accepts:
      [T, F] -> adds batch dim
      [B, T, F] -> passthrough
    """
    if x.dim() == 2:
        return x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError(f"Expected input tensor rank 2 or 3 ([T,F] or [B,T,F]), got rank {x.dim()} shape={tuple(x.shape)}")
    return x


# ---------------------------
# Output structure
# ---------------------------


@dataclass
class PredictionResult:
    movement: str
    correctness: str
    score: float
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "movement": self.movement,
            "correctness": self.correctness,
            "score": self.score,
            "confidence": self.confidence,
        }


# ---------------------------
# Predictor
# ---------------------------


class RehabTransformerPredictor:
    """Production-ready inference wrapper.

    This repo's current training model is RehabClassifier (LSTM-based) saved in rehab_model.pth.
    For compatibility, we load the checkpoint and run inference using the correct model architecture.

    If you later train a Transformer model, extend this wrapper by switching architecture
    based on checkpoint contents.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        from services.ai.training.model import RehabClassifier  # local import to avoid import-time issues

        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else _default_checkpoint_path()

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)
        self.device = device

        ckpt = torch.load(str(self.checkpoint_path), map_location=self.device)
        cfg = ckpt.get("config", {})

        # RehabClassifier checkpoint config keys used by services/ai/training/train.py
        input_size = int(cfg.get("input_size", 99))
        hidden_size = int(cfg.get("hidden_size", 128))
        num_classes = int(cfg.get("num_classes", 2))

        self.model = RehabClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
        ).to(self.device)

        # load weights
        state = ckpt.get("model_state_dict", None)
        if state is None:
            raise KeyError("Checkpoint missing 'model_state_dict'.")
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

        # Determine class mapping
        # Repo trains binary with CrossEntropyLoss(num_classes=2), labels generated as 0/1 in preprocess mock.
        self.class_names = {0: "incorrect", 1: "correct"}

    @torch.inference_mode()
    def predict(
        self,
        input_data: Union[torch.Tensor, Any],
    ) -> PredictionResult:
        """Run inference.

        Args:
            input_data: Tensor in shape [T,F] or [B,T,F].

        Returns:
            PredictionResult
        """
        try:
            if not isinstance(input_data, torch.Tensor):
                input_data = torch.as_tensor(input_data, dtype=torch.float32)

            x = input_data.to(dtype=torch.float32, device=self.device)
            x = _ensure_batch(x)  # [B,T,F]

            # Forward pass (RehabClassifier outputs logits [B,2])
            logits = self.model(x)
            if logits.dim() != 2:
                raise ValueError(f"Model output must be rank-2 logits [B,C], got shape={tuple(logits.shape)}")

            probs = F.softmax(logits, dim=1)  # [B,C]
            pred_idx = int(torch.argmax(probs, dim=1).item())
            pred_prob = float(probs[0, pred_idx].item())  # batch==1 expected

            correctness = self.class_names.get(pred_idx, str(pred_idx))

            # Movement output: current training model does not produce movement class.
            # Provide a stable, explicit placeholder.
            movement = "unknown"

            # score: in this repo, we interpret 'correctness' probability as score.
            score = pred_prob

            return PredictionResult(
                movement=movement,
                correctness=correctness,
                score=float(score),
                confidence=float(pred_prob),
            )
        except Exception as e:
            # Exception handling requirement
            raise RuntimeError(f"Inference failed: {e}") from e


# ---------------------------
# Required helper function
# ---------------------------


def predict_movement(input_data: Union[torch.Tensor, Any], checkpoint_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Convenience helper required by the task."""
    predictor = RehabTransformerPredictor(checkpoint_path=checkpoint_path)
    result = predictor.predict(input_data)
    return result.to_dict()


# ---------------------------
# Optional CLI (safe)
# ---------------------------


def _demo() -> None:
    # Demo input: [T,F]
    T, Fdim = 30, 99
    x = torch.randn(T, Fdim)
    out = predict_movement(x)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    _demo()

