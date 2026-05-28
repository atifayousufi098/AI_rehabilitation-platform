from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from services.ai.inference.predictor import Predictor

router = APIRouter()


class AISystemPredictRequest(BaseModel):
    # Hybrid input: camera and/or imu sequences. For now we support camera-only
    # inference using the existing single-stream LSTM rehab model.
    # Expected camera_seq shape: [30, 99]
    camera_seq: Optional[list[list[float]]] = Field(
        default=None, description="Camera sequence of shape [30,99] (alias for movement_data)"
    )
    movement_data: Optional[list[list[float]]] = Field(
        default=None, description="Movement tensor shape [T,F] (alias for camera_seq)"
    )

    def get_sequence(self) -> list[list[float]]:
        seq = self.camera_seq if self.camera_seq is not None else self.movement_data
        if seq is None:
            raise ValueError("Either 'camera_seq' or 'movement_data' must be provided")
        if not isinstance(seq, list) or not seq:
            raise ValueError("sequence must be a non-empty 2D array")
        if any(not isinstance(row, list) for row in seq):
            raise ValueError("sequence must be a 2D array")
        if len(seq) < 2:
            raise ValueError("sequence must have at least 2 time steps")
        return seq


class AISystemPredictResponse(BaseModel):
    correctness: str
    score: float
    confidence: float
    movement: str = "squat"


def get_default_predictor() -> Predictor:
    current_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    checkpoint_path = os.path.join(
        current_dir, "ai", "training", "checkpoints", "rehab_model.pth"
    )
    # Current repo uses services/ai/training checkpoints. Normalize path.
    checkpoint_path = os.path.join(
        current_dir, "ai", "training", "checkpoints", "rehab_model.pth"
    )
    if not os.path.exists(checkpoint_path):
        # Try relative fallback
        checkpoint_path = os.path.join(
            current_dir, "training", "checkpoints", "rehab_model.pth"
        )

    return Predictor(checkpoint_path=checkpoint_path)


@router.post("/system/predict", response_model=AISystemPredictResponse)
def predict(req: AISystemPredictRequest) -> Dict[str, Any]:
    # Lazy load predictor per request to avoid module import timing issues.
    predictor = get_default_predictor()

    seq = req.get_sequence()
    pred = predictor.predict(seq)

    correctness = "correct" if int(pred) == 1 else "incorrect"

    # Existing single-stream Predictor does not expose probability.
    # Keep score/confidence as best-effort without altering predictor internals.
    # We compute soft confidence using model logits by re-running forward with gradients off.
    # To keep implementation production-ready, we load model and compute softmax.
    device = predictor.device
    model = predictor.model
    model.eval()
    with torch.inference_mode():
        import numpy as np

        x = (
            torch.tensor(np.asarray(seq, dtype=np.float32), dtype=torch.float32).unsqueeze(0).to(device)
        )
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        conf = float(torch.max(probs, dim=1).values.item())

    score = conf * 100.0

    return {
        "correctness": correctness,
        "score": score,
        "confidence": conf,
        "movement": "squat",
    }
