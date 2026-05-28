from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from services.ai.inference.predict import predict_movement

router = APIRouter()


class PredictionRequest(BaseModel):
    """Tensor-like movement data.

    Expected shape for current rehab model in this repo:
      - [T, F] where T=30 and F=99
      - OR [B, T, F]

    Accepts JSON array(s) of numbers.
    """

    # Accept either `movement_data` (legacy) or `camera_seq` (newer) to be flexible.
    movement_data: Optional[List[List[float]]] = Field(
        default=None,
        description="Movement tensor for a single sequence: shape [T, F] (e.g., 30x99).",
    )
    camera_seq: Optional[List[List[float]]] = Field(
        default=None,
        description="Camera sequence of shape [T, F] (alias for movement_data).",
    )
    target: Optional[str] = Field(
        default=None,
        description="Optional movement target for the prediction: knee, leg, full",
    )

    # Optional override for checkpoint path
    checkpoint_path: Optional[str] = Field(
        default=None,
        description="Optional path to rehab_model.pth. If omitted, module default is used.",
    )

    def get_sequence(self) -> List[List[float]]:
        seq = self.movement_data if self.movement_data is not None else self.camera_seq
        if seq is None:
            raise ValueError("Either 'movement_data' or 'camera_seq' must be provided")
        if not isinstance(seq, list) or not seq:
            raise ValueError("sequence must be a non-empty 2D array")
        if any(not isinstance(row, list) for row in seq):
            raise ValueError("sequence must be a 2D array")
        if len(seq) < 2:
            raise ValueError("sequence must have at least 2 time steps")
        return seq


class PredictionResponse(BaseModel):
    movement: str
    correctness: str
    score: float
    confidence: float


@router.post("/ai/predict", response_model=PredictionResponse)
def ai_predict(req: PredictionRequest) -> Dict[str, Any]:
    try:
        seq = req.get_sequence()
        input_tensor = torch.tensor(seq, dtype=torch.float32)

        pred: Dict[str, Any] = predict_movement(
            input_data=input_tensor,
            checkpoint_path=req.checkpoint_path,
        )

        return {
            "movement": str(pred.get("movement", "unknown")),
            "correctness": str(pred.get("correctness", "unknown")),
            "score": float(pred.get("score", 0.0)),
            "confidence": float(pred.get("confidence", 0.0)),
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}") from e
