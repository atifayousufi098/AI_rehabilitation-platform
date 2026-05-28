from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass(frozen=True)
class DecisionEngineConfig:
    movement: str = "squat"


class DecisionEngine:
    def __init__(self, cfg: DecisionEngineConfig = DecisionEngineConfig()):
        self.cfg = cfg

    @torch.no_grad()
    def decide(self, logits: torch.Tensor) -> Dict:
        """Convert logits to structured decision.

        logits: [B,2] for correctness.
        Returns dict for batch size 1 (real-time usage).
        """
        if logits.dim() != 2 or logits.size(1) != 2:
            raise ValueError(f"Expected logits [B,2], got {tuple(logits.shape)}")

        probs = torch.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)

        # movement quality score: use confidence mapped to 0-100
        score = (conf * 100.0).clamp(0.0, 100.0)

        correctness = "correct" if int(pred.item()) == 1 else "incorrect"

        return {
            "movement": self.cfg.movement,
            "correctness": correctness,
            "score": float(score.item()),
            "confidence": float(conf.item()),
        }
