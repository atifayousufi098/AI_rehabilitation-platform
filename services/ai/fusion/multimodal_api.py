from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from services.ai.fusion.decision_engine import DecisionEngine
from services.ai.fusion.feature_aligner import FeatureAlignConfig, FeatureAligner
from services.ai.fusion.fusion_model import MultiModalFusionModel
from services.ai.fusion.temporal_sync import TemporalSyncConfig, temporal_sync


@dataclass(frozen=True)
class FusionAPICfg:
    checkpoint_path: str
    seq_len: int = 30
    camera_feature_dim: int = 99
    imu_feature_dim: int = 10
    movement: str = "squat"


class MultimodalFusionAPI:
    def __init__(self, cfg: FusionAPICfg):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not os.path.exists(self.cfg.checkpoint_path):
            raise FileNotFoundError(
                f"Fusion model checkpoint not found: {self.cfg.checkpoint_path}"
            )

        ckpt = torch.load(self.cfg.checkpoint_path, map_location=self.device)
        model_cfg = ckpt.get("config", {})

        self.model = MultiModalFusionModel(
            camera_input_size=int(
                model_cfg.get("camera_input_size", self.cfg.camera_feature_dim)
            ),
            imu_input_size=int(
                model_cfg.get("imu_input_size", self.cfg.imu_feature_dim)
            ),
            camera_hidden_size=int(model_cfg.get("camera_hidden_size", 128)),
            imu_hidden_size=int(model_cfg.get("imu_hidden_size", 64)),
            num_classes=int(model_cfg.get("num_classes", 2)),
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self.model.eval()

        self.aligner = FeatureAligner(
            FeatureAlignConfig(
                seq_len=self.cfg.seq_len,
                camera_feature_dim=self.cfg.camera_feature_dim,
                imu_feature_dim=self.cfg.imu_feature_dim,
            )
        )
        self.decision_engine = DecisionEngine()
        self.decision_engine.cfg = type(self.decision_engine.cfg)(
            movement=self.cfg.movement
        )

    @torch.inference_mode()
    def predict(
        self,
        camera_stream: Sequence[Dict[str, Any]],
        imu_stream: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        cam_seq, imu_seq = temporal_sync(
            camera_stream,
            imu_stream,
            TemporalSyncConfig(seq_len=self.cfg.seq_len),
        )

        cam_aligned, imu_aligned = self.aligner.align(cam_seq, imu_seq)

        camera_tensor = (
            torch.from_numpy(cam_aligned)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32)
        )
        imu_tensor = (
            torch.from_numpy(imu_aligned)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32)
        )

        logits = self.model(camera_tensor, imu_tensor)
        decision = self.decision_engine.decide(logits)
        return decision
