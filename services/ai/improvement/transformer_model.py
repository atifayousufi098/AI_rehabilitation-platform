from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TransformerFusionConfig:
    seq_len: int = 30

    camera_input_dim: int = 150
    imu_input_dim: int = 30

    camera_model_dim: int = 128
    imu_model_dim: int = 64

    num_heads: int = 8
    num_encoder_layers: int = 4
    dropout: float = 0.1

    fusion_hidden_dim: int = 256

    # number of classes for movement
    num_movement_classes: int = 1  # optional: if 0/1 then movement head is bypassed
    # correctness head is binary by default (correct/incorrect)
    num_correctness_classes: int = 2


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D]
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TemporalTransformerEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        use_positional_encoding: bool = True,
    ):
        super().__init__()
        self.proj = nn.Linear(input_dim, model_dim)
        self.use_positional_encoding = use_positional_encoding
        self.pos_enc = PositionalEncoding(model_dim, dropout=dropout) if use_positional_encoding else nn.Identity()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,input_dim]
        x = self.proj(x)  # [B,T,model_dim]
        x = self.pos_enc(x)
        x = self.encoder(x)  # [B,T,model_dim]
        return x


class FusionMLP(nn.Module):
    def __init__(self, cam_dim: int, imu_dim: int, hidden_dim: int, correctness_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(cam_dim + imu_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc_correctness = nn.Linear(hidden_dim, correctness_classes)
        self.fc_confidence = nn.Linear(hidden_dim, 1)

    def forward(self, cam_last: torch.Tensor, imu_last: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # cam_last: [B,cam_dim], imu_last: [B,imu_dim]
        fused = torch.cat([cam_last, imu_last], dim=-1)
        h = self.act(self.fc1(fused))
        correctness_logits = self.fc_correctness(h)
        confidence = torch.sigmoid(self.fc_confidence(h)).squeeze(-1)  # [B]
        return correctness_logits, confidence


class TransformerRehabMultimodalModel(nn.Module):
    """Research-grade multimodal temporal transformer.

    - Camera temporal transformer encoder.
    - IMU temporal transformer encoder.
    - Late fusion via concatenation + MLP heads.

    This module is upgrade-safe and does not replace existing checkpoints by default.
    It is intended to be used by new training/inference paths.
    """

    def __init__(self, cfg: TransformerFusionConfig):
        super().__init__()
        self.cfg = cfg

        self.camera_encoder = TemporalTransformerEncoder(
            input_dim=cfg.camera_input_dim,
            model_dim=cfg.camera_model_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_encoder_layers,
            dropout=cfg.dropout,
        )
        self.imu_encoder = TemporalTransformerEncoder(
            input_dim=cfg.imu_input_dim,
            model_dim=cfg.imu_model_dim,
            num_heads=max(1, cfg.num_heads // 2),
            num_layers=max(1, cfg.num_encoder_layers // 2),
            dropout=cfg.dropout,
        )

        self.fusion = FusionMLP(
            cam_dim=cfg.camera_model_dim,
            imu_dim=cfg.imu_model_dim,
            hidden_dim=cfg.fusion_hidden_dim,
            correctness_classes=cfg.num_correctness_classes,
        )

    def forward(self, camera_seq: torch.Tensor, imu_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward.

        Args:
            camera_seq: [B,T,CamDim]
            imu_seq: [B,T,ImuDim]

        Returns:
            dict with:
              - correctness_logits: [B,2]
              - confidence: [B] in [0,1]
              (movement logits can be added if you extend cfg)
        """
        if camera_seq.dim() != 3 or imu_seq.dim() != 3:
            raise ValueError("camera_seq and imu_seq must be rank-3 tensors [B,T,F]")
        if camera_seq.size(1) != imu_seq.size(1):
            raise ValueError("camera_seq and imu_seq must have same T")

        cam_ctx = self.camera_encoder(camera_seq)  # [B,T,cam_dim]
        imu_ctx = self.imu_encoder(imu_seq)  # [B,T,imu_dim]

        cam_last = cam_ctx[:, -1, :]
        imu_last = imu_ctx[:, -1, :]

        correctness_logits, confidence = self.fusion(cam_last, imu_last)

        return {
            "correctness_logits": correctness_logits,
            "confidence": confidence,
        }

