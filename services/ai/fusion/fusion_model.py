import torch
import torch.nn as nn


class MultiModalFusionModel(nn.Module):
    """Two-branch temporal model with LSTM encoders + fusion head."""

    def __init__(
        self,
        camera_input_size: int = 99,
        imu_input_size: int = 10,
        camera_hidden_size: int = 128,
        imu_hidden_size: int = 64,
        num_classes: int = 2,
    ):
        super().__init__()

        self.camera_lstm = nn.LSTM(
            input_size=camera_input_size,
            hidden_size=camera_hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.imu_lstm = nn.LSTM(
            input_size=imu_input_size,
            hidden_size=imu_hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        fused_size = camera_hidden_size + imu_hidden_size  # 192
        self.fc1 = nn.Linear(fused_size, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, camera_seq: torch.Tensor, imu_seq: torch.Tensor) -> torch.Tensor:
        # camera_seq: [B,T,99]
        # imu_seq: [B,T,10]
        cam_out, _ = self.camera_lstm(camera_seq)
        imu_out, _ = self.imu_lstm(imu_seq)

        cam_last = cam_out[:, -1, :]  # [B,128]
        imu_last = imu_out[:, -1, :]  # [B,64]

        fused = torch.cat([cam_last, imu_last], dim=1)  # [B,192]
        x = self.relu(self.fc1(fused))
        logits = self.fc2(x)
        return logits
