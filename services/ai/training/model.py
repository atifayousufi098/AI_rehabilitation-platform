import torch
import torch.nn as nn


class RehabClassifier(nn.Module):
    """LSTM-based sequence classifier for rehab correctness."""

    def __init__(
        self,
        input_size: int = 99,
        hidden_size: int = 128,
        num_classes: int = 2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]
        output, _ = self.lstm(x)
        # Use last timestep output
        last = output[:, -1, :]  # [B, hidden]
        logits = self.classifier(last)  # [B, num_classes]
        return logits
