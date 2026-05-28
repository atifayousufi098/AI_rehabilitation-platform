import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from services.ai.training.dataset import RehabDataset, get_default_processed_dir
from services.ai.training.model import RehabClassifier


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    epochs: int = 10
    batch_size: int = 8
    lr: float = 0.001
    input_size: int = 99
    hidden_size: int = 128
    num_classes: int = 2
    seq_len: int = 30
    processed_dir: str = ""
    checkpoint_path: str = ""


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Best-effort determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).sum().item()
    return correct / max(1, labels.numel())


def train_model(cfg: TrainConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(cfg.seed)

    dataset = RehabDataset(
        processed_dir=cfg.processed_dir,
        seq_len=cfg.seq_len,
        feature_dim=cfg.input_size,
    )

    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0)

    model = RehabClassifier(
        input_size=cfg.input_size,
        hidden_size=cfg.hidden_size,
        num_classes=cfg.num_classes,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)

    best_acc = -1.0

    for epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        running_samples = 0
        epoch_correct = 0
        epoch_total = 0

        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = y.size(0)
            running_loss += loss.item() * bs
            running_samples += bs

            epoch_correct += (logits.argmax(dim=1) == y).sum().item()
            epoch_total += bs

        avg_loss = running_loss / max(1, running_samples)
        epoch_acc = epoch_correct / max(1, epoch_total)

        print(f"Epoch [{epoch + 1}/{cfg.epochs}] - Loss: {avg_loss:.4f} - Acc: {epoch_acc * 100:.2f}%")

        if epoch_acc > best_acc:
            best_acc = epoch_acc
            os.makedirs(os.path.dirname(cfg.checkpoint_path), exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "input_size": cfg.input_size,
                        "hidden_size": cfg.hidden_size,
                        "num_classes": cfg.num_classes,
                        "seq_len": cfg.seq_len,
                        "seed": cfg.seed,
                    },
                },
                cfg.checkpoint_path,
            )

    print(f"Best training accuracy: {best_acc * 100:.2f}%")
    print(f"Model saved to: {cfg.checkpoint_path}")


def main() -> None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(current_dir, "checkpoints", "rehab_model.pth")
    processed_dir = get_default_processed_dir()

    cfg = TrainConfig(
        processed_dir=processed_dir,
        checkpoint_path=checkpoint_path,
    )
    train_model(cfg)


if __name__ == "__main__":
    main()

