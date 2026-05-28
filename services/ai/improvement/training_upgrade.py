from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast


@dataclass(frozen=True)
class TrainingUpgradeConfig:
    lr: float = 3e-4
    weight_decay: float = 1e-2
    max_epochs: int = 50

    # scheduler
    scheduler: str = "cosine"  # {"cosine", "onecycle"}
    warmup_epochs: int = 2

    # stability
    grad_clip_norm: float = 1.0

    # AMP
    use_amp: bool = True

    # imbalance
    use_focal_loss: bool = False
    focal_gamma: float = 2.0

    early_stopping_patience: int = 8
    min_delta: float = 1e-4

    # reproducibility
    seed: int = 42


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class EarlyStopping:
    def __init__(self, patience: int = 8, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.counter = 0

    def step(self, metric: float) -> bool:
        """Return True if should stop."""
        if self.best is None:
            self.best = metric
            return False

        # higher is better
        if metric > (self.best + self.min_delta):
            self.best = metric
            self.counter = 0
            return False

        self.counter += 1
        return self.counter >= self.patience


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.ce = nn.CrossEntropyLoss(weight=weight, reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, targets)
        # compute pt = exp(-ce) for stability
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        return focal.mean()


def build_loss(
    num_classes: int,
    *,
    class_weights: Optional[torch.Tensor] = None,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
) -> nn.Module:
    if use_focal_loss:
        return FocalLoss(gamma=focal_gamma, weight=class_weights)
    return nn.CrossEntropyLoss(weight=class_weights)


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: TrainingUpgradeConfig,
    steps_per_epoch: int,
) -> Tuple[optim.Optimizer, Optional[Any]]:
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    if cfg.scheduler == "cosine":
        # cosine schedule from lr to 0
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.max_epochs - cfg.warmup_epochs))
        # warmup handled externally by scaling lr at beginning
        return optimizer, scheduler

    if cfg.scheduler == "onecycle":
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.lr,
            epochs=cfg.max_epochs,
            steps_per_epoch=max(1, steps_per_epoch),
            pct_start=cfg.warmup_epochs / max(1, cfg.max_epochs),
            anneal_strategy="cos",
            final_div_factor=10.0,
        )
        return optimizer, scheduler

    return optimizer, None


@torch.no_grad()
def compute_class_weights_from_counts(counts: torch.Tensor) -> torch.Tensor:
    # counts: [num_classes]
    counts = counts.float().clamp(min=1.0)
    inv = 1.0 / counts
    w = inv / inv.sum() * counts.numel()
    return w


def maybe_warmup_lr(
    optimizer: optim.Optimizer,
    base_lr: float,
    epoch: int,
    warmup_epochs: int,
) -> None:
    if warmup_epochs <= 0:
        return
    if epoch >= warmup_epochs:
        return
    scale = float(epoch + 1) / float(max(1, warmup_epochs))
    for pg in optimizer.param_groups:
        pg["lr"] = base_lr * scale


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[Dict[str, Any]],
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    *,
    scaler: Optional[GradScaler] = None,
    use_amp: bool = True,
    grad_clip_norm: float = 1.0,
) -> Dict[str, float]:
    model.train()

    total_loss = 0.0
    n = 0

    for batch in loader:
        camera = batch["camera"].to(device, dtype=torch.float32)
        imu = batch["imu"].to(device, dtype=torch.float32)
        y = batch["y"].to(device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None and device.type == "cuda":
            with autocast():
                out = model(camera, imu)
                logits = out["correctness_logits"]
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(camera, imu)
            logits = out["correctness_logits"]
            loss = loss_fn(logits, y)
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        n += bs

    return {"loss": total_loss / max(1, n)}


@torch.no_grad()
def evaluate_one_epoch(
    model: nn.Module,
    loader: Iterable[Dict[str, Any]],
    loss_fn: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()

    total_loss = 0.0
    n = 0

    all_preds = []
    all_targets = []

    for batch in loader:
        camera = batch["camera"].to(device, dtype=torch.float32)
        imu = batch["imu"].to(device, dtype=torch.float32)
        y = batch["y"].to(device, dtype=torch.long)

        out = model(camera, imu)
        logits = out["correctness_logits"]
        loss = loss_fn(logits, y)

        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.detach().cpu())
        all_targets.append(y.detach().cpu())

        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        n += bs

    preds_t = torch.cat(all_preds, dim=0)
    targets_t = torch.cat(all_targets, dim=0)
    acc = float((preds_t == targets_t).float().mean().item())

    return {"loss": total_loss / max(1, n), "accuracy": acc}


def fit(
    model: nn.Module,
    train_loader: Iterable[Dict[str, Any]],
    val_loader: Iterable[Dict[str, Any]],
    *,
    device: Optional[torch.device] = None,
    cfg: TrainingUpgradeConfig = TrainingUpgradeConfig(),
    class_counts: Optional[torch.Tensor] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(cfg.seed)
    model.to(device)

    steps_per_epoch = len(train_loader) if hasattr(train_loader, "__len__") else 100
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, steps_per_epoch)

    num_classes = 2
    class_weights = None
    if class_counts is not None:
        class_weights = compute_class_weights_from_counts(class_counts).to(device)

    loss_fn = build_loss(
        num_classes=num_classes,
        class_weights=class_weights,
        use_focal_loss=cfg.use_focal_loss,
        focal_gamma=cfg.focal_gamma,
    )

    scaler = GradScaler(enabled=(cfg.use_amp and device.type == "cuda"))

    early_stopping = EarlyStopping(patience=cfg.early_stopping_patience, min_delta=cfg.min_delta)

    best_val_acc = -math.inf
    history = []

    for epoch in range(cfg.max_epochs):
        maybe_warmup_lr(optimizer, cfg.lr, epoch, cfg.warmup_epochs)

        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            scaler=scaler,
            use_amp=cfg.use_amp,
            grad_clip_norm=cfg.grad_clip_norm,
        )

        val_stats = evaluate_one_epoch(model, val_loader, loss_fn, device)

        if scheduler is not None and cfg.scheduler == "cosine":
            if epoch >= cfg.warmup_epochs:
                scheduler.step()

        # Save best
        val_acc = float(val_stats["accuracy"])
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if checkpoint_path is not None:
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": dict(cfg.__dict__),
                        "val_accuracy": val_acc,
                    },
                    checkpoint_path,
                )

        history.append({"epoch": epoch, "train": train_stats, "val": val_stats})

        stop = early_stopping.step(val_acc)
        if stop:
            break

    return {"best_val_accuracy": best_val_acc, "history": history}

