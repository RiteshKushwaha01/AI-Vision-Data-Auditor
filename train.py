"""Custom CNN detector, manual training loop, scheduler, early stopping, TensorBoard."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import CocoDetectionDataset, denormalize_image, detection_collate

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
METRICS_PATH = OUTPUT_DIR / "training_metrics.json"
GRID_SIZE = 8


class ResidualBlock(nn.Module):
    """Hand-written residual block (not torchvision ResNet)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class SkipGridDetector(nn.Module):
    """
    Lightweight grid detector.

    Stem uses a 7x7 kernel for a wide industrial-scene receptive field.
    Four stages with skip connections keep gradients stable on a tiny dataset
    without importing a stock ResNet backbone. The head predicts objectness,
    box offsets, and class logits on an SxS grid (YOLO-style, one box / cell).
    """

    def __init__(self, num_classes: int, grid_size: int = GRID_SIZE) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.stage1 = ResidualBlock(32, 64, stride=1)
        self.stage2 = ResidualBlock(64, 128, stride=2)
        self.stage3 = ResidualBlock(128, 192, stride=2)
        self.stage4 = ResidualBlock(192, 256, stride=1)
        # 256x256 input -> stem/pool/stage2/stage3 => 16x16, then adapt to SxS.
        self.pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        self.head = nn.Conv2d(256, 1 + 4 + num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        pred = self.head(x)
        objectness = pred[:, 0:1]
        boxes = pred[:, 1:5]
        logits = pred[:, 5:]
        return {"objectness": objectness, "boxes": boxes, "logits": logits}


def encode_targets(
    boxes_batch: list[torch.Tensor],
    labels_batch: list[torch.Tensor],
    grid_size: int,
    num_classes: int,
    device: torch.device,
    image_size: int,
) -> dict[str, torch.Tensor]:
    """Encode xyxy pixel boxes into grid objectness / offsets / one-hot classes."""
    batch = len(boxes_batch)
    obj = torch.zeros(batch, 1, grid_size, grid_size, device=device)
    box_t = torch.zeros(batch, 4, grid_size, grid_size, device=device)
    cls_t = torch.zeros(batch, num_classes, grid_size, grid_size, device=device)
    span = float(image_size)
    for b, (boxes, labels) in enumerate(zip(boxes_batch, labels_batch)):
        if boxes.numel() == 0:
            continue
        boxes = boxes.to(device)
        labels = labels.to(device)
        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = box
            cx = ((x1 + x2) / 2.0).clamp(0, span - 1)
            cy = ((y1 + y2) / 2.0).clamp(0, span - 1)
            gx = min(grid_size - 1, int(cx / span * grid_size))
            gy = min(grid_size - 1, int(cy / span * grid_size))
            obj[b, 0, gy, gx] = 1.0
            box_t[b, 0, gy, gx] = cx / span
            box_t[b, 1, gy, gx] = cy / span
            box_t[b, 2, gy, gx] = ((x2 - x1) / span).clamp(1e-3, 1.0)
            box_t[b, 3, gy, gx] = ((y2 - y1) / span).clamp(1e-3, 1.0)
            cls_t[b, int(label.item()), gy, gx] = 1.0
    return {"objectness": obj, "boxes": box_t, "classes": cls_t}


def detection_loss(
    preds: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Custom loss: BCE objectness + Smooth-L1 boxes + CE classes on positive cells."""
    obj_pred = preds["objectness"]
    obj_true = targets["objectness"]
    obj_loss = F.binary_cross_entropy_with_logits(obj_pred, obj_true)

    pos = obj_true > 0.5
    if not bool(pos.any()):
        box_loss = obj_pred.new_tensor(0.0)
        cls_loss = obj_pred.new_tensor(0.0)
    else:
        pos_count = pos.sum().clamp(min=1)
        box_loss = F.smooth_l1_loss(
            preds["boxes"].permute(0, 2, 3, 1)[pos.squeeze(1)],
            targets["boxes"].permute(0, 2, 3, 1)[pos.squeeze(1)],
            reduction="sum",
        ) / pos_count
        logits = preds["logits"].permute(0, 2, 3, 1)[pos.squeeze(1)]
        class_ids = targets["classes"].permute(0, 2, 3, 1)[pos.squeeze(1)].argmax(dim=-1)
        cls_loss = F.cross_entropy(logits, class_ids)

    total = obj_loss + box_loss + cls_loss
    return {
        "loss": total,
        "obj_loss": obj_loss.detach(),
        "box_loss": box_loss.detach(),
        "cls_loss": cls_loss.detach(),
    }


class EarlyStopping:
    def __init__(self, patience: int = 4, min_delta: float = 1e-3) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = math.inf
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            self.should_stop = True
        return False


def draw_overlay(image_chw: torch.Tensor, boxes: torch.Tensor) -> np.ndarray:
    canvas = denormalize_image(image_chw).copy()
    for box in boxes.cpu().numpy():
        x1, y1, x2, y2 = [int(v) for v in box]
        canvas[max(0, y1) : max(0, y1) + 2, max(0, x1) : max(0, x2)] = (0, 255, 0)
        canvas[max(0, y2) : max(0, y2) + 2, max(0, x1) : max(0, x2)] = (0, 255, 0)
    return canvas


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    num_classes: int,
    image_size: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "obj_loss": 0.0, "box_loss": 0.0, "cls_loss": 0.0}
    steps = 0
    for batch in loader:
        images = batch["images"].to(device)
        targets = encode_targets(
            batch["boxes"],
            batch["labels"],
            GRID_SIZE,
            num_classes,
            device,
            image_size,
        )
        with torch.set_grad_enabled(training):
            preds = model(images)
            losses = detection_loss(preds, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        for key in totals:
            totals[key] += float(losses[key] if key != "loss" else losses["loss"].detach())
        steps += 1
    return {key: value / max(steps, 1) for key, value in totals.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom skip-grid detector.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    train_raw = CocoDetectionDataset(image_size=args.image_size, training=True, seed=args.seed)
    val_raw = CocoDetectionDataset(image_size=args.image_size, training=False, seed=args.seed)
    val_len = max(1, int(0.15 * len(train_raw)))
    train_len = len(train_raw) - val_len
    perm = torch.randperm(len(train_raw), generator=torch.Generator().manual_seed(args.seed)).tolist()
    train_set = Subset(train_raw, perm[val_len:])
    val_set = Subset(val_raw, perm[:val_len])

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=detection_collate,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=detection_collate,
    )

    model = SkipGridDetector(num_classes=train_raw.num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    stopper = EarlyStopping(patience=args.patience)
    writer = SummaryWriter(log_dir=str(OUTPUT_DIR / "tensorboard"))

    history: list[dict[str, float]] = []
    print(f"Device={device} train={train_len} val={val_len} classes={train_raw.num_classes}")

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_stats = run_epoch(
            model, train_loader, optimizer, device, train_raw.num_classes, args.image_size
        )
        val_stats = run_epoch(
            model, val_loader, None, device, train_raw.num_classes, args.image_size
        )
        scheduler.step()
        improved = stopper.step(val_stats["loss"])

        sample = next(iter(train_loader))
        overlay = draw_overlay(sample["images"][0], sample["boxes"][0])
        writer.add_image("augmented/sample", overlay, epoch, dataformats="HWC")
        for key, value in train_stats.items():
            writer.add_scalar(f"train/{key}", value, epoch)
        for key, value in val_stats.items():
            writer.add_scalar(f"val/{key}", value, epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "val_loss": val_stats["loss"],
            "train_obj_loss": train_stats["obj_loss"],
            "train_box_loss": train_stats["box_loss"],
            "train_cls_loss": train_stats["cls_loss"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - started, 2),
        }
        history.append(row)
        print(
            f"epoch {epoch:02d} train={train_stats['loss']:.4f} "
            f"val={val_stats['loss']:.4f} lr={row['lr']:.6f}"
        )

        if improved:
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_stats["loss"],
                    "num_classes": train_raw.num_classes,
                },
                CHECKPOINT_DIR / "best.pt",
            )
        if stopper.should_stop:
            print(f"Early stopping at epoch {epoch}")
            break

    writer.close()
    payload = {
        "grid_size": GRID_SIZE,
        "image_size": args.image_size,
        "device": str(device),
        "history": history,
        "best_val_loss": stopper.best,
        "categories": train_raw.categories,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
