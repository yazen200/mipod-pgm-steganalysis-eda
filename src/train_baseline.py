import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class SpatialBaselineNet(nn.Module):
    """Lightweight spatial steganalysis baseline for 256x256 grayscale inputs."""

    def __init__(self, in_channels: int = 1, num_classes: int = 2) -> None:
        super().__init__()
        # Preserve fine spatial residuals early instead of aggressive pooling
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def compute_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    """Compute accuracy and detection error P_E for binary steganalysis (0=Cover, 1=Stego)."""
    preds = torch.argmax(logits, dim=1)
    accuracy = (preds == targets).float().mean().item()

    false_positive_mask = targets == 0
    false_negative_mask = targets == 1

    p_fa = (
        (preds[false_positive_mask] == 1).float().mean().item()
        if false_positive_mask.any()
        else 0.0
    )
    p_md = (
        (preds[false_negative_mask] == 0).float().mean().item()
        if false_negative_mask.any()
        else 0.0
    )
    p_e = 0.5 * (p_fa + p_md)

    return {
        "accuracy": round(accuracy, 6),
        "p_fa": round(p_fa, 6),
        "p_md": round(p_md, 6),
        "p_e": round(p_e, 6),
    }


def make_synthetic_loader(
    num_samples: int, batch_size: int, image_size: int = 256, seed: int = 42
) -> DataLoader:
    """Create a dummy 256x256 grayscale loader for quick smoke testing."""
    rng = np.random.default_rng(seed)
    images = rng.normal(loc=0.0, scale=1.0, size=(num_samples, 1, image_size, image_size)).astype(
        np.float32
    )
    labels = rng.integers(0, 2, size=(num_samples,), dtype=np.int64)
    dataset = TensorDataset(torch.from_numpy(images), torch.from_numpy(labels))
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_logits = []
    all_targets = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            all_logits.append(logits.detach().cpu())
            all_targets.append(targets.detach().cpu())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    metrics = compute_metrics(torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0))
    metrics["loss"] = round(avg_loss, 6)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline trainer for 256x256 spatial steganalysis")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--smoke-test", action="store_true", help="Run with synthetic 256x256 data")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.smoke_test:
        raise RuntimeError(
            "Connect your PGM DataLoaders here or pass --smoke-test to verify the training loop."
        )

    train_loader = make_synthetic_loader(num_samples=128, batch_size=args.batch_size, seed=42)
    val_loader = make_synthetic_loader(num_samples=64, batch_size=args.batch_size, seed=123)

    model = SpatialBaselineNet(in_channels=1, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_pe = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_stats = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_stats = run_epoch(model, val_loader, criterion, device, optimizer=None)

        record = {"epoch": epoch, "train": train_stats, "val": val_stats}
        history.append(record)

        if val_stats["p_e"] < best_pe:
            best_pe = val_stats["p_e"]
            torch.save(model.state_dict(), args.output_dir / "best_model.pt")

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_stats['loss']:.4f}, Acc: {train_stats['accuracy']:.4f}, P_E: {train_stats['p_e']:.4f} | "
            f"Val Loss: {val_stats['loss']:.4f}, Acc: {val_stats['accuracy']:.4f}, P_E: {val_stats['p_e']:.4f}"
        )

    with (args.output_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
