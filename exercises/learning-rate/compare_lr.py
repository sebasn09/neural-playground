"""Compara varios learning rates entrenando la misma red desde cero."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

EXERCISE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXERCISE_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model import DigitClassifier, get_device  # noqa: E402

COLORS = ("#ef233c", "#38bdf8", "#fbbf24", "#4ade80", "#c084fc")


def save_line_svg(series: dict[str, list[float]], title: str, path: Path) -> None:
    """Guarda curvas simples en SVG para no depender de matplotlib."""
    width, height = 820, 420
    left, top, plot_w, plot_h = 70, 65, 690, 290
    values = [v for points in series.values() for v in points]
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    low -= span * 0.08
    high += span * 0.08
    span = high - low
    count = max(len(points) for points in series.values())
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif">',
        f'<rect width="100%" height="100%" fill="#111111"/>',
        f'<text x="{left}" y="32" fill="#ffffff" font-size="19" font-weight="bold">{title}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#666"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#666"/>',
    ]
    for step in range(count):
        x = left + (plot_w * step / max(count - 1, 1))
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 24}" fill="#ccc" text-anchor="middle" font-size="12">Época {step + 1}</text>')
    for i in range(5):
        y = top + plot_h - plot_h * i / 4
        value = low + span * i / 4
        parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" fill="#ccc" text-anchor="end" font-size="11">{value:.3f}</text>')
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#222"/>')
    for index, (label, points) in enumerate(series.items()):
        color = COLORS[index % len(COLORS)]
        coords = []
        for step, value in enumerate(points):
            x = left + plot_w * step / max(count - 1, 1)
            y = top + plot_h - (value - low) / span * plot_h
            coords.append(f"{x:.1f},{y:.1f}")
        parts.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        parts.append(f'<rect x="{left + 10 + index * 155}" y="{height - 28}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{left + 28 + index * 155}" y="{height - 17}" fill="#eee" font-size="12">{label}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparativa controlada de tasas de aprendizaje.")
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.1, 0.001, 0.0001])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=EXERCISE_DIR / "outputs")
    args = parser.parse_args()

    device = get_device()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_set = datasets.MNIST(root=PROJECT_ROOT / "data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=PROJECT_ROOT / "data", train=False, download=True, transform=transform)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)

    results: dict[str, dict[str, list[float]]] = {}
    rows: list[list[object]] = []
    for lr in args.lrs:
        print(f"\n--- Learning rate = {lr} ---")
        torch.manual_seed(args.seed)
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, num_workers=0,
            generator=torch.Generator().manual_seed(args.seed),
        )
        model = DigitClassifier().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses, accuracies = [], []

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * images.size(0)

            avg_loss = running_loss / len(train_set)
            test_acc = evaluate(model, test_loader, device)
            losses.append(avg_loss)
            accuracies.append(test_acc)
            rows.append([lr, epoch, round(avg_loss, 6), round(test_acc, 6)])
            print(f"Época {epoch}/{args.epochs} | pérdida train: {avg_loss:.4f} | precisión test: {test_acc:.2%}")

        key = f"lr={lr}"
        results[key] = {"train_loss": losses, "test_accuracy": accuracies}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["learning_rate", "epoch", "train_loss", "test_accuracy"])
        writer.writerows(rows)
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_line_svg(
        {k: v["train_loss"] for k, v in results.items()},
        "Pérdida de entrenamiento según learning rate",
        args.output_dir / "train_loss.svg",
    )
    save_line_svg(
        {k: v["test_accuracy"] for k, v in results.items()},
        "Precisión en test según learning rate",
        args.output_dir / "test_accuracy.svg",
    )
    print(f"\nResultados guardados en: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
