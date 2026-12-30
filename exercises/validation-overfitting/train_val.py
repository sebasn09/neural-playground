"""Separa entrenamiento/validación, detecta sobreajuste y evalúa test una sola vez."""

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

EXERCISE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXERCISE_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model import DigitClassifier, get_device  # noqa: E402
from save_plot import save_line_svg  # noqa: E402


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, optimizer=None) -> tuple[float, float]:
    """Ejecuta una época de entrenamiento (con optimizer) o validación (sin él)."""
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Curvas de entrenamiento/validación y early stopping.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-size", type=int, default=10000, help="Imágenes de validación separadas del train.")
    parser.add_argument("--patience", type=int, default=3, help="Épocas sin mejora de val_loss antes de parar; 0 desactiva.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=EXERCISE_DIR / "outputs")
    args = parser.parse_args()

    device = get_device()
    torch.manual_seed(args.seed)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    full_train = datasets.MNIST(root=PROJECT_ROOT / "data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=PROJECT_ROOT / "data", train=False, download=True, transform=transform)
    if not 1 <= args.val_size < len(full_train):
        raise SystemExit("--val-size debe ser mayor que 0 y menor que el tamaño del train (60.000).")

    train_set, val_set = random_split(
        full_train, [len(full_train) - args.val_size, args.val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(args.seed + 1),
    )
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)

    model = DigitClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss, best_epoch, best_state = float("inf"), 0, None
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        with torch.no_grad():
            va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        for key, value in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[key].append(value)

        improved = va_loss < best_val_loss
        if improved:
            best_val_loss, best_epoch = va_loss, epoch
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            stale_epochs = 0
        else:
            stale_epochs += 1

        print(f"Época {epoch} | train_loss {tr_loss:.4f} | val_loss {va_loss:.4f} | val_acc {va_acc:.2%}")
        if args.patience and stale_epochs >= args.patience:
            print(f"Early stopping: {stale_epochs} épocas sin mejorar la pérdida de validación.")
            break

    # El test solo se consulta UNA vez, con el checkpoint que mejoró en validación.
    model.load_state_dict(best_state)
    model.to(device)
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch"] + list(history))
        writer.writerows(zip(range(1, len(history["train_loss"]) + 1), *history.values()))
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_loss_at_best_val": test_loss,
        "test_accuracy_at_best_val": test_acc,
        "epochs_run": len(history["train_loss"]),
        "history": history,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save(best_state, args.output_dir / "best_model.pt")
    save_line_svg(
        {"train_loss": history["train_loss"], "val_loss": history["val_loss"]},
        "Pérdida de entrenamiento vs. validación",
        args.output_dir / "loss_curves.svg",
    )
    save_line_svg(
        {"train_acc": history["train_acc"], "val_acc": history["val_acc"]},
        "Precisión de entrenamiento vs. validación",
        args.output_dir / "accuracy_curves.svg",
    )
    print(f"\nMejor época (val_loss): {best_epoch} | Precisión test en ese checkpoint: {test_acc:.2%}")
    print(f"Archivos guardados en: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
