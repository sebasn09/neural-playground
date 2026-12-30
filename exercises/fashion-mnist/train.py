"""Entrena la red de Neural Playground con Fashion-MNIST en lugar de MNIST."""

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena un clasificador de prendas con Fashion-MNIST.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", type=Path, default=EXERCISE_DIR / "fashion_model.pt")
    args = parser.parse_args()

    device = get_device()
    print(f"Dispositivo: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_set = datasets.FashionMNIST(root=PROJECT_ROOT / "data", train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST(root=PROJECT_ROOT / "data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)

    model = DigitClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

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

        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                correct += (model(images).argmax(dim=1) == labels).sum().item()

        avg_loss = running_loss / len(train_set)
        accuracy = correct / len(test_set)
        print(f"Época {epoch}/{args.epochs} | pérdida: {avg_loss:.4f} | precisión test: {accuracy:.2%}")

    torch.save(model.state_dict(), args.output)
    print(f"Pesos guardados en: {args.output.resolve()}")


if __name__ == "__main__":
    main()
