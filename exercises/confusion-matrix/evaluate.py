"""Evalúa un modelo MNIST ya entrenado y genera su matriz de confusión."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model import DigitClassifier, get_device  # noqa: E402


def build_confusion_matrix(targets: list[int], predictions: list[int], num_classes: int = 10) -> list[list[int]]:
    """Cuenta resultados: filas = clase real, columnas = clase predicha."""
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for target, prediction in zip(targets, predictions):
        matrix[target][prediction] += 1
    return matrix


def save_csv(matrix: list[list[int]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["clase_real \\ predicha"] + [f"pred_{i}" for i in range(10)])
        for label, row in enumerate(matrix):
            writer.writerow([label] + row)


def save_svg(matrix: list[list[int]], path: Path) -> None:
    """Crea un mapa de calor SVG sin necesidad de matplotlib."""
    max_value = max(max(row) for row in matrix) or 1
    cell, left, top = 54, 95, 85
    size = left + cell * 10 + 40
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size + 35}" font-family="sans-serif">',
        f'<rect width="100%" height="100%" fill="#111111"/>',
        '<text x="20" y="28" fill="#ffffff" font-size="20" font-weight="bold">Matriz de confusión — MNIST</text>',
        '<text x="20" y="52" fill="#ef233c" font-size="13">Filas: dígito real · Columnas: dígito predicho</text>',
    ]
    for i in range(10):
        parts.append(f'<text x="{left + i * cell + 22}" y="{top - 12}" fill="#ffffff" text-anchor="middle">{i}</text>')
        parts.append(f'<text x="{left - 18}" y="{top + i * cell + 34}" fill="#ffffff" text-anchor="end">{i}</text>')
    for r, row in enumerate(matrix):
        for c, value in enumerate(row):
            intensity = value / max_value
            # Fondo oscuro para celdas vacías y rojo proporcional para el conteo.
            red = int(25 + 214 * (intensity ** 0.5))
            text_color = "#111111" if intensity > 0.62 else "#ffffff"
            x, y = left + c * cell, top + r * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" rx="4" fill="rgb({red},20,35)"/>')
            parts.append(f'<text x="{x + 26}" y="{y + 32}" fill="{text_color}" text-anchor="middle" font-size="13">{value}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Matriz de confusión sobre el conjunto de prueba de MNIST.")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "mnist_model.pt", help="Archivo .pt con los pesos.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("outputs"))
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(f"No se encontraron los pesos en {args.weights}. Ejecuta primero 'python train.py' en la raíz.")

    device = get_device()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_set = datasets.MNIST(root=PROJECT_ROOT / "data", train=False, download=True, transform=transform)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = DigitClassifier().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()

    targets: list[int] = []
    predictions: list[int] = []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            batch_predictions = outputs.argmax(dim=1).cpu().tolist()
            predictions.extend(batch_predictions)
            targets.extend(labels.tolist())

    matrix = build_confusion_matrix(targets, predictions)
    total = len(targets)
    correct = sum(matrix[i][i] for i in range(10))
    accuracy = correct / total
    recall_per_class = {
        str(i): (matrix[i][i] / sum(matrix[i]) if sum(matrix[i]) else 0.0)
        for i in range(10)
    }
    confusions = sorted(
        ((matrix[r][c], r, c) for r in range(10) for c in range(10) if r != c and matrix[r][c] > 0),
        reverse=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(matrix, args.output_dir / "confusion_matrix.csv")
    save_svg(matrix, args.output_dir / "confusion_matrix.svg")
    summary = {
        "device": str(device),
        "test_samples": total,
        "correct_predictions": correct,
        "test_accuracy": accuracy,
        "recall_per_class": recall_per_class,
        "top_10_confusions": [{"real": r, "predicted": c, "count": n} for n, r, c in confusions[:10]],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Dispositivo: {device} | Muestras: {total}")
    print(f"Precisión real en test: {accuracy:.4%} ({correct}/{total})")
    print("\nFilas = clase real, columnas = clase predicha:")
    print("     " + " ".join(f"{c:5d}" for c in range(10)))
    for r, row in enumerate(matrix):
        print(f"{r:3d}: " + " ".join(f"{v:5d}" for v in row))
    print("\nConfusiones más frecuentes (fuera de la diagonal):")
    for count, real, predicted in confusions[:10]:
        print(f"  real {real} -> predicho {predicted}: {count} casos")
    print(f"\nArchivos guardados en: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
