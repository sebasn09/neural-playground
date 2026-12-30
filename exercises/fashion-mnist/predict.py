"""Clasifica una imagen de prenda usando pesos entrenados con Fashion-MNIST."""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

EXERCISE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXERCISE_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXERCISE_DIR))

from model import DigitClassifier, get_device  # noqa: E402
from labels import CLASS_NAMES, MEAN, STD  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Predice una prenda de 28x28 o una imagen propia.")
    parser.add_argument("image", type=Path, help="Ruta a una imagen (PNG, JPG, etc.).")
    parser.add_argument("--weights", type=Path, default=EXERCISE_DIR / "fashion_model.pt")
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(f"No se encontraron los pesos: {args.weights}. Ejecuta primero 'python train.py' en esta carpeta.")
    if not args.image.exists():
        raise SystemExit(f"No se encontró la imagen: {args.image}")

    image = Image.open(args.image).convert("L")
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])
    tensor = transform(image).unsqueeze(0)

    device = get_device()
    model = DigitClassifier().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor.to(device)), dim=1).squeeze(0).cpu()

    top_probs, top_indices = probabilities.topk(3)
    print(f"Dispositivo: {device} | Imagen redimensionada a 28x28")
    print("Top 3 predicciones:")
    for prob, index in zip(top_probs.tolist(), top_indices.tolist()):
        print(f"  {CLASS_NAMES[index]}: {prob:.2%}")


if __name__ == "__main__":
    main()
