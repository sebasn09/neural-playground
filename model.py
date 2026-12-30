import torch
from torch import nn


class DigitClassifier(nn.Module):
    """Red totalmente conectada: 784 -> 128 -> 64 -> 10."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def get_device() -> torch.device:
    """Usa CUDA si está disponible; en caso contrario, CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
