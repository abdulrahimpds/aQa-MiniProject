"""Shared configuration objects and runtime device helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "report" / "figures"


@dataclass(frozen=True)
class DatasetConfig:
    n_train: int = 240
    n_val: int = 60
    n_test: int = 120
    input_dim: int = 2
    x_min: float = -3.141592653589793
    x_max: float = 3.141592653589793
    noise_std: float = 0.0
    train_noise_std: float = 0.0
    val_noise_std: float = 0.0
    test_noise_std: float = 0.0
    seed: int = 1234


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 250
    learning_rate: float = 0.02
    batch_size: int = 64
    weight_decay: float = 0.0
    patience: int = 60
    min_delta: float = 1e-6


@dataclass(frozen=True)
class QNNConfig:
    name: str
    n_qubits: int
    n_layers: int
    input_dim: int = 2
    encoding: str = "ry"
    entanglement: str = "chain"
    data_reuploading: bool = True
    trainable_encoding_scale: bool = False


@dataclass(frozen=True)
class NNConfig:
    name: str
    input_dim: int = 2
    hidden_layers: tuple[int, ...] = (32, 32)
    activation: str = "tanh"
    output_activation: str = "tanh"


def get_torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_output_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
