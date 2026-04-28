"""Synthetic data generation for QNN-vs-NN expressivity experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.config import DatasetConfig
from src.utils import set_seed


@dataclass
class DatasetBundle:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor

    def to(self, device: torch.device) -> "DatasetBundle":
        return DatasetBundle(
            self.x_train.to(device=device, dtype=torch.float32),
            self.y_train.to(device=device, dtype=torch.float32),
            self.x_val.to(device=device, dtype=torch.float32),
            self.y_val.to(device=device, dtype=torch.float32),
            self.x_test.to(device=device, dtype=torch.float32),
            self.y_test.to(device=device, dtype=torch.float32),
        )


def sample_inputs(config: DatasetConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    set_seed(config.seed)
    total = config.n_train + config.n_val + config.n_test
    inputs = config.x_min + (config.x_max - config.x_min) * torch.rand(total, config.input_dim)
    train_end = config.n_train
    val_end = config.n_train + config.n_val
    return inputs[:train_end], inputs[train_end:val_end], inputs[val_end:]


def _add_noise(values: torch.Tensor, noise_std: float, seed: int) -> torch.Tensor:
    if noise_std <= 0:
        return values
    generator = torch.Generator(device=values.device).manual_seed(seed)
    return values + noise_std * torch.randn(values.shape, device=values.device, generator=generator)


@torch.no_grad()
def generate_from_model(model: torch.nn.Module, config: DatasetConfig, device: torch.device | None = None) -> DatasetBundle:
    device = device or next(model.parameters()).device
    x_train, x_val, x_test = sample_inputs(config)
    x_train = x_train.to(device)
    x_val = x_val.to(device)
    x_test = x_test.to(device)
    model.eval()
    y_train = model(x_train).detach()
    y_val = model(x_val).detach() if len(x_val) else torch.empty(0, device=device)
    y_test = model(x_test).detach()

    train_noise = config.train_noise_std or config.noise_std
    val_noise = config.val_noise_std or config.noise_std
    test_noise = config.test_noise_std or config.noise_std
    y_train = _add_noise(y_train, train_noise, config.seed + 1)
    y_val = _add_noise(y_val, val_noise, config.seed + 2)
    y_test = _add_noise(y_test, test_noise, config.seed + 3)

    return DatasetBundle(
        x_train.cpu().float(),
        y_train.cpu().float(),
        x_val.cpu().float(),
        y_val.cpu().float(),
        x_test.cpu().float(),
        y_test.cpu().float(),
    )
