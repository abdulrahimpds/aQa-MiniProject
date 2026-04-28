"""Training loops for neural and quantum neural network learners."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import TrainingConfig
from src.data_generation import DatasetBundle
from src.utils import count_trainable_parameters


@dataclass
class TrainResult:
    train_loss: float
    val_loss: float | None
    test_loss: float
    generalization_gap: float
    parameter_count: int
    train_curve: list[float]
    val_curve: list[float]
    test_curve: list[float]


def evaluate_mse(model: nn.Module, x_values: torch.Tensor, y_values: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        predictions = model(x_values)
        return float(nn.functional.mse_loss(predictions, y_values).detach().cpu().item())


def train_model(model: nn.Module, dataset: DatasetBundle, config: TrainingConfig, device: torch.device) -> TrainResult:
    model.to(device)
    data = dataset.to(device)
    loader = DataLoader(
        TensorDataset(data.x_train, data.y_train),
        batch_size=min(config.batch_size, len(data.x_train)),
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_fn = nn.MSELoss()

    train_curve: list[float] = []
    val_curve: list[float] = []
    test_curve: list[float] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    has_validation = len(data.x_val) > 0

    for _epoch in range(config.epochs):
        model.train()
        for x_batch, y_batch in loader:
            optimizer.zero_grad(set_to_none=True)
            predictions = model(x_batch)
            loss = loss_fn(predictions, y_batch)
            loss.backward()
            optimizer.step()

        train_loss = evaluate_mse(model, data.x_train, data.y_train)
        val_loss = evaluate_mse(model, data.x_val, data.y_val) if has_validation else None
        train_curve.append(train_loss)
        if val_loss is not None:
            val_curve.append(val_loss)

        if has_validation:
            if val_loss is not None and val_loss + config.min_delta < best_val:
                best_val = val_loss
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    final_train = evaluate_mse(model, data.x_train, data.y_train)
    final_val = evaluate_mse(model, data.x_val, data.y_val) if has_validation else None
    final_test = evaluate_mse(model, data.x_test, data.y_test)
    return TrainResult(
        train_loss=final_train,
        val_loss=final_val,
        test_loss=final_test,
        generalization_gap=final_test - final_train,
        parameter_count=count_trainable_parameters(model),
        train_curve=train_curve,
        val_curve=val_curve,
        test_curve=[final_test],
    )
