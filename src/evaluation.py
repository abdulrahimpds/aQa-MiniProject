"""Evaluation, plotting, and result formatting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.training import TrainResult


def result_row(generator: str, learner: str, result: TrainResult, direction: str) -> dict[str, float | int | str]:
    return {
        "direction": direction,
        "generator": generator,
        "learner": learner,
        "train_mse": result.train_loss,
        "val_mse": result.val_loss,
        "test_mse": result.test_loss,
        "generalization_gap": result.generalization_gap,
        "parameter_count": result.parameter_count,
        "epochs": len(result.train_curve),
    }


def save_results_table(rows: list[dict], output_path: str | Path) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def plot_loss_curves(curves: dict[str, TrainResult], output_path: str | Path, title: str) -> None:
    plt.figure(figsize=(8, 5))
    for label, result in curves.items():
        plt.plot(result.train_curve, linestyle="--", alpha=0.6, label=f"{label} train")
        if result.val_curve:
            plt.plot(result.val_curve, label=f"{label} validation")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.yscale("log")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=200)
    plt.close()


def plot_predictions(model: torch.nn.Module, x_values: torch.Tensor, y_values: torch.Tensor, output_path: str | Path, title: str) -> None:
    if x_values.shape[1] != 1:
        return
    model.eval()
    with torch.no_grad():
        predictions = model(x_values.to(next(model.parameters()).device)).detach().cpu()
    order = torch.argsort(x_values[:, 0])
    plt.figure(figsize=(8, 5))
    plt.scatter(x_values[:, 0], y_values, s=12, label="target", alpha=0.7)
    plt.plot(x_values[order, 0], predictions[order], color="black", label="prediction")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=200)
    plt.close()
