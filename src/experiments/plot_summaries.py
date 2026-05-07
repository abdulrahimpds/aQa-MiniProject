"""Create compact report figures from completed experiment CSV files."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from src.config import FIGURES_DIR, RESULTS_DIR, ensure_output_dirs


def _format_label(label: str) -> str:
    return label.replace("_", " ")


def _plot_heatmap(frame: pd.DataFrame, output_name: str, title: str) -> None:
    pivot = frame.pivot(index="generator", columns="learner", values="test_mse")
    values = pivot.to_numpy(dtype=float)

    plt.figure(figsize=(7.2, 4.6))
    image = plt.imshow(values, norm=LogNorm(vmin=max(values.min(), 1e-6), vmax=values.max()), cmap="viridis")
    plt.colorbar(image, label="test MSE")
    plt.xticks(np.arange(len(pivot.columns)), [_format_label(col) for col in pivot.columns], rotation=30, ha="right")
    plt.yticks(np.arange(len(pivot.index)), [_format_label(idx) for idx in pivot.index])
    plt.title(title)

    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            plt.text(col, row, f"{values[row, col]:.2g}", ha="center", va="center", color="white", fontsize=9)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / output_name, dpi=220)
    plt.close()


def _plot_regularization(frame: pd.DataFrame) -> None:
    labels = [_format_label(label) for label in frame["learner"]]
    x_values = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(7.2, 4.6))
    plt.bar(x_values - width, frame["train_mse"], width, label="train")
    plt.bar(x_values, frame["val_mse"], width, label="validation")
    plt.bar(x_values + width, frame["test_mse"], width, label="test")
    plt.xticks(x_values, labels, rotation=20, ha="right")
    plt.ylabel("MSE")
    plt.title("Encoding-as-regularization errors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "regularization_summary.png", dpi=220)
    plt.close()


def main() -> None:
    ensure_output_dirs()
    qnn_to_nn = pd.read_csv(RESULTS_DIR / "qnn_generates_nn_learns.csv")
    nn_to_qnn = pd.read_csv(RESULTS_DIR / "nn_generates_qnn_learns.csv")
    regularization = pd.read_csv(RESULTS_DIR / "regularization.csv")

    _plot_heatmap(qnn_to_nn, "qnn_to_nn_test_mse_heatmap.png", "QNN-generated data learned by NNs")
    _plot_heatmap(nn_to_qnn, "nn_to_qnn_test_mse_heatmap.png", "NN-generated data learned by QNNs")
    _plot_regularization(regularization)


if __name__ == "__main__":
    main()
