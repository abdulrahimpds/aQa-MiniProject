"""Experiment: QNN-generated data learned by classical neural networks."""

from __future__ import annotations

from src.config import DatasetConfig, FIGURES_DIR, RESULTS_DIR, TrainingConfig, get_torch_device
from src.data_generation import generate_from_model
from src.evaluation import plot_loss_curves, result_row, save_results_table
from src.nn_model import FeedForwardNN, make_nn_architectures
from src.qnn_model import TorchQNN, make_qnn_architectures
from src.training import train_model
from src.utils import save_json, set_seed


def run(seed: int = 1234, fast: bool = False) -> list[dict]:
    set_seed(seed)
    device = get_torch_device()
    dataset_config = DatasetConfig(
        n_train=16 if fast else 240,
        n_val=8 if fast else 60,
        n_test=8 if fast else 120,
        input_dim=2,
        seed=seed,
    )
    training_config = TrainingConfig(epochs=3 if fast else 220, learning_rate=0.01, patience=3 if fast else 50)

    rows: list[dict] = []
    curves = {}
    qnn_configs = make_qnn_architectures(input_dim=dataset_config.input_dim)
    nn_configs = make_nn_architectures(input_dim=dataset_config.input_dim)
    if fast:
        qnn_configs = qnn_configs[:1]
        nn_configs = nn_configs[:1]

    for qnn_config in qnn_configs:
        generator = TorchQNN(qnn_config)
        dataset = generate_from_model(generator, dataset_config, device=device)
        for nn_config in nn_configs:
            set_seed(seed + len(rows) + 1)
            learner = FeedForwardNN(nn_config)
            result = train_model(learner, dataset, training_config, device)
            rows.append(result_row(qnn_config.name, nn_config.name, result, "qnn_to_nn"))
            curves[f"{qnn_config.name}->{nn_config.name}"] = result

    frame = save_results_table(rows, RESULTS_DIR / "qnn_generates_nn_learns.csv")
    plot_loss_curves(curves, FIGURES_DIR / "qnn_generates_nn_learns_losses.png", "QNN-generated data learned by NNs")
    save_json({"rows": rows}, RESULTS_DIR / "qnn_generates_nn_learns.json")
    print(frame)
    return rows


if __name__ == "__main__":
    run()
