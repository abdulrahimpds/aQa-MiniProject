"""Experiment: NN-generated data learned by quantum neural networks."""

from __future__ import annotations

from src.config import DatasetConfig, FIGURES_DIR, RESULTS_DIR, TrainingConfig, get_torch_device
from src.data_generation import generate_from_model
from src.evaluation import plot_loss_curves, result_row, save_results_table
from src.nn_model import FeedForwardNN, make_nn_architectures
from src.qnn_model import TorchQNN, make_qnn_architectures
from src.training import train_model
from src.utils import save_json, set_seed


def run(seed: int = 2234, fast: bool = False) -> list[dict]:
    set_seed(seed)
    device = get_torch_device()
    dataset_config = DatasetConfig(
        n_train=12 if fast else 180,
        n_val=6 if fast else 45,
        n_test=6 if fast else 90,
        input_dim=2,
        seed=seed,
    )
    training_config = TrainingConfig(epochs=2 if fast else 160, learning_rate=0.04, batch_size=32, patience=2 if fast else 40)

    rows: list[dict] = []
    curves = {}
    nn_configs = make_nn_architectures(input_dim=dataset_config.input_dim)
    qnn_configs = make_qnn_architectures(input_dim=dataset_config.input_dim)
    if fast:
        nn_configs = nn_configs[:1]
        qnn_configs = qnn_configs[:1]

    for nn_config in nn_configs:
        generator = FeedForwardNN(nn_config).to(device)
        dataset = generate_from_model(generator, dataset_config, device=device)
        for qnn_config in qnn_configs:
            set_seed(seed + len(rows) + 1)
            learner = TorchQNN(qnn_config)
            result = train_model(learner, dataset, training_config, device)
            rows.append(result_row(nn_config.name, qnn_config.name, result, "nn_to_qnn"))
            curves[f"{nn_config.name}->{qnn_config.name}"] = result

    frame = save_results_table(rows, RESULTS_DIR / "nn_generates_qnn_learns.csv")
    plot_loss_curves(curves, FIGURES_DIR / "nn_generates_qnn_learns_losses.png", "NN-generated data learned by QNNs")
    save_json({"rows": rows}, RESULTS_DIR / "nn_generates_qnn_learns.json")
    print(frame)
    return rows


if __name__ == "__main__":
    run()
