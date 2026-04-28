"""Encoding-as-regularization experiment for the 8+ extension."""

from __future__ import annotations

from src.config import DatasetConfig, FIGURES_DIR, RESULTS_DIR, TrainingConfig, get_torch_device
from src.data_generation import generate_from_model
from src.evaluation import plot_loss_curves, result_row, save_results_table
from src.qnn_model import TorchQNN, QNNConfig, make_regularization_qnn_architectures
from src.training import train_model
from src.utils import save_json, set_seed


def run(seed: int = 3234, fast: bool = False) -> list[dict]:
    set_seed(seed)
    device = get_torch_device()
    dataset_config = DatasetConfig(
        n_train=12 if fast else 120,
        n_val=8 if fast else 120,
        n_test=8 if fast else 300,
        input_dim=2,
        train_noise_std=0.03,
        seed=seed,
    )
    training_config = TrainingConfig(epochs=2 if fast else 180, learning_rate=0.04, batch_size=32, patience=2 if fast else 45)

    generator_config = QNNConfig(
        name="regularization_target_rich_qnn",
        n_qubits=3,
        n_layers=5,
        input_dim=dataset_config.input_dim,
        encoding="mixed",
        entanglement="ring",
        data_reuploading=True,
    )
    generator = TorchQNN(generator_config)
    dataset = generate_from_model(generator, dataset_config, device=device)

    rows: list[dict] = []
    curves = {}
    learner_configs = make_regularization_qnn_architectures(input_dim=dataset_config.input_dim)
    if fast:
        learner_configs = learner_configs[:1]

    for learner_config in learner_configs:
        set_seed(seed + len(rows) + 1)
        learner = TorchQNN(learner_config)
        result = train_model(learner, dataset, training_config, device)
        rows.append(result_row(generator_config.name, learner_config.name, result, "encoding_regularization"))
        curves[learner_config.name] = result

    frame = save_results_table(rows, RESULTS_DIR / "regularization.csv")
    plot_loss_curves(curves, FIGURES_DIR / "regularization_losses.png", "Encoding as regularization")
    save_json({"rows": rows}, RESULTS_DIR / "regularization.json")
    print(frame)
    return rows


if __name__ == "__main__":
    run()
