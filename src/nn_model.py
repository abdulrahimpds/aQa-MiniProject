"""Classical neural network models used in the QNN-vs-NN experiments."""

from __future__ import annotations

import torch
from torch import nn

from src.config import NNConfig


_ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
}


class FeedForwardNN(nn.Module):
    """Configurable multilayer perceptron for scalar regression."""

    def __init__(self, config: NNConfig):
        super().__init__()
        self.config = config
        layers: list[nn.Module] = []
        previous_dim = config.input_dim
        activation_cls = _ACTIVATIONS[config.activation]

        for hidden_dim in config.hidden_layers:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(activation_cls())
            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, 1))
        if config.output_activation != "identity":
            layers.append(_ACTIVATIONS[config.output_activation]())

        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


def make_nn_architectures(input_dim: int = 2) -> list[NNConfig]:
    return [
        NNConfig(name="nn_shallow", input_dim=input_dim, hidden_layers=(16,), activation="tanh"),
        NNConfig(name="nn_deep", input_dim=input_dim, hidden_layers=(32, 32, 32), activation="tanh"),
        NNConfig(name="nn_wide", input_dim=input_dim, hidden_layers=(96,), activation="tanh"),
    ]
