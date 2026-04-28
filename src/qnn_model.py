"""PennyLane-based quantum neural network models."""

from __future__ import annotations

import math

import pennylane as qml
import torch
from torch import nn

from src.config import QNNConfig


class TorchQNN(nn.Module):
    """Small data-reuploading PQC exposed as a PyTorch module."""

    def __init__(self, config: QNNConfig):
        super().__init__()
        self.config = config
        self.weights = nn.Parameter(0.1 * torch.randn(config.n_layers, config.n_qubits, 3, dtype=torch.float64))
        if config.trainable_encoding_scale:
            self.encoding_scale = nn.Parameter(torch.ones(config.n_layers, config.n_qubits, dtype=torch.float64))
        else:
            self.register_buffer("encoding_scale", torch.ones(config.n_layers, config.n_qubits, dtype=torch.float64))

        self.dev = qml.device("default.qubit", wires=config.n_qubits)
        self.qnode = qml.QNode(self._circuit, self.dev, interface="torch", diff_method="backprop")

    def _feature_value(self, inputs: torch.Tensor, qubit: int) -> torch.Tensor:
        feature_index = qubit % self.config.input_dim
        return inputs[feature_index]

    def _apply_encoding(self, inputs: torch.Tensor, layer: int) -> None:
        for qubit in range(self.config.n_qubits):
            angle = self.encoding_scale[layer, qubit] * self._feature_value(inputs, qubit)
            if self.config.encoding == "rx":
                qml.RX(angle, wires=qubit)
            elif self.config.encoding == "ry":
                qml.RY(angle, wires=qubit)
            elif self.config.encoding == "rz":
                qml.RZ(angle, wires=qubit)
            elif self.config.encoding == "mixed":
                qml.RX(angle, wires=qubit)
                qml.RZ(angle * angle / math.pi, wires=qubit)
            else:
                raise ValueError(f"Unknown encoding: {self.config.encoding}")

    def _apply_entanglement(self) -> None:
        if self.config.n_qubits <= 1:
            return
        for qubit in range(self.config.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        if self.config.entanglement == "ring" and self.config.n_qubits > 2:
            qml.CNOT(wires=[self.config.n_qubits - 1, 0])

    def _circuit(self, inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        if not self.config.data_reuploading:
            self._apply_encoding(inputs, 0)

        for layer in range(self.config.n_layers):
            if self.config.data_reuploading:
                self._apply_encoding(inputs, layer)
            for qubit in range(self.config.n_qubits):
                qml.Rot(weights[layer, qubit, 0], weights[layer, qubit, 1], weights[layer, qubit, 2], wires=qubit)
            self._apply_entanglement()

        return qml.expval(qml.PauliZ(0))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs.to(device=self.weights.device, dtype=torch.float64)
        if inputs.ndim == 1:
            return self.qnode(inputs, self.weights).float()
        outputs = [self.qnode(sample, self.weights) for sample in inputs]
        return torch.stack(outputs).to(inputs.device).float()


def make_qnn_architectures(input_dim: int = 2) -> list[QNNConfig]:
    return [
        QNNConfig(name="qnn_ry_2q_2l", n_qubits=2, n_layers=2, input_dim=input_dim, encoding="ry", entanglement="chain"),
        QNNConfig(name="qnn_rz_3q_3l", n_qubits=3, n_layers=3, input_dim=input_dim, encoding="rz", entanglement="ring"),
        QNNConfig(name="qnn_mixed_3q_3l", n_qubits=3, n_layers=3, input_dim=input_dim, encoding="mixed", entanglement="ring"),
    ]


def make_regularization_qnn_architectures(input_dim: int = 2) -> list[QNNConfig]:
    return [
        QNNConfig(name="encoding_rich_reupload", n_qubits=3, n_layers=4, input_dim=input_dim, encoding="mixed", entanglement="ring", data_reuploading=True),
        QNNConfig(name="encoding_simple_reupload", n_qubits=3, n_layers=4, input_dim=input_dim, encoding="ry", entanglement="ring", data_reuploading=True),
        QNNConfig(name="encoding_single_upload", n_qubits=3, n_layers=4, input_dim=input_dim, encoding="ry", entanglement="ring", data_reuploading=False),
    ]
