import torch
from torch import nn
from torch.nn import functional as F

from MLP.model import GPTConfig, SmallGPT


class AdaptiveNeuronBank(nn.Module):
    """Vectorized independent AdaptiveLogicalNeuron units."""

    def __init__(self, input_dim: int, width: int):
        super().__init__()
        if input_dim < 1 or width < 1:
            raise ValueError("input_dim and width must be positive.")
        self.input_dim = input_dim
        self.width = width
        self.linear_weights = nn.Parameter(torch.empty(width, input_dim))
        self.linear_bias = nn.Parameter(torch.zeros(width))
        self.quadratic_matrices = nn.Parameter(
            torch.empty(width, input_dim, input_dim)
        )
        self.quadratic_bias = nn.Parameter(torch.zeros(width))
        self.tanh_weights = nn.Parameter(torch.empty(width, input_dim))
        self.tanh_bias = nn.Parameter(torch.zeros(width))
        self.gate_weights = nn.Parameter(torch.empty(width, 3, input_dim))
        self.gate_bias = nn.Parameter(torch.zeros(width, 3))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.linear_weights.unsqueeze(1))
        nn.init.xavier_uniform_(self.quadratic_matrices)
        nn.init.xavier_uniform_(self.tanh_weights.unsqueeze(1))
        nn.init.xavier_uniform_(self.gate_weights)
        nn.init.zeros_(self.linear_bias)
        nn.init.zeros_(self.quadratic_bias)
        nn.init.zeros_(self.tanh_bias)
        nn.init.zeros_(self.gate_bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.input_dim:
            raise ValueError(
                f"inputs must have shape (batch_size, {self.input_dim}), "
                f"received {tuple(inputs.shape)}"
            )

        linear = F.linear(inputs, self.linear_weights, self.linear_bias)
        symmetric_matrices = 0.5 * (
            self.quadratic_matrices
            + self.quadratic_matrices.transpose(1, 2)
        )
        quadratic = torch.einsum(
            "bi,wij,bj->bw",
            inputs,
            symmetric_matrices,
            inputs,
        ) + self.quadratic_bias
        tanh_branch = F.linear(
            torch.tanh(inputs),
            self.tanh_weights,
            self.tanh_bias,
        )
        branches = torch.stack((linear, quadratic, tanh_branch), dim=-1)
        gate_logits = torch.einsum(
            "bi,wci->bwc",
            inputs,
            self.gate_weights,
        ) + self.gate_bias
        return torch.tanh(torch.sum(torch.softmax(gate_logits, dim=-1) * branches, dim=-1))


class AdaptiveFeedForward(nn.Module):
    def __init__(self, config: GPTConfig, adaptive_input_dim: int = 24):
        super().__init__()
        if adaptive_input_dim < 1 or adaptive_input_dim > config.n_embd:
            raise ValueError("adaptive_input_dim must be between 1 and n_embd.")
        self.adaptive_input_dim = adaptive_input_dim
        baseline_width = 4 * config.n_embd
        baseline_parameter_count = (
            config.n_embd * baseline_width
            + baseline_width
            + baseline_width * config.n_embd
            + config.n_embd
        )
        fixed_parameter_count = (
            config.n_embd * adaptive_input_dim
            + adaptive_input_dim
            + config.n_embd
        )
        per_neuron_parameter_count = (
            adaptive_input_dim**2
            + 5 * adaptive_input_dim
            + 6
            + config.n_embd
        )
        self.adaptive_width = max(
            1,
            round(
                (baseline_parameter_count - fixed_parameter_count)
                / per_neuron_parameter_count
            ),
        )
        self.input_projection = nn.Linear(config.n_embd, adaptive_input_dim)
        self.neurons = AdaptiveNeuronBank(adaptive_input_dim, self.adaptive_width)
        self.output_projection = nn.Linear(self.adaptive_width, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = inputs.shape
        projected = self.input_projection(inputs)
        adaptive_outputs = self.neurons(projected.reshape(-1, self.adaptive_input_dim))
        adaptive_outputs = adaptive_outputs.reshape(
            batch_size,
            sequence_length,
            self.adaptive_width,
        )
        return self.dropout(self.output_projection(adaptive_outputs))


class AdaptiveGPT(SmallGPT):
    """SmallGPT with parameter-matched adaptive-neuron feed-forward blocks."""

    def __init__(self, config: GPTConfig, adaptive_input_dim: int = 24):
        super().__init__(config)
        adaptive_layers = [
            AdaptiveFeedForward(config, adaptive_input_dim)
            for _ in self.blocks
        ]
        for block, adaptive_layer in zip(self.blocks, adaptive_layers):
            block.mlp = adaptive_layer
        self.adaptive_input_dim = adaptive_input_dim
        self.adaptive_width = adaptive_layers[0].adaptive_width
