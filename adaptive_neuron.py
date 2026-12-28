import torch
from torch import nn


class AdaptiveLogicalNeuron(nn.Module):
    """A one-output neuron with linear, quadratic, and tanh branches."""

    def __init__(self, input_dim: int, activation: str = "identity"):
        super().__init__()
        if input_dim < 1:
            raise ValueError("input_dim must be at least 1")
        if activation not in {"identity", "tanh"}:
            raise ValueError("activation must be 'identity' or 'tanh'")

        self.input_dim = input_dim
        self.activation_name = activation

        self.linear_weights = nn.Parameter(torch.empty(input_dim))
        self.linear_bias = nn.Parameter(torch.zeros(1))

        self.quadratic_matrix = nn.Parameter(torch.empty(input_dim, input_dim))
        self.quadratic_bias = nn.Parameter(torch.zeros(1))

        self.tanh_weights = nn.Parameter(torch.empty(input_dim))
        self.tanh_bias = nn.Parameter(torch.zeros(1))

        self.gate = nn.Linear(input_dim, 3)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.linear_weights.unsqueeze(0))
        nn.init.xavier_uniform_(self.quadratic_matrix)
        nn.init.xavier_uniform_(self.tanh_weights.unsqueeze(0))
        nn.init.zeros_(self.linear_bias)
        nn.init.zeros_(self.quadratic_bias)
        nn.init.zeros_(self.tanh_bias)
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward_with_details(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"x must have shape (batch_size, {self.input_dim}), received {tuple(x.shape)}"
            )

        linear = x @ self.linear_weights + self.linear_bias

        symmetric_matrix = 0.5 * (
            self.quadratic_matrix + self.quadratic_matrix.transpose(0, 1)
        )
        quadratic = torch.einsum("bi,ij,bj->b", x, symmetric_matrix, x)
        quadratic = quadratic + self.quadratic_bias

        tanh_branch = torch.tanh(x) @ self.tanh_weights + self.tanh_bias

        branches = torch.stack((linear, quadratic, tanh_branch), dim=1)
        gate_weights = torch.softmax(self.gate(x), dim=1)
        combined = torch.sum(gate_weights * branches, dim=1)

        if self.activation_name == "tanh":
            output = torch.tanh(combined)
        else:
            output = combined

        return output, gate_weights, branches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _, _ = self.forward_with_details(x)
        return output


class WideAdaptiveNetwork(nn.Module):
    """Independent adaptive neurons combined by learned significance gates."""

    def __init__(self, input_dim: int, width: int, prune_threshold: float = 0.05):
        super().__init__()
        if width < 1:
            raise ValueError("width must be at least 1")
        if not 0.0 < prune_threshold < 1.0:
            raise ValueError("prune_threshold must be between 0 and 1")

        self.width = width
        self.prune_threshold = prune_threshold
        self.neurons = nn.ModuleList(
            [AdaptiveLogicalNeuron(input_dim=input_dim) for _ in range(width)]
        )
        self.significance_gates = nn.ModuleList(
            [nn.Linear(input_dim, 1) for _ in range(width)]
        )
        self.output_bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("active_mask", torch.ones(width, dtype=torch.bool))

    def forward_with_details(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        neuron_outputs = []
        contribution_weights = []
        neuron_branches = []
        active_indices = self.active_mask.nonzero(as_tuple=True)[0]

        for index in active_indices:
            neuron_index = index.item()
            neuron_output, _, branches = self.neurons[neuron_index].forward_with_details(x)
            neuron_outputs.append(neuron_output)
            neuron_branches.append(branches)
            contribution_weights.append(
                torch.sigmoid(self.significance_gates[neuron_index](x)).squeeze(-1)
            )

        if not neuron_outputs:
            batch_size = x.shape[0]
            output = self.output_bias.expand(batch_size)
            weights = x.new_zeros((batch_size, 0))
            branches = x.new_zeros((batch_size, 0, 3))
            contributions = x.new_zeros((batch_size, 0))
            return output, weights, branches, contributions

        weights = torch.stack(contribution_weights, dim=1)
        outputs = torch.stack(neuron_outputs, dim=1)
        contributions = weights * outputs
        output = torch.sum(contributions, dim=1) + self.output_bias
        branches = torch.stack(neuron_branches, dim=1)
        return output, weights, branches, contributions

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _, _, _ = self.forward_with_details(x)
        return output

    def significance_penalty(self, contributions: torch.Tensor) -> torch.Tensor:
        if contributions.shape[1] == 0:
            return self.output_bias.new_zeros(())
        return contributions.abs().mean(dim=0).sum()

    def contribution_significance(self, contributions: torch.Tensor) -> torch.Tensor:
        if contributions.shape[1] == 0:
            return self.output_bias.new_zeros((0,))
        importance = contributions.abs().mean(dim=0)
        return importance / importance.sum().clamp_min(torch.finfo(importance.dtype).eps)

    def prune(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        max_relative_loss_increase: float = 0.05,
    ) -> list[int]:
        if max_relative_loss_increase < 0:
            raise ValueError("max_relative_loss_increase must be non-negative")

        with torch.no_grad():
            _, _, _, contributions = self.forward_with_details(x)
            significance = self.contribution_significance(contributions)
            active_indices = self.active_mask.nonzero(as_tuple=True)[0].tolist()
            initial_prediction = self(x)
            initial_loss = torch.mean((initial_prediction - target) ** 2)
            allowed_loss = initial_loss * (1.0 + max_relative_loss_increase) + 1e-12

            disconnected = []
            candidates = sorted(
                zip(active_indices, significance.tolist()), key=lambda item: item[1]
            )
            for neuron_index, score in candidates:
                active_count = int(self.active_mask.sum().item())
                if score < self.prune_threshold and active_count > 1:
                    self.active_mask[neuron_index] = False
                    candidate_prediction = self(x)
                    candidate_loss = torch.mean((candidate_prediction - target) ** 2)
                    if candidate_loss <= allowed_loss:
                        disconnected.append(neuron_index)
                        for parameter in self.significance_gates[neuron_index].parameters():
                            parameter.zero_()
                    else:
                        self.active_mask[neuron_index] = True
        return disconnected


class AdaptiveNeuronLayer(nn.Module):
    """A layer of independent adaptive neurons sharing the same input tensor."""

    def __init__(self, input_dim: int, width: int, activation: str = "tanh"):
        super().__init__()
        if width < 1:
            raise ValueError("width must be at least 1")
        self.neurons = nn.ModuleList(
            [
                AdaptiveLogicalNeuron(input_dim=input_dim, activation=activation)
                for _ in range(width)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([neuron(x) for neuron in self.neurons], dim=1)


class StackedAdaptiveNetwork(nn.Module):
    """A two-layer adaptive network with independent neurons within each layer."""

    def __init__(self, input_dim: int, hidden_width: int):
        super().__init__()
        self.hidden = AdaptiveNeuronLayer(
            input_dim=input_dim,
            width=hidden_width,
            activation="tanh",
        )
        self.output = AdaptiveLogicalNeuron(
            input_dim=hidden_width,
            activation="identity",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.hidden(x))


class AdaptiveClassifier(nn.Module):
    """Independent adaptive-logical-neuron logits, one for each class."""

    def __init__(self, input_dim: int, class_count: int):
        super().__init__()
        if class_count < 2:
            raise ValueError("class_count must be at least 2")
        self.neurons = nn.ModuleList(
            [AdaptiveLogicalNeuron(input_dim=input_dim) for _ in range(class_count)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([neuron(x) for neuron in self.neurons], dim=1)
