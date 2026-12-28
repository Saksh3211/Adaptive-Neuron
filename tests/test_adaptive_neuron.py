import csv
import tempfile
from pathlib import Path

import torch

from experiments.ai_task_benchmark import load_digit_data, make_sequence_data
from adaptive_neuron import (
    AdaptiveClassifier,
    AdaptiveLogicalNeuron,
    StackedAdaptiveNetwork,
    WideAdaptiveNetwork,
)
from learning_rate_policy import select_learning_rate
from experiments.learning_rate_study import evaluate_regression_mse, objective
from experiment_utils import matched_mlp_width, parameter_count, write_csv


def test_shared_experiment_helpers() -> None:
    assert parameter_count(torch.nn.Linear(2, 1)) == 3
    assert matched_mlp_width(input_dim=64, output_dim=10, target_parameter_count=385) == 5
    assert matched_mlp_width(input_dim=2, output_dim=1, target_parameter_count=17) == 4

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "metrics.csv"
        write_csv(path, [{"epoch": 1, "loss": 0.5}])
        with path.open(newline="", encoding="utf-8") as csv_file:
            assert list(csv.DictReader(csv_file)) == [{"epoch": "1", "loss": "0.5"}]


def test_learning_rate_policy_uses_previous_loss_and_constant_c() -> None:
    assert select_learning_rate("constant", 0.003, float("nan")) == 0.003
    assert select_learning_rate("loss_over_4", 0.01, 2.0) == 0.5
    assert select_learning_rate("loss_over_4", 0.01, -2.0) == 0.5
    assert select_learning_rate("loss_over_4", 0.01, 0.0) == 0.0


def test_loss_based_learning_rate_rejects_non_finite_loss() -> None:
    try:
        select_learning_rate("loss_over_4", 0.01, float("inf"))
    except FloatingPointError:
        return
    raise AssertionError("non-finite loss must be reported")


def test_reported_regression_mse_excludes_sparsity_penalty() -> None:
    model = WideAdaptiveNetwork(input_dim=1, width=2)
    with torch.no_grad():
        for neuron in model.neurons:
            neuron.linear_bias.fill_(1.0)
    inputs = torch.tensor([[0.0], [1.0]])
    labels = torch.zeros(2)

    mse = evaluate_regression_mse(model, inputs, labels)
    regularized_objective = objective(
        model,
        inputs,
        labels,
        task_kind="regression",
        sparsity_weight=1.0,
    )

    assert torch.isclose(torch.tensor(mse), torch.mean(model(inputs).square()))
    assert regularized_objective.item() > mse


def test_forward_has_expected_shapes() -> None:
    neuron = AdaptiveLogicalNeuron(input_dim=2)
    x = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])

    output, gates, branches = neuron.forward_with_details(x)

    assert output.shape == (2,)
    assert gates.shape == (2, 3)
    assert branches.shape == (2, 3)
    assert torch.allclose(gates.sum(dim=1), torch.ones(2), atol=1e-6)


def test_quadratic_branch_is_symmetric() -> None:
    neuron = AdaptiveLogicalNeuron(input_dim=2)
    x = torch.tensor([[1.0, 2.0]])
    original_p = neuron.quadratic_matrix.detach().clone()

    _, _, branches = neuron.forward_with_details(x)
    symmetric_p = 0.5 * (original_p + original_p.t())
    expected = torch.einsum("bi,ij,bj->b", x, symmetric_p, x) + neuron.quadratic_bias

    assert torch.allclose(branches[:, 1], expected, atol=1e-6)


def test_autograd_gradients_match_finite_differences() -> None:
    torch.manual_seed(3)
    neuron = AdaptiveLogicalNeuron(input_dim=2)
    x = torch.tensor([[0.3, -0.7], [-0.2, 0.4]])

    for name, parameter in neuron.named_parameters():
        original = parameter.detach().clone()
        neuron.zero_grad(set_to_none=True)
        loss = neuron(x).sum()
        loss.backward()
        analytical = parameter.grad.detach().clone()

        flat_analytical = analytical.flatten()
        epsilon = 1e-4
        for index in range(parameter.numel()):
            plus = original.clone().flatten()
            minus = original.clone().flatten()
            plus[index] += epsilon
            minus[index] -= epsilon

            parameter.data.copy_(plus.reshape_as(parameter))
            loss_plus = neuron(x).sum().item()

            parameter.data.copy_(minus.reshape_as(parameter))
            loss_minus = neuron(x).sum().item()

            numerical = (loss_plus - loss_minus) / (2 * epsilon)
            difference = abs(flat_analytical[index].item() - numerical)
            scale = max(1.0, abs(flat_analytical[index].item()), abs(numerical))
            assert difference / scale < 5e-3, (
                f"gradient mismatch for {name} at index {index}: "
                f"analytical={flat_analytical[index].item()}, numerical={numerical}"
            )

        parameter.data.copy_(original)


def test_wide_network_has_isolated_neurons_and_prunes() -> None:
    torch.manual_seed(9)
    model = WideAdaptiveNetwork(input_dim=2, width=4, prune_threshold=0.51)
    x = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])

    output, weights, _, contributions = model.forward_with_details(x)
    assert output.shape == (2,)
    assert weights.shape == (2, 4)
    assert contributions.shape == (2, 4)

    with torch.no_grad():
        for index, neuron in enumerate(model.neurons):
            neuron.linear_weights.zero_()
            neuron.linear_bias.fill_(1.0 if index == 3 else 0.0)
            neuron.quadratic_matrix.zero_()
            neuron.tanh_weights.zero_()
        for gate in model.significance_gates:
            gate.weight.zero_()
            gate.bias.zero_()

    disconnected = model.prune(x, torch.full((2,), 0.5))
    assert disconnected == [0, 1, 2]
    assert int(model.active_mask.sum().item()) == 1

    output_after_pruning, weights_after_pruning, branches_after_pruning, contributions_after_pruning = (
        model.forward_with_details(x)
    )
    assert output_after_pruning.shape == (2,)
    assert weights_after_pruning.shape == (2, 1)
    assert branches_after_pruning.shape == (2, 1, 3)
    assert contributions_after_pruning.shape == (2, 1)


def test_significance_penalty_has_gate_gradients() -> None:
    model = WideAdaptiveNetwork(input_dim=2, width=3)
    x = torch.tensor([[0.3, -0.7], [0.2, 0.4]])

    _, _, _, contributions = model.forward_with_details(x)
    model.significance_penalty(contributions).backward()

    assert all(gate.bias.grad is not None for gate in model.significance_gates)
    assert any(gate.bias.grad.abs().sum().item() > 0 for gate in model.significance_gates)


def test_stacked_adaptive_network_supports_single_example() -> None:
    model = StackedAdaptiveNetwork(input_dim=2, hidden_width=4)
    output = model(torch.tensor([[0.3, -0.7]]))

    assert output.shape == (1,)
    assert sum(parameter.numel() for parameter in model.parameters()) == 122


def test_adaptive_classifier_returns_logits_for_single_example() -> None:
    model = AdaptiveClassifier(input_dim=4, class_count=3)
    logits = model(torch.tensor([[0.1, 0.4, 0.8, 0.2]]))

    assert logits.shape == (1, 3)


def test_synthetic_next_token_data_obeys_its_rule() -> None:
    inputs, targets = make_sequence_data(sequence_count=8, sequence_length=12, seed=5)
    contexts = inputs.reshape(-1, 2, 4).argmax(dim=2)

    expected = (contexts[:, 0] + contexts[:, 1]) % 4
    assert inputs.shape == (80, 8)
    assert targets.shape == (80,)
    assert torch.equal(targets, expected)


def test_digit_splits_have_valid_shapes_and_scaled_pixels() -> None:
    data = load_digit_data(seed=7)
    total_examples = 0
    for inputs, labels in data.values():
        assert inputs.ndim == 2
        assert inputs.shape[1] == 64
        assert labels.shape == (len(inputs),)
        assert inputs.min().item() >= 0.0
        assert inputs.max().item() <= 1.0
        total_examples += len(inputs)
    assert total_examples == 1797


if __name__ == "__main__":
    test_shared_experiment_helpers()
    test_learning_rate_policy_uses_previous_loss_and_constant_c()
    test_loss_based_learning_rate_rejects_non_finite_loss()
    test_reported_regression_mse_excludes_sparsity_penalty()
    test_forward_has_expected_shapes()
    test_quadratic_branch_is_symmetric()
    test_autograd_gradients_match_finite_differences()
    test_wide_network_has_isolated_neurons_and_prunes()
    test_significance_penalty_has_gate_gradients()
    test_stacked_adaptive_network_supports_single_example()
    test_adaptive_classifier_returns_logits_for_single_example()
    test_synthetic_next_token_data_obeys_its_rule()
    test_digit_splits_have_valid_shapes_and_scaled_pixels()
    print("All adaptive-neuron checks passed.")
