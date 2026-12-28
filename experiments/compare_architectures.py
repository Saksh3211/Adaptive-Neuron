import argparse
import json
import os
import platform
import random
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib
import matplotlib.pyplot as plt
import torch
from torch import nn

from adaptive_neuron import StackedAdaptiveNetwork, WideAdaptiveNetwork
from experiment_utils import matched_mlp_width, parameter_count, write_csv


class ConventionalMLP(nn.Module):
    """A standard one-hidden-layer tanh MLP used as the comparison baseline."""

    def __init__(self, input_dim: int, hidden_width: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_width),
            nn.Tanh(),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


TASKS: dict[str, tuple[str, int, Callable[[torch.Tensor], torch.Tensor]]] = {
    "square_1d": (
        "x^2",
        1,
        lambda x: x[:, 0].square(),
    ),
    "product_sine": (
        "x*y + sin(x)",
        2,
        lambda x: x[:, 0] * x[:, 1] + torch.sin(x[:, 0]),
    ),
    "sine_product_square": (
        "sin(x*y) + y^2",
        2,
        lambda x: torch.sin(x[:, 0] * x[:, 1]) + x[:, 1].square(),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare MLP and adaptive-neuron architectures on synthetic functions."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 31])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--wide-width", type=int, default=12)
    parser.add_argument("--deep-width", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--sparsity-weight", type=float, default=0.002)
    parser.add_argument("--prune-threshold", type=float, default=0.05)
    parser.add_argument("--prune-loss-tolerance", type=float, default=0.05)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if (
        not args.seeds
        or args.epochs < 1
        or args.samples < 2
        or args.batch_size < 1
        or args.wide_width < 1
        or args.deep_width < 1
    ):
        parser.error("seeds, epochs, samples, batch-size, and widths must be positive")
    if args.prune_loss_tolerance < 0:
        parser.error("prune-loss-tolerance must be non-negative")
    return args


def make_data(
    sample_count: int,
    input_dim: int,
    target: Callable[[torch.Tensor], torch.Tensor],
    seed: int,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    generator = torch.Generator().manual_seed(seed + 10_000)

    def sample(count: int, low: float, high: float) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.rand(count, input_dim, generator=generator) * (high - low) + low
        outputs = target(inputs)
        return inputs.to(device), outputs.to(device)

    evaluation_size = max(512, sample_count // 4)
    return (
        sample(sample_count, -2.0, 2.0),
        sample(evaluation_size, -2.0, 2.0),
        sample(evaluation_size, -2.0, 2.0),
        sample(evaluation_size, -3.0, 3.0),
    )


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        loss = torch.mean((model(x) - y) ** 2).item()
    model.train()
    return loss


def train_model(
    model: nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    sparsity_weight: float,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    shuffle_generator = torch.Generator(device=train_x.device).manual_seed(seed + 20_000)
    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(
            len(train_x),
            generator=shuffle_generator,
            device=train_x.device,
        )
        for indices in permutation.split(batch_size):
            batch_x = train_x[indices]
            batch_y = train_y[indices]
            optimizer.zero_grad(set_to_none=True)
            if isinstance(model, WideAdaptiveNetwork):
                prediction, _, _, contributions = model.forward_with_details(batch_x)
                loss = torch.mean((prediction - batch_y) ** 2)
                loss = loss + sparsity_weight * model.significance_penalty(contributions)
            else:
                loss = torch.mean((model(batch_x) - batch_y) ** 2)
            loss.backward()
            optimizer.step()


def aggregate(records: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for record in records:
        key = (str(record["task"]), str(record["model"]))
        grouped.setdefault(key, []).append(record)

    output = []
    metric_names = (
        "train_mse",
        "validation_mse",
        "test_mse",
        "extrapolation_mse",
        "parameter_count",
        "active_neurons",
        "elapsed_seconds",
    )
    for (task, model), group in sorted(grouped.items()):
        summary: dict[str, object] = {
            "task": task,
            "model": model,
            "runs": len(group),
        }
        for metric in metric_names:
            values = [
                float(record[metric])
                for record in group
                if record[metric] is not None
            ]
            summary[f"{metric}_mean"] = statistics.mean(values) if values else None
            summary[f"{metric}_std"] = (
                statistics.stdev(values) if len(values) > 1 else (0.0 if values else None)
            )
        output.append(summary)
    return output


def plot_comparison(
    aggregates: list[dict[str, object]],
    task_names: list[str],
    model_names: list[str],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    positions = list(range(len(task_names)))
    bar_width = 0.8 / len(model_names)
    metrics = (
        ("test_mse", "Held-out test MSE"),
        ("extrapolation_mse", "Extrapolation MSE"),
    )
    colors = plt.get_cmap("tab10")

    for axis, (metric, title) in zip(axes, metrics):
        for model_index, model_name in enumerate(model_names):
            means = []
            deviations = []
            for task in task_names:
                row = next(
                    item
                    for item in aggregates
                    if item["task"] == task and item["model"] == model_name
                )
                means.append(float(row[f"{metric}_mean"]))
                deviations.append(float(row[f"{metric}_std"]))
            offsets = [
                position + (model_index - (len(model_names) - 1) / 2) * bar_width
                for position in positions
            ]
            axis.bar(
                offsets,
                means,
                width=bar_width,
                yerr=deviations,
                capsize=3,
                label=model_name,
                color=colors(model_index),
            )
        axis.set_title(title)
        axis.set_ylabel("MSE (log scale)")
        axis.set_yscale("log")
        axis.set_xticks(positions, task_names, rotation=15)
        axis.grid(True, axis="y", alpha=0.3)
        axis.legend()

    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    random.seed(args.seeds[0])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = args.output_dir / datetime.now().strftime("comparison_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)

    config = {
        "experiment": "parameter-matched synthetic function comparison",
        "seeds": args.seeds,
        "epochs": args.epochs,
        "training_samples_per_task": args.samples,
        "batch_size": args.batch_size,
        "wide_width": args.wide_width,
        "deep_hidden_width": args.deep_width,
        "learning_rate": args.learning_rate,
        "sparsity_weight": args.sparsity_weight,
        "prune_threshold": args.prune_threshold,
        "prune_loss_tolerance": args.prune_loss_tolerance,
        "device": str(device),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "matplotlib_version": matplotlib.__version__,
        "logical_cpu_count": os.cpu_count(),
        "pytorch_cpu_threads": torch.get_num_threads(),
        "training_and_validation_domain": [-2.0, 2.0],
        "held_out_test_domain": [-2.0, 2.0],
        "extrapolation_domain": [-3.0, 3.0],
        "models": [
            "parallel adaptive neuron bank",
            "MLP parameter-matched to the parallel bank",
            "two-layer stacked adaptive neuron network",
            "MLP parameter-matched to the stacked network",
        ],
        "note": "Exploratory synthetic-data comparison; not evidence of general superiority.",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    records: list[dict[str, object]] = []
    started = time.perf_counter()
    for task_name, (display_name, input_dim, target_fn) in TASKS.items():
        for seed in args.seeds:
            (train_data, validation_data, test_data, extrapolation_data) = make_data(
                args.samples,
                input_dim,
                target_fn,
                seed,
                device,
            )
            train_x, train_y = train_data
            validation_x, validation_y = validation_data
            test_x, test_y = test_data
            extrapolation_x, extrapolation_y = extrapolation_data

            torch.manual_seed(seed)
            wide_model = WideAdaptiveNetwork(
                input_dim=input_dim,
                width=args.wide_width,
                prune_threshold=args.prune_threshold,
            ).to(device)
            torch.manual_seed(seed)
            deep_model = StackedAdaptiveNetwork(
                input_dim=input_dim,
                hidden_width=args.deep_width,
            ).to(device)

            wide_parameters = parameter_count(wide_model)
            deep_parameters = parameter_count(deep_model)
            for model_name, matched_mlp_name, adaptive_model, target_parameters in (
                (
                    "parallel_adaptive",
                    "mlp_for_parallel",
                    wide_model,
                    wide_parameters,
                ),
                (
                    "stacked_adaptive",
                    "mlp_for_stacked",
                    deep_model,
                    deep_parameters,
                ),
            ):
                mlp_width = matched_mlp_width(input_dim, 1, target_parameters)
                for current_name in (model_name, matched_mlp_name):
                    torch.manual_seed(seed)
                    if current_name == model_name:
                        model = adaptive_model
                    else:
                        model = ConventionalMLP(input_dim, mlp_width).to(device)
                    run_start = time.perf_counter()
                    train_model(
                        model=model,
                        train_x=train_x,
                        train_y=train_y,
                        seed=seed,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        learning_rate=args.learning_rate,
                        sparsity_weight=args.sparsity_weight,
                    )

                    validation_before_pruning = evaluate(model, validation_x, validation_y)
                    active_before_pruning = (
                        int(model.active_mask.sum().item())
                        if isinstance(model, WideAdaptiveNetwork)
                        else None
                    )
                    if isinstance(model, WideAdaptiveNetwork):
                        model.prune(
                            validation_x,
                            validation_y,
                            max_relative_loss_increase=args.prune_loss_tolerance,
                        )
                    train_mse = evaluate(model, train_x, train_y)
                    validation_mse = evaluate(model, validation_x, validation_y)
                    test_mse = evaluate(model, test_x, test_y)
                    extrapolation_mse = evaluate(model, extrapolation_x, extrapolation_y)
                    active_after_pruning = (
                        int(model.active_mask.sum().item())
                        if isinstance(model, WideAdaptiveNetwork)
                        else None
                    )
                    elapsed = time.perf_counter() - run_start
                    record: dict[str, object] = {
                        "task": task_name,
                        "target_function": display_name,
                        "seed": seed,
                        "model": current_name,
                        "input_dim": input_dim,
                        "parameter_count": parameter_count(model),
                        "matched_target_parameter_count": target_parameters,
                        "parameter_difference": parameter_count(model) - target_parameters,
                        "matched_mlp_width": mlp_width,
                        "epochs": args.epochs,
                        "training_samples": args.samples,
                        "batch_size": args.batch_size,
                        "train_mse": train_mse,
                        "validation_mse_before_pruning": validation_before_pruning,
                        "validation_mse": validation_mse,
                        "test_mse": test_mse,
                        "extrapolation_mse": extrapolation_mse,
                        "active_neurons_before_pruning": active_before_pruning,
                        "active_neurons": active_after_pruning,
                        "elapsed_seconds": elapsed,
                    }
                    records.append(record)
                    print(
                        f"{task_name:22s} seed={seed:3d} model={current_name:17s} "
                        f"params={record['parameter_count']:4d} "
                        f"test={test_mse:.6g} extrap={extrapolation_mse:.6g} "
                        f"seconds={elapsed:.1f}"
                    )

    aggregates = aggregate(records)
    write_csv(run_dir / "per_run.csv", records)
    write_csv(run_dir / "aggregate.csv", aggregates)
    plot_comparison(
        aggregates,
        list(TASKS),
        [
            "parallel_adaptive",
            "mlp_for_parallel",
            "stacked_adaptive",
            "mlp_for_stacked",
        ],
        run_dir / "comparison.png",
    )
    summary = {
        **config,
        "run_count": len(records),
        "elapsed_seconds": time.perf_counter() - started,
        "results_note": (
            "Means and standard deviations are reported over the configured seeds. "
            "Test and extrapolation samples are not used in training or pruning."
        ),
        "aggregate_csv": "aggregate.csv",
        "per_run_csv": "per_run.csv",
        "comparison_plot": "comparison.png",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved comparison outputs to: {run_dir.resolve()}")


if __name__ == "__main__":
    main()
