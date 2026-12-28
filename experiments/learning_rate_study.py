import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

from adaptive_neuron import (
    AdaptiveClassifier,
    AdaptiveLogicalNeuron,
    StackedAdaptiveNetwork,
    WideAdaptiveNetwork,
)
from experiments.ai_task_benchmark import (
    ConventionalClassifier,
    load_digit_data,
    load_sequence_data,
)
from experiments.compare_architectures import (
    ConventionalMLP,
    TASKS,
    make_data,
)
from experiment_utils import matched_mlp_width, parameter_count, write_csv
from learning_rate_policy import LearningRateMode, select_learning_rate


POLICIES: tuple[LearningRateMode, ...] = ("constant", "loss_over_4")
STUDY_TASK_NAMES = (
    "square_1d",
    "product_sine",
    "digits_8x8",
    "synthetic_next_token",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare constant and previous-epoch |training loss / 4| "
            "learning rates across basic, current, and advanced models."
        )
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 31])
    parser.add_argument("--reg-epochs", type=int, default=80)
    parser.add_argument("--ai-epochs", type=int, default=30)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--wide-width", type=int, default=12)
    parser.add_argument("--stacked-width", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--live-plot",
        action="store_true",
        help="Show live training/validation loss and learning-rate curves.",
    )
    args = parser.parse_args()
    if (
        not args.seeds
        or args.reg_epochs < 1
        or args.ai_epochs < 1
        or args.samples < 2
        or args.batch_size < 1
        or args.wide_width < 1
        or args.stacked_width < 1
    ):
        parser.error("seeds, epochs, samples, batch-size, and widths must be positive")
    return args


class LiveTrainingMonitor:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.figure: plt.Figure | None = None
        self.axes: dict[str, tuple[plt.Axes, plt.Axes]] = {}
        self.series: dict[
            tuple[str, str, LearningRateMode, int],
            tuple[matplotlib.lines.Line2D, matplotlib.lines.Line2D],
        ] = {}
        self.model_colors: dict[str, object] = {}
        self.legend_entries: set[tuple[str, str, LearningRateMode]] = set()

        if enabled:
            self.figure, axes = plt.subplots(
                len(STUDY_TASK_NAMES),
                2,
                figsize=(16, 17),
                layout="constrained",
            )
            for row, task_name in enumerate(STUDY_TASK_NAMES):
                epoch_axis, compute_axis = axes[row]
                epoch_axis.set_title(f"{task_name}: validation loss vs epoch")
                epoch_axis.set_xlabel("Epoch")
                epoch_axis.set_ylabel("Validation objective")
                epoch_axis.set_yscale("log")
                epoch_axis.grid(True, alpha=0.3)
                compute_axis.set_title(f"{task_name}: validation loss vs compute")
                compute_axis.set_xlabel("Elapsed training/evaluation seconds")
                compute_axis.set_ylabel("Validation objective")
                compute_axis.set_xscale("symlog", linthresh=1e-3)
                compute_axis.set_yscale("log")
                compute_axis.grid(True, alpha=0.3)
                self.axes[task_name] = (epoch_axis, compute_axis)
            plt.ion()
            self.figure.show()

    def start_run(
        self,
        task_name: str,
        model_name: str,
        policy: LearningRateMode,
        seed: int,
    ) -> None:
        if not self.enabled:
            return
        if self.figure is None or task_name not in self.axes:
            raise ValueError(f"Unknown live-monitor task: {task_name}")
        epoch_axis, compute_axis = self.axes[task_name]
        color = self.model_colors.get(model_name)
        if color is None:
            color = plt.get_cmap("tab10")(len(self.model_colors) % 10)
            self.model_colors[model_name] = color
        legend_key = (task_name, model_name, policy)
        label = (
            f"{model_name} / {policy}"
            if legend_key not in self.legend_entries
            else "_nolegend_"
        )
        linestyle = "-" if policy == "constant" else "--"
        alpha = 1.0 if seed == 7 else 0.35
        epoch_line = epoch_axis.plot(
            [],
            [],
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            label=label,
        )[0]
        compute_line = compute_axis.plot(
            [],
            [],
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            label=label,
        )[0]
        self.legend_entries.add(legend_key)
        epoch_axis.legend(fontsize=7)
        compute_axis.legend(fontsize=7)
        self.series[(task_name, model_name, policy, seed)] = (
            epoch_line,
            compute_line,
        )
        self.figure.suptitle(
            f"Live comparison — {task_name} / {model_name} / "
            f"seed {seed} / {policy}"
        )
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()

    def update(
        self,
        task_name: str,
        model_name: str,
        policy: LearningRateMode,
        seed: int,
        epoch: int,
        validation_loss: float,
        elapsed_seconds: float,
    ) -> None:
        if not self.enabled:
            return
        if task_name not in self.axes or self.figure is None:
            raise ValueError(f"Unknown live-monitor task: {task_name}")
        lines = self.series.get((task_name, model_name, policy, seed))
        if lines is None:
            raise RuntimeError("Start the live series before updating it")
        epoch_line, compute_line = lines
        epoch_line.set_data(
            [*epoch_line.get_xdata(), epoch],
            [*epoch_line.get_ydata(), validation_loss],
        )
        compute_line.set_data(
            [*compute_line.get_xdata(), elapsed_seconds],
            [*compute_line.get_ydata(), validation_loss],
        )
        for axis in self.axes[task_name]:
            axis.relim()
            axis.autoscale_view()
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()
        plt.pause(0.001)

    def keep_window_open(self) -> None:
        if self.enabled:
            plt.ioff()
            plt.show()


def objective(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    task_kind: str,
    sparsity_weight: float,
) -> torch.Tensor:
    if task_kind == "regression":
        if isinstance(model, WideAdaptiveNetwork):
            prediction, _, _, contributions = model.forward_with_details(inputs)
            return F.mse_loss(prediction, labels) + (
                sparsity_weight * model.significance_penalty(contributions)
            )
        return F.mse_loss(model(inputs), labels)
    return F.cross_entropy(model(inputs), labels)


def evaluate(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    task_kind: str,
    sparsity_weight: float,
) -> tuple[float, float | None]:
    model.eval()
    with torch.no_grad():
        loss = objective(model, inputs, labels, task_kind, sparsity_weight)
        loss_value = float(loss.item())
        accuracy = None
        if task_kind == "classification":
            accuracy = float((model(inputs).argmax(dim=1) == labels).float().mean().item())
    model.train()
    return loss_value, accuracy


def evaluate_regression_mse(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    model.eval()
    with torch.no_grad():
        mse = float(F.mse_loss(model(inputs), labels).item())
    model.train()
    return mse


def parameter_is_finite(model: nn.Module) -> bool:
    return all(
        bool(torch.isfinite(parameter).all().item())
        for parameter in model.parameters()
    )


def train_one(
    model: nn.Module,
    train_data: tuple[torch.Tensor, torch.Tensor],
    validation_data: tuple[torch.Tensor, torch.Tensor],
    task_kind: str,
    task_name: str,
    model_name: str,
    seed: int,
    epochs: int,
    batch_size: int,
    policy: LearningRateMode,
    constant_rate: float,
    monitor: LiveTrainingMonitor,
    progress_label: str,
    sparsity_weight: float = 0.0,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    train_x, train_y = train_data
    validation_x, validation_y = validation_data
    compute_elapsed_seconds = 0.0
    optimizer = torch.optim.Adam(model.parameters(), lr=constant_rate)
    shuffle_generator = torch.Generator(device=train_x.device).manual_seed(seed + 60_000)
    initial_evaluation_started = time.perf_counter()
    previous_loss, _ = evaluate(
        model, train_x, train_y, task_kind, sparsity_weight
    )
    compute_elapsed_seconds += time.perf_counter() - initial_evaluation_started
    history: list[dict[str, object]] = []
    status = "completed"
    first_rate: float | None = None
    final_rate: float | None = None
    monitor.start_run(task_name, model_name, policy, seed)

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        if not math.isfinite(previous_loss):
            status = "diverged_non_finite_loss"
            break
        learning_rate = select_learning_rate(policy, constant_rate, previous_loss)
        if first_rate is None:
            first_rate = learning_rate
        final_rate = learning_rate
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate

        permutation = torch.randperm(
            len(train_x),
            generator=shuffle_generator,
            device=train_x.device,
        )
        model.train()
        for indices in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(
                model,
                train_x[indices],
                train_y[indices],
                task_kind,
                sparsity_weight,
            )
            if not bool(torch.isfinite(loss).item()):
                status = "diverged_non_finite_loss"
                break
            loss.backward()
            optimizer.step()
        if status != "completed":
            compute_elapsed_seconds += time.perf_counter() - epoch_started
            history.append(
                {
                    "epoch": epoch,
                    "learning_rate": learning_rate,
                    "train_loss": None,
                    "validation_loss": None,
                    "train_accuracy": None,
                    "validation_accuracy": None,
                    "elapsed_seconds": compute_elapsed_seconds,
                }
            )
            break

        if not parameter_is_finite(model):
            status = "diverged_non_finite_parameters"
            compute_elapsed_seconds += time.perf_counter() - epoch_started
            history.append(
                {
                    "epoch": epoch,
                    "learning_rate": learning_rate,
                    "train_loss": None,
                    "validation_loss": None,
                    "train_accuracy": None,
                    "validation_accuracy": None,
                    "elapsed_seconds": compute_elapsed_seconds,
                }
            )
            break

        train_loss, train_accuracy = evaluate(
            model, train_x, train_y, task_kind, sparsity_weight
        )
        validation_loss, validation_accuracy = evaluate(
            model,
            validation_x,
            validation_y,
            task_kind,
            sparsity_weight,
        )
        compute_elapsed_seconds += time.perf_counter() - epoch_started
        history.append(
            {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "train_accuracy": train_accuracy,
                "validation_accuracy": validation_accuracy,
                "elapsed_seconds": compute_elapsed_seconds,
            }
        )
        if not math.isfinite(train_loss) or not math.isfinite(validation_loss):
            status = "diverged_non_finite_loss"
            break
        monitor.update(
            task_name,
            model_name,
            policy,
            seed,
            epoch,
            validation_loss,
            compute_elapsed_seconds,
        )
        accuracy_text = (
            f" train_accuracy={train_accuracy:.4f}"
            if train_accuracy is not None
            else ""
        )
        print(
            f"{progress_label} epoch={epoch}/{epochs} lr={learning_rate:.6g} "
            f"train_loss={train_loss:.6g} validation_loss={validation_loss:.6g}"
            f" compute_seconds={compute_elapsed_seconds:.2f}"
            f"{accuracy_text}",
            flush=True,
        )
        previous_loss = train_loss

    print()
    return history, {
        "status": status,
        "initial_learning_rate": first_rate,
        "final_learning_rate": final_rate,
        "elapsed_seconds": compute_elapsed_seconds,
    }


def regression_cases(
    task_name: str,
    input_dim: int,
    wide_width: int,
    stacked_width: int,
    seed: int,
) -> list[tuple[str, Callable[[], nn.Module], int, float]]:
    torch.manual_seed(seed)
    if task_name == "square_1d":
        adaptive = AdaptiveLogicalNeuron(input_dim=input_dim)
        width = matched_mlp_width(
            input_dim,
            1,
            parameter_count(adaptive),
        )
        return [
            (
                "basic_adaptive",
                lambda: AdaptiveLogicalNeuron(input_dim=input_dim),
                parameter_count(adaptive),
                0.0,
            ),
            (
                "basic_matched_mlp",
                lambda: ConventionalMLP(input_dim=input_dim, hidden_width=width),
                parameter_count(
                    ConventionalMLP(input_dim=input_dim, hidden_width=width)
                ),
                0.0,
            ),
        ]

    if task_name != "product_sine":
        raise ValueError(f"Unsupported regression-study task: {task_name}")

    wide = WideAdaptiveNetwork(input_dim=input_dim, width=wide_width)
    stacked = StackedAdaptiveNetwork(input_dim=input_dim, hidden_width=stacked_width)
    wide_width_mlp = matched_mlp_width(input_dim, 1, parameter_count(wide))
    stacked_width_mlp = matched_mlp_width(input_dim, 1, parameter_count(stacked))
    return [
        (
            "current_parallel_adaptive",
            lambda: WideAdaptiveNetwork(input_dim=input_dim, width=wide_width),
            parameter_count(wide),
            0.002,
        ),
        (
            "current_parallel_matched_mlp",
            lambda: ConventionalMLP(input_dim=input_dim, hidden_width=wide_width_mlp),
            parameter_count(
                ConventionalMLP(input_dim=input_dim, hidden_width=wide_width_mlp)
            ),
            0.0,
        ),
        (
            "current_stacked_adaptive",
            lambda: StackedAdaptiveNetwork(
                input_dim=input_dim, hidden_width=stacked_width
            ),
            parameter_count(stacked),
            0.0,
        ),
        (
            "current_stacked_matched_mlp",
            lambda: ConventionalMLP(
                input_dim=input_dim, hidden_width=stacked_width_mlp
            ),
            parameter_count(
                ConventionalMLP(input_dim=input_dim, hidden_width=stacked_width_mlp)
            ),
            0.0,
        ),
    ]


def classification_cases(
    task_name: str,
    input_dim: int,
    class_count: int,
    seed: int,
) -> list[tuple[str, Callable[[], nn.Module], int, float]]:
    torch.manual_seed(seed)
    adaptive = AdaptiveClassifier(input_dim=input_dim, class_count=class_count)
    width = matched_mlp_width(
        input_dim,
        class_count,
        parameter_count(adaptive),
    )
    matched_mlp = ConventionalClassifier(
        input_dim=input_dim,
        hidden_width=width,
        class_count=class_count,
    )
    return [
        (
            f"advanced_{task_name}_adaptive",
            lambda: AdaptiveClassifier(input_dim=input_dim, class_count=class_count),
            parameter_count(adaptive),
            0.0,
        ),
        (
            f"advanced_{task_name}_matched_mlp",
            lambda: ConventionalClassifier(
                input_dim=input_dim,
                hidden_width=width,
                class_count=class_count,
            ),
            parameter_count(matched_mlp),
            0.0,
        ),
    ]


def run_task(
    *,
    level: str,
    task_name: str,
    task_kind: str,
    data_by_seed: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]],
    cases_by_seed: dict[
        int, list[tuple[str, Callable[[], nn.Module], int, float]]
    ],
    seeds: list[int],
    epochs: int,
    batch_size: int,
    constant_rate: float,
    monitor: LiveTrainingMonitor,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    records: list[dict[str, object]] = []
    histories: list[dict[str, object]] = []

    for seed in seeds:
        data = data_by_seed[seed]
        for model_name, model_factory, parameter_count, sparsity_weight in cases_by_seed[
            seed
        ]:
            for policy in POLICIES:
                torch.manual_seed(seed)
                model = model_factory()
                history, training_summary = train_one(
                    model=model,
                    train_data=data["train"],
                    validation_data=data["validation"],
                    task_kind=task_kind,
                    task_name=task_name,
                    model_name=model_name,
                    seed=seed,
                    epochs=epochs,
                    batch_size=batch_size,
                    policy=policy,
                    constant_rate=constant_rate,
                    monitor=monitor,
                    progress_label=(
                        f"{level}/{task_name}/{model_name} "
                        f"seed={seed} policy={policy}"
                    ),
                    sparsity_weight=sparsity_weight,
                )
                status = str(training_summary["status"])
                record: dict[str, object] = {
                    "level": level,
                    "task": task_name,
                    "model": model_name,
                    "seed": seed,
                    "learning_rate_policy": policy,
                    "constant_rate_c": constant_rate,
                    "initial_learning_rate": training_summary[
                        "initial_learning_rate"
                    ],
                    "final_learning_rate": training_summary["final_learning_rate"],
                    "status": status,
                    "epochs_completed": sum(
                        row["train_loss"] is not None for row in history
                    ),
                    "parameter_count": parameter_count,
                    "active_neurons": (
                        int(model.active_mask.sum().item())
                        if isinstance(model, WideAdaptiveNetwork)
                        else None
                    ),
                    "elapsed_seconds": training_summary["elapsed_seconds"],
                    "train_loss": None,
                    "validation_loss": None,
                    "test_loss": None,
                    "test_metric": None,
                    "test_metric_name": (
                        "mse" if task_kind == "regression" else "accuracy"
                    ),
                    "extrapolation_mse": None,
                }
                if status == "completed":
                    if isinstance(model, WideAdaptiveNetwork):
                        model.prune(
                            *data["validation"],
                            max_relative_loss_increase=0.05,
                        )
                        record["active_neurons"] = int(model.active_mask.sum().item())
                    train_loss, _ = evaluate(
                        model,
                        *data["train"],
                        task_kind,
                        sparsity_weight,
                    )
                    validation_loss, _ = evaluate(
                        model,
                        *data["validation"],
                        task_kind,
                        sparsity_weight,
                    )
                    test_objective, test_accuracy = evaluate(
                        model,
                        *data["test"],
                        task_kind,
                        sparsity_weight,
                    )
                    record["train_loss"] = train_loss
                    record["validation_loss"] = validation_loss
                    if task_kind == "regression":
                        test_mse = evaluate_regression_mse(
                            model, *data["test"]
                        )
                        record["test_loss"] = test_mse
                        record["test_metric"] = test_mse
                    else:
                        record["test_loss"] = test_objective
                        record["test_metric"] = test_accuracy
                    if "extrapolation" in data:
                        record["extrapolation_mse"] = evaluate_regression_mse(
                            model, *data["extrapolation"]
                        )
                for row in history:
                    histories.append(
                        {
                            "level": level,
                            "task": task_name,
                            "model": model_name,
                            "seed": seed,
                            "learning_rate_policy": policy,
                            **row,
                        }
                    )
                records.append(record)
                print(
                    f"{level}/{task_name}/{model_name} seed={seed} "
                    f"policy={policy} status={status} "
                    f"test={record['test_metric']} "
                    f"initial_lr={record['initial_learning_rate']}"
                )
    return records, histories


def summarize(records: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[
        tuple[str, str, str, str], list[dict[str, object]]
    ] = defaultdict(list)
    for record in records:
        groups[
            (
                str(record["level"]),
                str(record["task"]),
                str(record["model"]),
                str(record["learning_rate_policy"]),
            )
        ].append(record)

    summaries: list[dict[str, object]] = []
    for (level, task, model, policy), group in sorted(groups.items()):
        summary: dict[str, object] = {
            "level": level,
            "task": task,
            "model": model,
            "learning_rate_policy": policy,
            "runs": len(group),
            "completed_runs": sum(row["status"] == "completed" for row in group),
            "diverged_runs": sum(
                str(row["status"]).startswith("diverged") for row in group
            ),
            "test_metric_name": group[0]["test_metric_name"],
        }
        for metric in (
            "test_metric",
            "test_loss",
            "extrapolation_mse",
            "elapsed_seconds",
        ):
            values = [
                float(row[metric])
                for row in group
                if row[metric] is not None and math.isfinite(float(row[metric]))
            ]
            summary[f"{metric}_mean"] = statistics.mean(values) if values else None
            summary[f"{metric}_std"] = (
                statistics.stdev(values)
                if len(values) > 1
                else (0.0 if values else None)
            )
        summaries.append(summary)
    return summaries


def plot_validation_curves(
    histories: list[dict[str, object]],
    task_names: list[str],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        len(task_names),
        2,
        figsize=(17, 4 * len(task_names)),
        layout="constrained",
        squeeze=False,
    )
    colors = plt.get_cmap("tab10")
    for row_index, task_name in enumerate(task_names):
        epoch_axis, compute_axis = axes[row_index]
        task_rows = [
            row
            for row in histories
            if row["task"] == task_name and row["validation_loss"] is not None
        ]
        groups: dict[
            tuple[str, str, int], list[dict[str, object]]
        ] = defaultdict(list)
        for row in task_rows:
            groups[
                (
                    str(row["model"]),
                    str(row["learning_rate_policy"]),
                    int(row["epoch"]),
                )
            ].append(row)
        model_names = sorted({key[0] for key in groups})
        model_colors = {
            name: colors(index % 10) for index, name in enumerate(model_names)
        }
        for model_name in model_names:
            for policy, linestyle in (("constant", "-"), ("loss_over_4", "--")):
                points = []
                for (name, row_policy, epoch), rows in groups.items():
                    if name != model_name or row_policy != policy:
                        continue
                    points.append(
                        (
                            epoch,
                            statistics.mean(
                                float(row["elapsed_seconds"]) for row in rows
                            ),
                            statistics.mean(
                                float(row["validation_loss"]) for row in rows
                            ),
                        )
                    )
                points.sort(key=lambda point: point[0])
                if points:
                    label = f"{model_name} / {policy}"
                    epoch_axis.plot(
                        [point[0] for point in points],
                        [point[2] for point in points],
                        linestyle=linestyle,
                        color=model_colors[model_name],
                        label=label,
                    )
                    compute_axis.plot(
                        [point[1] for point in points],
                        [point[2] for point in points],
                        linestyle=linestyle,
                        color=model_colors[model_name],
                        label=label,
                    )
        epoch_axis.set_title(f"{task_name}: validation objective vs epoch")
        epoch_axis.set_xlabel("Epoch")
        epoch_axis.set_ylabel("Validation objective")
        epoch_axis.set_yscale("log")
        epoch_axis.grid(True, alpha=0.3)
        epoch_axis.legend(fontsize=7)
        compute_axis.set_title(f"{task_name}: validation objective vs elapsed compute")
        compute_axis.set_xlabel("Elapsed training/evaluation seconds")
        compute_axis.set_ylabel("Validation objective")
        compute_axis.set_xscale("symlog", linthresh=1e-3)
        compute_axis.set_yscale("log")
        compute_axis.grid(True, alpha=0.3)
        compute_axis.legend(fontsize=7)
    figure.suptitle(
        "Live and final comparison: solid = constant c; dashed = |previous loss / 4|"
    )
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    random.seed(args.seeds[0])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")
    output_dir = args.output_dir / datetime.now().strftime(
        "learning_rate_study_%Y%m%d_%H%M%S"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    monitor = LiveTrainingMonitor(enabled=args.live_plot)

    run_records: list[dict[str, object]] = []
    all_histories: list[dict[str, object]] = []
    regression_task_names = ["square_1d", "product_sine"]
    for task_name in regression_task_names:
        _, input_dim, target = TASKS[task_name]
        data_by_seed = {
            seed: dict(
                zip(
                    ("train", "validation", "test", "extrapolation"),
                    make_data(args.samples, input_dim, target, seed, device),
                )
            )
            for seed in args.seeds
        }
        cases_by_seed = {
            seed: regression_cases(
                task_name,
                input_dim,
                args.wide_width,
                args.stacked_width,
                seed,
            )
            for seed in args.seeds
        }
        task_records, histories = run_task(
            level="basic" if task_name == "square_1d" else "current",
            task_name=task_name,
            task_kind="regression",
            data_by_seed=data_by_seed,
            cases_by_seed=cases_by_seed,
            seeds=args.seeds,
            epochs=args.reg_epochs,
            batch_size=args.batch_size,
            constant_rate=0.01,
            monitor=monitor,
        )
        run_records.extend(task_records)
        all_histories.extend(histories)

    classification_tasks = (
        (
            "digits_8x8",
            lambda seed: load_digit_data(seed),
            64,
            10,
        ),
        (
            "synthetic_next_token",
            lambda seed: load_sequence_data(seed),
            8,
            4,
        ),
    )
    for task_name, load_data, input_dim, class_count in classification_tasks:
        data_by_seed = {
            seed: load_data(seed) for seed in args.seeds
        }
        cases_by_seed = {
            seed: classification_cases(task_name, input_dim, class_count, seed)
            for seed in args.seeds
        }
        task_records, histories = run_task(
            level="advanced",
            task_name=task_name,
            task_kind="classification",
            data_by_seed=data_by_seed,
            cases_by_seed=cases_by_seed,
            seeds=args.seeds,
            epochs=args.ai_epochs,
            batch_size=args.batch_size,
            constant_rate=0.003,
            monitor=monitor,
        )
        run_records.extend(task_records)
        all_histories.extend(histories)

    aggregates = summarize(run_records)
    write_csv(output_dir / "per_run.csv", run_records)
    write_csv(output_dir / "learning_curves.csv", all_histories)
    write_csv(output_dir / "aggregate.csv", aggregates)
    plot_validation_curves(
        all_histories,
        regression_task_names + ["digits_8x8", "synthetic_next_token"],
        output_dir / "validation_curves.png",
    )
    config = {
        "experiment": "constant versus previous-epoch absolute training loss divided by four",
        "loss_over_4_definition": (
            "For epoch 1, use the initial mean training objective before updates. "
            "For each later epoch, use the preceding epoch's mean training objective. "
            "Set Adam learning_rate = abs(previous_training_objective / 4)."
        ),
        "constant_rates": {
            "regression_c": 0.01,
            "classification_c": 0.003,
        },
        "seeds": args.seeds,
        "regression_epochs": args.reg_epochs,
        "classification_epochs": args.ai_epochs,
        "training_samples": args.samples,
        "batch_size": args.batch_size,
        "wide_width": args.wide_width,
        "stacked_hidden_width": args.stacked_width,
        "optimizer": "Adam",
        "device": str(device),
        "matplotlib_version": matplotlib.__version__,
        "levels": {
            "basic": "single AdaptiveLogicalNeuron versus parameter-matched MLP on x^2",
            "current": (
                "parallel and stacked adaptive networks versus parameter-matched "
                "MLPs on x*y + sin(x)"
            ),
            "advanced": (
                "8x8 digits classification and synthetic four-symbol next-token "
                "prediction versus parameter-matched MLPs"
            ),
        },
        "divergence_handling": (
            "Non-finite loss or model parameters marks a run as diverged; metrics "
            "are left empty and the run is not silently clipped or retried."
        ),
        "sequence_task_caveat": (
            "The generated token task is synthetic and is not natural-language modeling."
        ),
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    status_counts: dict[str, int] = defaultdict(int)
    for row in run_records:
        status_counts[str(row["status"])] += 1
    summary = {
        "output_directory": str(output_dir.resolve()),
        "runs": len(run_records),
        "status_counts": dict(status_counts),
        "aggregate_rows": len(aggregates),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Results saved to: {output_dir.resolve()}")
    print(json.dumps(summary, indent=2))
    monitor.keep_window_open()


if __name__ == "__main__":
    main()
