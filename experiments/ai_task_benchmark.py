import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from adaptive_neuron import AdaptiveClassifier
from experiment_utils import matched_mlp_width, parameter_count, write_csv


class ConventionalClassifier(nn.Module):
    """A one-hidden-layer tanh MLP that returns unnormalized class logits."""

    def __init__(self, input_dim: int, hidden_width: int, class_count: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_width),
            nn.Tanh(),
            nn.Linear(hidden_width, class_count),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare adaptive neurons and matched MLPs on image and text-prediction tasks."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 31])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.seeds or args.epochs < 1 or args.batch_size < 1:
        parser.error("seeds, epochs, and batch-size must be positive")
    return args


def as_tensor_data(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    validation_x: torch.Tensor,
    validation_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return {
        "train": (train_x.float(), train_y.long()),
        "validation": (validation_x.float(), validation_y.long()),
        "test": (test_x.float(), test_y.long()),
    }


def load_digit_data(seed: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    digits = load_digits()
    inputs = digits.data.astype("float32") / 16.0
    labels = digits.target.astype("int64")
    train_validation_x, test_x, train_validation_y, test_y = train_test_split(
        inputs,
        labels,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )
    train_x, validation_x, train_y, validation_y = train_test_split(
        train_validation_x,
        train_validation_y,
        test_size=0.15,
        random_state=seed + 1,
        stratify=train_validation_y,
    )
    return as_tensor_data(
        torch.from_numpy(train_x),
        torch.from_numpy(train_y),
        torch.from_numpy(validation_x),
        torch.from_numpy(validation_y),
        torch.from_numpy(test_x),
        torch.from_numpy(test_y),
    )


def make_sequence_data(
    sequence_count: int,
    sequence_length: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    vocabulary_size = 4
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.empty((sequence_count, sequence_length), dtype=torch.long)
    tokens[:, :2] = torch.randint(
        vocabulary_size,
        (sequence_count, 2),
        generator=generator,
    )
    for position in range(2, sequence_length):
        tokens[:, position] = (
            tokens[:, position - 2] + tokens[:, position - 1]
        ) % vocabulary_size

    context_tokens = torch.stack((tokens[:, :-2], tokens[:, 1:-1]), dim=-1)
    inputs = F.one_hot(context_tokens, num_classes=vocabulary_size)
    inputs = inputs.flatten(start_dim=-2).reshape(-1, 2 * vocabulary_size).float()
    targets = tokens[:, 2:].reshape(-1)
    return inputs, targets


def load_sequence_data(seed: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    train_x, train_y = make_sequence_data(256, 32, seed + 30_000)
    validation_x, validation_y = make_sequence_data(64, 32, seed + 40_000)
    test_x, test_y = make_sequence_data(64, 32, seed + 50_000)
    return as_tensor_data(
        train_x,
        train_y,
        validation_x,
        validation_y,
        test_x,
        test_y,
    )


def evaluate(
    model: nn.Module,
    data: tuple[torch.Tensor, torch.Tensor],
    batch_size: int,
) -> tuple[float, float]:
    inputs, labels = data
    model.eval()
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch_x = inputs[start : start + batch_size]
            batch_y = labels[start : start + batch_size]
            logits = model(batch_x)
            total_loss += F.cross_entropy(logits, batch_y, reduction="sum").item()
            correct += (logits.argmax(dim=1) == batch_y).sum().item()
    model.train()
    return total_loss / len(inputs), correct / len(inputs)


def train_model(
    model: nn.Module,
    data: tuple[torch.Tensor, torch.Tensor],
    seed: int,
    epochs: int,
    batch_size: int,
) -> None:
    inputs, labels = data
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(seed + 60_000)
    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(len(inputs), generator=generator)
        for indices in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(inputs[indices]), labels[indices])
            loss.backward()
            optimizer.step()


def summarize(records: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for record in records:
        groups.setdefault((str(record["task"]), str(record["model"])), []).append(record)

    result = []
    for (task, model), group in sorted(groups.items()):
        row: dict[str, object] = {"task": task, "model": model, "runs": len(group)}
        for metric in ("test_accuracy", "test_cross_entropy", "parameter_count", "elapsed_seconds"):
            values = [float(record[metric]) for record in group]
            row[f"{metric}_mean"] = statistics.mean(values)
            row[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        result.append(row)
    return result


def make_comparison_plot(
    summaries: list[dict[str, object]],
    output_path: Path,
) -> None:
    tasks = ["digits_8x8", "synthetic_next_token"]
    models = ["adaptive_classifier", "matched_mlp"]
    positions = range(len(tasks))
    bar_width = 0.35
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    colors = ["tab:blue", "tab:orange"]
    for model_index, model in enumerate(models):
        means = []
        deviations = []
        for task in tasks:
            row = next(
                item
                for item in summaries
                if item["task"] == task and item["model"] == model
            )
            means.append(float(row["test_accuracy_mean"]))
            deviations.append(float(row["test_accuracy_std"]))
        offsets = [
            position + (model_index - 0.5) * bar_width for position in positions
        ]
        axis.bar(
            offsets,
            means,
            width=bar_width,
            yerr=deviations,
            capsize=4,
            label=model.replace("_", " "),
            color=colors[model_index],
        )
    axis.set_title("Held-out accuracy across image and token tasks")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0.0, 1.05)
    axis.set_xticks(list(positions), ["8×8 handwritten digits", "Synthetic next token"])
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    run_dir = args.output_dir / datetime.now().strftime("ai_tasks_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "experiment": "image classification and synthetic next-token prediction",
        "seeds": args.seeds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "learning_rate": 0.003,
        "device": "cpu",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "scikit_learn_version": sklearn.__version__,
        "matplotlib_version": matplotlib.__version__,
        "logical_cpu_count": os.cpu_count(),
        "digits_dataset": "scikit-learn load_digits, 8x8 images, pixels scaled to [0, 1]",
        "digits_split_sizes": {
            "train": 1221,
            "validation": 216,
            "test": 360,
        },
        "sequence_task": (
            "synthetic character next-token rule: token[t] = "
            "(token[t-2] + token[t-1]) mod 4"
        ),
        "sequence_split_sizes": {
            "train_sequences": 256,
            "validation_sequences": 64,
            "test_sequences": 64,
            "tokens_per_sequence": 32,
        },
        "sequence_caveat": "This synthetic task is not natural-language modeling.",
        "note": "Exploratory benchmark; not evidence of general AI capability.",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    records: list[dict[str, object]] = []
    tasks = (
        ("digits_8x8", 64, 10, load_digit_data),
        ("synthetic_next_token", 8, 4, load_sequence_data),
    )
    started = time.perf_counter()
    for task_name, input_dim, class_count, load_data in tasks:
        for seed in args.seeds:
            data = load_data(seed)
            train_data = data["train"]

            torch.manual_seed(seed)
            adaptive_model = AdaptiveClassifier(input_dim, class_count)
            adaptive_parameters = parameter_count(adaptive_model)
            mlp_width = matched_mlp_width(
                input_dim,
                class_count,
                adaptive_parameters,
            )
            for model_name in ("adaptive_classifier", "matched_mlp"):
                torch.manual_seed(seed)
                if model_name == "adaptive_classifier":
                    model = adaptive_model
                else:
                    model = ConventionalClassifier(
                        input_dim,
                        mlp_width,
                        class_count,
                    )

                run_started = time.perf_counter()
                train_model(
                    model,
                    train_data,
                    seed,
                    args.epochs,
                    args.batch_size,
                )
                train_loss, train_accuracy = evaluate(model, data["train"], args.batch_size)
                validation_loss, validation_accuracy = evaluate(
                    model, data["validation"], args.batch_size
                )
                test_loss, test_accuracy = evaluate(model, data["test"], args.batch_size)
                record: dict[str, object] = {
                    "task": task_name,
                    "seed": seed,
                    "model": model_name,
                    "input_dim": input_dim,
                    "class_count": class_count,
                    "parameter_count": parameter_count(model),
                    "matched_target_parameter_count": adaptive_parameters,
                    "matched_mlp_width": mlp_width,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "train_cross_entropy": train_loss,
                    "train_accuracy": train_accuracy,
                    "validation_cross_entropy": validation_loss,
                    "validation_accuracy": validation_accuracy,
                    "test_cross_entropy": test_loss,
                    "test_accuracy": test_accuracy,
                    "elapsed_seconds": time.perf_counter() - run_started,
                }
                records.append(record)
                print(
                    f"{task_name:22s} seed={seed:3d} model={model_name:20s} "
                    f"params={record['parameter_count']:5d} "
                    f"val_acc={validation_accuracy:.3f} test_acc={test_accuracy:.3f} "
                    f"seconds={record['elapsed_seconds']:.1f}"
                )

    summaries = summarize(records)
    write_csv(run_dir / "per_run.csv", records)
    write_csv(run_dir / "aggregate.csv", summaries)
    make_comparison_plot(summaries, run_dir / "comparison.png")
    summary = {
        **config,
        "run_count": len(records),
        "elapsed_seconds": time.perf_counter() - started,
        "results_note": (
            "Test examples are evaluated after training. Results cover these two "
            "tasks only and do not measure broad AI capability."
        ),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved AI-task comparison to: {run_dir.resolve()}")


if __name__ == "__main__":
    main()
