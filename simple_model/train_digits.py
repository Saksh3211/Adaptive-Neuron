import argparse
import csv
import json
import math
import os
import platform
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from shared_model import (
    ClassificationMonitor,
    EpochMetrics,
    create_adaptive_classifier,
    evaluate_classifier,
    parameter_count,
    train_classifier_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an adaptive-neuron classifier on 8x8 handwritten digits."
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "runs",
    )
    parser.add_argument(
        "--no-live-plot",
        action="store_true",
        help="Train without opening/updating a live plot window.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive")
    return args


def load_data(
    seed: int,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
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

    def convert(
        x_values: np.ndarray,
        y_values: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_tensor = torch.as_tensor(x_values, dtype=torch.float32, device=device)
        y_tensor = torch.as_tensor(y_values, dtype=torch.long, device=device)
        return x_tensor, y_tensor

    return {
        "train": convert(train_x, train_y),
        "validation": convert(validation_x, validation_y),
        "test": convert(test_x, test_y),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = args.output_dir / datetime.now().strftime("digits_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    live_plot = not args.no_live_plot

    data = load_data(args.seed, device)
    model = create_adaptive_classifier(input_dim=64, class_count=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    shuffle_generator = torch.Generator(device=device).manual_seed(args.seed + 10_000)
    monitor = ClassificationMonitor("Adaptive handwritten-digit classifier", live_plot)

    config = {
        "task": "8x8 handwritten digit classification",
        "dataset": "scikit-learn load_digits (1797 examples, 10 classes)",
        "architecture": "10 independent AdaptiveLogicalNeuron class logits",
        "input_features": 64,
        "pixel_scaling": "pixel values divided by 16 into [0, 1]",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "device": str(device),
        "train_examples": len(data["train"][0]),
        "validation_examples": len(data["validation"][0]),
        "test_examples": len(data["test"][0]),
        "parameter_count": parameter_count(model),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "scikit_learn_version": sklearn.__version__,
        "matplotlib_version": matplotlib.__version__,
        "logical_cpu_count": os.cpu_count(),
    }
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    metrics_path = run_dir / "metrics.csv"
    fieldnames = [
        "epoch",
        "elapsed_seconds",
        "train_cross_entropy",
        "validation_cross_entropy",
        "train_accuracy",
        "validation_accuracy",
    ]
    history: list[EpochMetrics] = []
    compute_seconds = 0.0
    print(f"Training on {device}; outputs: {run_dir.resolve()}", flush=True)
    print(
        f"Split sizes: train={config['train_examples']}, "
        f"validation={config['validation_examples']}, "
        f"test={config['test_examples']}",
        flush=True,
    )

    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
        writer.writeheader()
        metrics_file.flush()
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            train_classifier_epoch(
                model,
                optimizer,
                data["train"],
                args.batch_size,
                shuffle_generator,
            )
            train_loss, train_accuracy = evaluate_classifier(
                model,
                data["train"],
                args.batch_size,
            )
            validation_loss, validation_accuracy = evaluate_classifier(
                model,
                data["validation"],
                args.batch_size,
            )
            if not math.isfinite(train_loss) or not math.isfinite(validation_loss):
                raise FloatingPointError(
                    f"Non-finite evaluation loss at epoch {epoch}"
                )
            compute_seconds += time.perf_counter() - epoch_started
            row = EpochMetrics(
                epoch=epoch,
                elapsed_seconds=compute_seconds,
                train_cross_entropy=train_loss,
                validation_cross_entropy=validation_loss,
                train_accuracy=train_accuracy,
                validation_accuracy=validation_accuracy,
            )
            history.append(row)
            writer.writerow(asdict(row))
            metrics_file.flush()
            monitor.update(history)
            print(
                f"epoch={epoch:03d}/{args.epochs} "
                f"train_loss={train_loss:.4f} "
                f"validation_loss={validation_loss:.4f} "
                f"train_accuracy={train_accuracy:.3f} "
                f"validation_accuracy={validation_accuracy:.3f} "
                f"compute_seconds={compute_seconds:.1f}",
                flush=True,
            )

    test_loss, test_accuracy = evaluate_classifier(
        model,
        data["test"],
        args.batch_size,
    )
    monitor.save(run_dir / "training_progress.png")
    torch.save(model.state_dict(), run_dir / "model_state.pt")
    summary = {
        "test_cross_entropy": test_loss,
        "test_accuracy": test_accuracy,
        "training_compute_seconds": compute_seconds,
        "epochs_completed": len(history),
        "final_train_cross_entropy": history[-1].train_cross_entropy,
        "final_validation_cross_entropy": history[-1].validation_cross_entropy,
        "model_state": str((run_dir / "model_state.pt").resolve()),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    with torch.no_grad():
        model.eval()
        test_predictions = model(data["test"][0][:10]).argmax(dim=1).cpu().tolist()
        test_answers = data["test"][1][:10].cpu().tolist()
    print(
        f"\nTest accuracy={test_accuracy:.3f}; "
        f"test cross-entropy={test_loss:.4f}; "
        f"training compute={compute_seconds:.1f}s",
        flush=True,
    )
    print("First test predictions (correct -> predicted):")
    for correct, predicted in zip(test_answers, test_predictions):
        print(f"  {correct} -> {predicted}")
    print(f"Saved model and training records to: {run_dir.resolve()}", flush=True)

    monitor.finish()


if __name__ == "__main__":
    main()
