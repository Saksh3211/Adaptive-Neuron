import argparse
import csv
import json
import os
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch

from adaptive_neuron import WideAdaptiveNetwork


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and visualize a wide bank of independent adaptive neurons."
    )
    parser.add_argument("--width", type=int, default=24, help="Number of parallel neurons.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--samples", type=int, default=2048, help="Training examples.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--sparsity-weight", type=float, default=0.002)
    parser.add_argument("--prune-threshold", type=float, default=0.05)
    parser.add_argument("--prune-loss-tolerance", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--no-live-plot",
        action="store_true",
        help="Save plots without opening a live graph window.",
    )
    args = parser.parse_args()
    if args.width < 1 or args.epochs < 1 or args.samples < 2 or args.batch_size < 1:
        parser.error("width, epochs, batch-size must be positive and samples must be at least 2")
    if args.eval_every < 1:
        parser.error("eval-every must be positive")
    if args.prune_loss_tolerance < 0:
        parser.error("prune-loss-tolerance must be non-negative")
    return args


def make_data(
    sample_count: int, seed: int, device: torch.device
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    generator = torch.Generator().manual_seed(seed)

    def sample(count: int, low: float, high: float) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.rand(count, 2, generator=generator) * (high - low) + low
        y = x[:, 0] * x[:, 1] + torch.sin(x[:, 0])
        return x.to(device), y.to(device)

    train_x, train_y = sample(sample_count, -2.0, 2.0)
    validation_x, validation_y = sample(max(512, sample_count // 4), -2.0, 2.0)
    test_x, test_y = sample(max(512, sample_count // 4), -2.0, 2.0)
    extrapolation_x, extrapolation_y = sample(max(512, sample_count // 4), -3.0, 3.0)
    return (
        train_x,
        train_y,
        validation_x,
        validation_y,
        test_x,
        test_y,
        extrapolation_x,
        extrapolation_y,
    )


def evaluate(
    model: WideAdaptiveNetwork, x: torch.Tensor, y: torch.Tensor
) -> tuple[float, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        prediction, _, _, contributions = model.forward_with_details(x)
        mse = torch.mean((prediction - y) ** 2).item()
        significance = model.contribution_significance(contributions).cpu()
    model.train()
    return mse, significance


def make_plot(width: int, live: bool) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    figure, (loss_axis, gate_axis) = plt.subplots(2, 1, figsize=(11, 8), layout="constrained")
    loss_axis.set_title("Training progress")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Mean squared error")
    loss_axis.set_yscale("log")
    loss_axis.grid(True, alpha=0.3)

    gate_axis.set_title("Share of absolute neuron contribution on validation inputs")
    gate_axis.set_xlabel("Epoch")
    gate_axis.set_ylabel("Contribution share")
    gate_axis.set_ylim(0.0, 0.05)
    gate_axis.grid(True, alpha=0.3)
    colors = plt.get_cmap("turbo", width)
    gate_lines = [
        gate_axis.plot([], [], color=colors(index), alpha=0.8, linewidth=1)[0]
        for index in range(width)
    ]
    gate_axis.legend(
        gate_lines,
        [f"Neuron {index + 1}" for index in range(width)],
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize="small",
        ncol=3,
    )
    if live:
        plt.ion()
        figure.show()
    return figure, (loss_axis, gate_axis)


def update_plot(
    figure: plt.Figure,
    axes: tuple[plt.Axes, plt.Axes],
    gate_lines: list[plt.Line2D],
    epochs: list[int],
    train_losses: list[float],
    validation_losses: list[float],
    gate_history: list[list[float]],
    live: bool,
) -> None:
    loss_axis, gate_axis = axes
    loss_axis.clear()
    loss_axis.set_title("Training progress")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Mean squared error")
    loss_axis.set_yscale("log")
    loss_axis.grid(True, alpha=0.3)
    loss_axis.plot(epochs, train_losses, label="Training", color="tab:blue")
    loss_axis.plot(epochs, validation_losses, label="Validation", color="tab:orange")
    loss_axis.legend()

    for neuron_index, line in enumerate(gate_lines):
        line.set_data(epochs, [values[neuron_index] for values in gate_history])
    maximum_significance = max(max(values) for values in gate_history)
    gate_axis.set_ylim(0.0, max(0.05, maximum_significance * 1.15))
    gate_axis.relim()
    gate_axis.autoscale_view(scalex=True, scaley=False)
    figure.canvas.draw_idle()
    if live:
        figure.canvas.flush_events()
        plt.pause(0.001)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    live_plot = not args.no_live_plot

    (
        train_x,
        train_y,
        validation_x,
        validation_y,
        test_x,
        test_y,
        extrapolation_x,
        extrapolation_y,
    ) = make_data(args.samples, args.seed, device)
    model = WideAdaptiveNetwork(
        input_dim=2,
        width=args.width,
        prune_threshold=args.prune_threshold,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    figure, axes = make_plot(args.width, live_plot)
    gate_lines = axes[1].lines

    config = {
        "architecture": "parallel independent adaptive neurons",
        "architecture_version": 2,
        "target_function": "f(x1, x2) = x1*x2 + sin(x1)",
        "seed": args.seed,
        "device": str(device),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "matplotlib_version": matplotlib.__version__,
        "logical_cpu_count": os.cpu_count(),
        "pytorch_cpu_threads": torch.get_num_threads(),
        "width": args.width,
        "epochs": args.epochs,
        "training_samples": args.samples,
        "validation_samples": len(validation_x),
        "test_samples": len(test_x),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "sparsity_weight": args.sparsity_weight,
        "prune_threshold": args.prune_threshold,
        "prune_loss_tolerance": args.prune_loss_tolerance,
        "significance_definition": (
            "per-neuron mean absolute output contribution divided by the sum "
            "of all active neurons' mean absolute contributions"
        ),
        "validation_domain": [-2.0, 2.0],
        "test_domain": [-2.0, 2.0],
        "extrapolation_domain": [-3.0, 3.0],
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    epochs: list[int] = []
    train_losses: list[float] = []
    validation_losses: list[float] = []
    gate_history: list[list[float]] = []
    metric_path = run_dir / "metrics.csv"
    fieldnames = [
        "epoch",
        "elapsed_seconds",
        "train_mse",
        "validation_mse",
        "active_neurons",
        *[f"neuron_{index + 1}_significance" for index in range(args.width)],
    ]
    start_time = time.perf_counter()

    with metric_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "epoch": 0,
                "elapsed_seconds": 0.0,
                "train_mse": "",
                "validation_mse": "",
                "active_neurons": args.width,
                **{f"neuron_{index + 1}_significance": "" for index in range(args.width)},
            }
        )

        for epoch in range(1, args.epochs + 1):
            model.train()
            permutation = torch.randperm(len(train_x), device=device)
            for batch_indices in permutation.split(args.batch_size):
                batch_x = train_x[batch_indices]
                batch_y = train_y[batch_indices]
                optimizer.zero_grad(set_to_none=True)
                prediction, _, _, contributions = model.forward_with_details(batch_x)
                mse_loss = torch.mean((prediction - batch_y) ** 2)
                loss = mse_loss + args.sparsity_weight * model.significance_penalty(
                    contributions
                )
                loss.backward()
                optimizer.step()

            if epoch % args.eval_every != 0 and epoch != args.epochs:
                continue

            warmup_epochs = max(args.eval_every * 5, args.epochs // 10)
            disconnected = (
                model.prune(
                    validation_x,
                    validation_y,
                    max_relative_loss_increase=args.prune_loss_tolerance,
                )
                if epoch >= warmup_epochs
                else []
            )
            train_mse, _ = evaluate(model, train_x, train_y)
            validation_mse, active_gate_values = evaluate(model, validation_x, validation_y)
            gate_values = [0.0] * args.width
            active_indices = model.active_mask.nonzero(as_tuple=True)[0].tolist()
            for index, value in zip(active_indices, active_gate_values.tolist()):
                gate_values[index] = value

            epochs.append(epoch)
            train_losses.append(train_mse)
            validation_losses.append(validation_mse)
            gate_history.append(gate_values)
            elapsed = time.perf_counter() - start_time
            writer.writerow(
                {
                    "epoch": epoch,
                    "elapsed_seconds": f"{elapsed:.3f}",
                    "train_mse": f"{train_mse:.8g}",
                    "validation_mse": f"{validation_mse:.8g}",
                    "active_neurons": len(active_indices),
                    **{
                        f"neuron_{index + 1}_significance": f"{value:.8g}"
                        for index, value in enumerate(gate_values)
                    },
                }
            )
            metrics_file.flush()

            update_plot(
                figure,
                axes,
                gate_lines,
                epochs,
                train_losses,
                validation_losses,
                gate_history,
                live_plot,
            )
            if len(epochs) == 1 or epoch % max(args.eval_every, 50) == 0 or epoch == args.epochs:
                figure.savefig(run_dir / "training_progress.png", dpi=150)

            print(
                f"epoch={epoch:4d}/{args.epochs} "
                f"train_mse={train_mse:.6f} "
                f"validation_mse={validation_mse:.6f} "
                f"active={len(active_indices)}/{args.width} "
                f"elapsed={elapsed:.1f}s"
            )
            if disconnected:
                print(f"  disconnected neurons (zero-based indices): {disconnected}")

    test_mse, _ = evaluate(model, test_x, test_y)
    extrapolation_mse, _ = evaluate(model, extrapolation_x, extrapolation_y)
    active_count = int(model.active_mask.sum().item())
    result = {
        **config,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_count_includes_disconnected_neurons": True,
        "active_neurons_at_end": active_count,
        "final_train_mse": train_losses[-1],
        "final_validation_mse": validation_losses[-1],
        "held_out_test_mse": test_mse,
        "extrapolation_mse": extrapolation_mse,
        "elapsed_seconds": time.perf_counter() - start_time,
        "metrics_note": "Test and extrapolation sets are evaluated only after training.",
    }
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), run_dir / "model_state.pt")
    figure.savefig(run_dir / "training_progress.png", dpi=150)
    print(f"\nHeld-out test MSE: {test_mse:.6f}")
    print(f"Extrapolation MSE: {extrapolation_mse:.6f}")
    print(f"Saved graph, metrics, config, summary, and model to: {run_dir.resolve()}")
    if live_plot:
        plt.ioff()
        plt.show()
    else:
        plt.close(figure)


if __name__ == "__main__":
    main()
