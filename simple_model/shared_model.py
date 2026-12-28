import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_neuron import AdaptiveClassifier
from experiment_utils import parameter_count as parameter_count


def create_adaptive_classifier(input_dim: int, class_count: int) -> AdaptiveClassifier:
    return AdaptiveClassifier(input_dim=input_dim, class_count=class_count)


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    elapsed_seconds: float
    train_cross_entropy: float
    validation_cross_entropy: float
    train_accuracy: float
    validation_accuracy: float


def train_classifier_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data: tuple[torch.Tensor, torch.Tensor],
    batch_size: int,
    shuffle_generator: torch.Generator,
) -> None:
    inputs, labels = data
    permutation = torch.randperm(
        len(inputs),
        generator=shuffle_generator,
        device=inputs.device,
    )
    model.train()
    for indices in permutation.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs[indices]), labels[indices])
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()


def evaluate_classifier(
    model: nn.Module,
    data: tuple[torch.Tensor, torch.Tensor],
    batch_size: int,
) -> tuple[float, float]:
    inputs, labels = data
    was_training = model.training
    model.eval()
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch_x = inputs[start : start + batch_size]
            batch_y = labels[start : start + batch_size]
            logits = model(batch_x)
            total_loss += F.cross_entropy(
                logits,
                batch_y,
                reduction="sum",
            ).item()
            correct += (logits.argmax(dim=1) == batch_y).sum().item()
    if was_training:
        model.train()
    return total_loss / len(inputs), correct / len(inputs)


class ClassificationMonitor:
    def __init__(self, title: str, live: bool):
        self.live = live
        self.figure, (self.loss_axis, self.accuracy_axis) = plt.subplots(
            2,
            1,
            figsize=(10, 8),
            layout="constrained",
        )
        self.figure.suptitle(title)
        self.loss_axis.set_title("Cross-entropy loss")
        self.loss_axis.set_xlabel("Epoch")
        self.loss_axis.set_ylabel("Loss")
        self.loss_axis.grid(True, alpha=0.3)
        self.train_loss_line = self.loss_axis.plot([], [], label="Training")[0]
        self.validation_loss_line = self.loss_axis.plot(
            [], [], label="Validation"
        )[0]
        self.loss_axis.legend()

        self.accuracy_axis.set_title("Classification accuracy")
        self.accuracy_axis.set_xlabel("Epoch")
        self.accuracy_axis.set_ylabel("Accuracy")
        self.accuracy_axis.set_ylim(0.0, 1.02)
        self.accuracy_axis.grid(True, alpha=0.3)
        self.train_accuracy_line = self.accuracy_axis.plot(
            [], [], label="Training"
        )[0]
        self.validation_accuracy_line = self.accuracy_axis.plot(
            [], [], label="Validation"
        )[0]
        self.accuracy_axis.legend()

        if live:
            plt.ion()
            self.figure.show()

    def update(self, history: list[EpochMetrics]) -> None:
        epochs = [row.epoch for row in history]
        self.train_loss_line.set_data(
            epochs,
            [row.train_cross_entropy for row in history],
        )
        self.validation_loss_line.set_data(
            epochs,
            [row.validation_cross_entropy for row in history],
        )
        self.train_accuracy_line.set_data(
            epochs,
            [row.train_accuracy for row in history],
        )
        self.validation_accuracy_line.set_data(
            epochs,
            [row.validation_accuracy for row in history],
        )
        self.loss_axis.relim()
        self.loss_axis.autoscale_view()
        self.accuracy_axis.relim()
        self.accuracy_axis.autoscale_view(scaley=False)
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()
        if self.live:
            plt.pause(0.001)

    def save(self, path: Path) -> None:
        self.figure.savefig(path, dpi=160)

    def finish(self) -> None:
        if self.live:
            plt.ioff()
            plt.show()
        else:
            plt.close(self.figure)
