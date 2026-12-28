import math
from typing import Literal


LearningRateMode = Literal["constant", "loss_over_4"]


def select_learning_rate(
    mode: LearningRateMode,
    constant_rate: float,
    previous_training_loss: float,
) -> float:
    if constant_rate <= 0:
        raise ValueError("constant_rate must be positive")
    if mode == "constant":
        return constant_rate
    if mode == "loss_over_4":
        if not math.isfinite(previous_training_loss):
            raise FloatingPointError("previous training loss must be finite")
        return abs(previous_training_loss / 4.0)
    raise ValueError(f"Unsupported learning-rate mode: {mode}")
