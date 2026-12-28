import csv
from pathlib import Path

from torch import nn


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def matched_mlp_width(
    input_dim: int,
    output_dim: int,
    target_parameter_count: int,
) -> int:
    if input_dim < 1 or output_dim < 1 or target_parameter_count < 1:
        raise ValueError("model dimensions and target parameter count must be positive")

    parameters_per_hidden_unit = input_dim + 1 + output_dim
    approximate_width = max(
        1,
        round((target_parameter_count - output_dim) / parameters_per_hidden_unit),
    )
    candidates = range(max(1, approximate_width - 2), approximate_width + 3)
    return min(
        candidates,
        key=lambda width: (
            abs(
                width * parameters_per_hidden_unit
                + output_dim
                - target_parameter_count
            ),
            width,
        ),
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty results to {path}")
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
