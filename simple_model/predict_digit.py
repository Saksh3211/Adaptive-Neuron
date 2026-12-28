import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .shared_model import create_adaptive_classifier


def preprocess_digit_image(image_path: Path) -> torch.Tensor:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as source_image:
        rgba_image = source_image.convert("RGBA")
        white_background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
        grayscale = Image.alpha_composite(white_background, rgba_image).convert("L")
    pixels = np.asarray(grayscale, dtype=np.uint8)
    if float(pixels.mean()) > 127.0:
        pixels = 255 - pixels
    if not np.any(pixels > 30):
        raise ValueError(f"No visible digit strokes found in {image_path}")

    if pixels.shape != (8, 8):
        rows, columns = np.nonzero(pixels > 30)
        cropped = Image.fromarray(
            pixels[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
        )
        cropped.thumbnail((6, 6), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (8, 8), 0)
        canvas.paste(cropped, ((8 - cropped.width) // 2, (8 - cropped.height) // 2))
        pixels = np.asarray(canvas, dtype=np.uint8)

    features = pixels.astype(np.float32, copy=False).reshape(1, 64) / 255.0
    return torch.as_tensor(features, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict one handwritten digit from an image using a trained model."
    )
    parser.add_argument("image", type=Path, help="Image containing one digit.")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="model_state.pt file produced by train_digits.py.",
    )
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"model file not found: {args.model}")

    model = create_adaptive_classifier(input_dim=64, class_count=10)
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    features = preprocess_digit_image(args.image)
    with torch.no_grad():
        probabilities = torch.softmax(model(features), dim=1)[0]
        confidence, predicted_digit = probabilities.max(dim=0)
    print(
        f"Predicted digit: {predicted_digit.item()} "
        f"(confidence {confidence.item():.2f})"
    )


if __name__ == "__main__":
    main()
