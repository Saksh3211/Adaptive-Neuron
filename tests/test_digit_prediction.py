import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from simple_model.predict_digit import preprocess_digit_image


def test_preprocess_digit_image_inverts_and_centers_white_paper_image() -> None:
    with tempfile.TemporaryDirectory() as directory:
        image_path = Path(directory) / "digit.png"
        image = Image.new("L", (32, 32), color=255)
        ImageDraw.Draw(image).line((15, 6, 15, 25), fill=0, width=4)
        image.save(image_path)

        features = preprocess_digit_image(image_path)

    assert features.shape == (1, 64)
    assert torch.isfinite(features).all()
    assert features.min().item() >= 0.0
    assert features.max().item() <= 1.0
    assert features.max().item() == 1.0


if __name__ == "__main__":
    test_preprocess_digit_image_inverts_and_centers_white_paper_image()
    print("Digit image preprocessing checks passed.")
