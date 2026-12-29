import json
import tempfile
import unittest
from pathlib import Path

import torch

from Adaptive.generate import generate
from Adaptive.model import AdaptiveGPT
from MLP.model import GPTConfig
from MLP.train import train_tokenizer


class AdaptiveGenerationTests(unittest.TestCase):
    def test_generates_from_adaptive_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            data_path = run_dir / "train.jsonl"
            tokenizer_path = run_dir / "tokenizer.json"
            texts = [
                {"text": f"A small adaptive model learns token {index}."}
                for index in range(5)
            ]
            data_path.write_text(
                "".join(json.dumps(record) + "\n" for record in texts),
                encoding="utf-8",
            )
            tokenizer = train_tokenizer(data_path, tokenizer_path, 300, 1)
            model_config = GPTConfig(
                vocab_size=len(tokenizer.get_vocab()),
                block_size=16,
                n_layer=1,
                n_head=2,
                n_embd=16,
                dropout=0.0,
            )
            model = AdaptiveGPT(model_config, adaptive_input_dim=4)
            checkpoint_path = run_dir / "best.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config.to_dict(),
                },
                checkpoint_path,
            )
            (run_dir / "config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_path": str(run_dir / "missing-tokenizer.json"),
                        "training": {
                            "architecture": "adaptive",
                            "adaptive_input_dim": 4,
                        },
                    }
                ),
                encoding="utf-8",
            )

            generated = generate(
                checkpoint_path,
                prompt="A small adaptive model",
                max_new_tokens=2,
                temperature=0.8,
                top_k=8,
                device_choice="cpu",
                tokenizer_override=tokenizer_path,
            )

        self.assertIsInstance(generated, str)
        self.assertTrue(generated)


if __name__ == "__main__":
    unittest.main()
