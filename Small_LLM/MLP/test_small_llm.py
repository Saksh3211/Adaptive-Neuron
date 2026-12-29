import argparse
import json
import sys
import tempfile
import types
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

import MLP.train as train_module
from Adaptive.model import AdaptiveGPT
from data import download_fineweb_edu
from MLP.generate import generate
from MLP.model import GPTConfig, SmallGPT
from MLP.train import (
    continuation_lr_at,
    encode_jsonl,
    train,
    train_tokenizer,
)


class SmallGPTTests(unittest.TestCase):
    def test_downloader_writes_train_validation_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            records = [
                {"id": str(index), "url": f"https://example.test/{index}", "text": "x" * 600}
                for index in range(3)
            ]

            def fake_load_dataset(
                dataset_id: str,
                name: str,
                split: str,
                streaming: bool,
            ) -> Iterator[dict[str, str]]:
                self.assertEqual(dataset_id, "HuggingFaceFW/fineweb-edu")
                self.assertEqual(name, "sample-10BT")
                self.assertEqual(split, "train")
                self.assertTrue(streaming)
                return iter(records)

            dataset_module = types.ModuleType("datasets")
            setattr(
                dataset_module,
                "load_dataset",
                fake_load_dataset,
            )

            with patch.dict(sys.modules, {"datasets": dataset_module}):
                manifest = download_fineweb_edu(
                    output_dir,
                    target_text_gib=0.000001,
                )

            self.assertEqual(manifest["documents_collected"], 2)
            self.assertTrue((output_dir / "train.jsonl").exists())
            self.assertTrue((output_dir / "validation.jsonl").exists())
            self.assertTrue((output_dir / "manifest.json").exists())

    def test_forward_returns_next_token_loss(self) -> None:
        model = SmallGPT(
            GPTConfig(
                vocab_size=300,
                block_size=8,
                n_layer=1,
                n_head=2,
                n_embd=16,
                dropout=0.0,
            )
        )
        token_ids = torch.randint(0, 300, (2, 8))
        logits, loss = model(token_ids, token_ids)

        self.assertEqual(tuple(logits.shape), (2, 8, 300))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_continuation_lr_schedule(self) -> None:
        schedule = {
            "start_step": 20_000,
            "end_step": 40_000,
            "start_learning_rate": 3e-5,
            "end_learning_rate": 1e-5,
        }

        self.assertAlmostEqual(
            continuation_lr_at(20_000, schedule),
            3e-5,
        )
        self.assertAlmostEqual(
            continuation_lr_at(30_000, schedule),
            2e-5,
        )
        self.assertAlmostEqual(
            continuation_lr_at(40_000, schedule),
            1e-5,
        )

    def test_tokenization_resumes_from_last_complete_batch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_path = root / "train.jsonl"
            tokenizer_path = root / "tokenizer.json"
            partial_token_path = root / "partial.bin"
            complete_token_path = root / "complete.bin"
            text = "A small model learns by predicting the next token."
            with source_path.open("w", encoding="utf-8") as source:
                for index in range(5):
                    source.write(json.dumps({"text": f"{text} Example {index}."}) + "\n")

            tokenizer = train_tokenizer(
                source_path,
                tokenizer_path,
                requested_vocab_size=512,
                max_training_mib=1,
            )
            encode_batch = tokenizer.encode_batch
            batch_calls = 0

            def interrupt_after_first_batch(texts: list[str]) -> list[object]:
                nonlocal batch_calls
                batch_calls += 1
                if batch_calls == 2:
                    raise KeyboardInterrupt
                return encode_batch(texts)

            with patch.object(tokenizer, "encode_batch", side_effect=interrupt_after_first_batch):
                with self.assertRaises(KeyboardInterrupt):
                    encode_jsonl(
                        source_path,
                        partial_token_path,
                        tokenizer,
                        max_tokens=0,
                        batch_size=1,
                    )

            self.assertTrue(
                partial_token_path.with_name("partial.bin.partial").exists()
            )
            self.assertTrue(
                partial_token_path.with_name("partial.bin.progress.json").exists()
            )
            resumed_tokens = encode_jsonl(
                source_path,
                partial_token_path,
                tokenizer,
                max_tokens=0,
                batch_size=1,
            )
            complete_tokens = encode_jsonl(
                source_path,
                complete_token_path,
                tokenizer,
                max_tokens=0,
                batch_size=2,
            )

            self.assertEqual(resumed_tokens, complete_tokens)
            self.assertEqual(partial_token_path.read_bytes(), complete_token_path.read_bytes())
            self.assertFalse(
                partial_token_path.with_name("partial.bin.progress.json").exists()
            )

    def test_train_resume_and_generate_with_local_text(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            data_dir.mkdir()
            sample_text = (
                "Small language models learn patterns from text. "
                "They predict the next token and can generate new sentences. "
            ) * 12
            for split in ("train", "validation"):
                with (data_dir / f"{split}.jsonl").open(
                    "w",
                    encoding="utf-8",
                ) as data_file:
                    for index in range(4):
                        data_file.write(
                            json.dumps({"text": f"{sample_text} Sample {index}."})
                            + "\n"
                        )

            settings = {
                "target_text_gib": None,
                "vocab_size": 512,
                "block_size": 32,
                "n_layer": 1,
                "n_head": 2,
                "n_embd": 32,
                "dropout": 0.0,
                "batch_size": 2,
                "learning_rate": 0.001,
                "min_learning_rate": 0.0001,
                "weight_decay": 0.0,
                "warmup_steps": 1,
                "max_steps": 1,
                "eval_interval": 1,
                "eval_batches": 1,
                "checkpoint_interval": 1,
                "tokenizer_training_mib": 1,
                "max_train_tokens": 0,
                "seed": 42,
            }
            args = argparse.Namespace(
                data_dir=data_dir,
                cache_dir=root / "cache",
                output_dir=root / "runs",
                resume=None,
                device="cpu",
                **settings,
            )
            run_dir = train(args)

            resume_args = argparse.Namespace(
                data_dir=None,
                cache_dir=None,
                output_dir=None,
                resume=run_dir / "last.pt",
                device="cpu",
                max_steps=3,
                continuation_steps=2,
                continuation_min_learning_rate=0.00001,
                **{key: None for key in settings if key != "max_steps"},
            )

            save_checkpoint = train_module.atomic_torch_save

            def save_then_interrupt(
                checkpoint: dict[str, Any],
                checkpoint_path: Path,
            ) -> None:
                save_checkpoint(checkpoint, checkpoint_path)
                if checkpoint_path.name == "last.pt" and checkpoint["step"] == 2:
                    raise KeyboardInterrupt

            with patch.object(
                train_module,
                "atomic_torch_save",
                side_effect=save_then_interrupt,
            ):
                with self.assertRaises(KeyboardInterrupt):
                    train(resume_args)

            resume_after_interrupt_args = argparse.Namespace(
                data_dir=None,
                cache_dir=None,
                output_dir=None,
                resume=run_dir / "last.pt",
                device="cpu",
                max_steps=3,
                **{key: None for key in settings if key != "max_steps"},
                continuation_steps=None,
                continuation_min_learning_rate=None,
            )
            resumed_run_dir = train(resume_after_interrupt_args)
            saved_config = json.loads(
                (run_dir / "config.json").read_text(encoding="utf-8")
            )
            tokenizer_path = Path(saved_config["tokenizer_path"])
            saved_config["tokenizer_path"] = str(run_dir / "missing-tokenizer.json")
            (run_dir / "config.json").write_text(
                json.dumps(saved_config),
                encoding="utf-8",
            )
            generated = generate(
                resumed_run_dir / "best.pt",
                prompt="Small models",
                max_new_tokens=2,
                temperature=0.8,
                top_k=8,
                device_choice="cpu",
                tokenizer_override=tokenizer_path,
            )

            self.assertEqual(resumed_run_dir, run_dir)
            self.assertEqual(
                saved_config["continuation_schedule"],
                {
                    "start_step": 1,
                    "end_step": 3,
                    "start_learning_rate": 0.001,
                    "end_learning_rate": 0.00001,
                },
            )
            self.assertTrue(generated.startswith("Small models"))
            with (run_dir / "metrics.csv").open(
                newline="",
                encoding="utf-8",
            ) as metrics_file:
                metric_rows = list(metrics_file)
            self.assertEqual(len(metric_rows), 4)


if __name__ == "__main__":
    unittest.main()
