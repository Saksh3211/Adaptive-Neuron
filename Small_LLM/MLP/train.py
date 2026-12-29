import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from Adaptive.model import AdaptiveGPT
from data import download_fineweb_edu
from MLP.model import GPTConfig, SmallGPT


SPECIAL_TOKENS = {
    "pad": "<|pad|>",
    "bos": "<|bos|>",
    "eos": "<|eos|>",
    "unk": "<|unk|>",
}
DEFAULTS: dict[str, Any] = {
    "architecture": "mlp",
    "adaptive_input_dim": 24,
    "target_text_gib": 2.0,
    "vocab_size": 8192,
    "block_size": 512,
    "n_layer": 6,
    "n_head": 6,
    "n_embd": 384,
    "dropout": 0.1,
    "batch_size": 16,
    "learning_rate": 3e-4,
    "min_learning_rate": 3e-5,
    "continuation_steps": 0,
    "continuation_min_learning_rate": 1e-5,
    "weight_decay": 0.1,
    "warmup_steps": 200,
    "max_steps": 5000,
    "eval_interval": 250,
    "eval_batches": 20,
    "checkpoint_interval": 250,
    "tokenizer_training_mib": 64,
    "max_train_tokens": 0,
    "seed": 1337,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a small decoder-only Transformer from scratch."
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    for name, default in DEFAULTS.items():
        option = "--" + name.replace("_", "-")
        parser.add_argument(option, type=type(default), default=None)
    return parser.parse_args()


def _requested_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: value
        for key, value in vars(args).items()
        if key in DEFAULTS and value is not None
    }


def _jsonl_texts(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            text = record.get("text") if isinstance(record, dict) else None
            if isinstance(text, str) and text.strip():
                yield text


def _tokenizer_training_texts(path: Path, max_bytes: int) -> Iterator[str]:
    consumed_bytes = 0
    for text in _jsonl_texts(path):
        yield text
        consumed_bytes += len(text.encode("utf-8"))
        if consumed_bytes >= max_bytes:
            return


def train_tokenizer(
    training_jsonl: Path,
    tokenizer_path: Path,
    requested_vocab_size: int,
    max_training_mib: int,
) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS["unk"]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        _tokenizer_training_texts(training_jsonl, max_training_mib * 1024**2),
        trainer=trainers.BpeTrainer(
            vocab_size=requested_vocab_size,
            min_frequency=2,
            special_tokens=list(SPECIAL_TOKENS.values()),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tokenizer.save(str(tokenizer_path))
    return tokenizer


def encode_jsonl(
    jsonl_path: Path,
    token_path: Path,
    tokenizer: Tokenizer,
    max_tokens: int,
    batch_size: int = 64,
    progress_interval_seconds: float = 30.0,
) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if progress_interval_seconds <= 0:
        raise ValueError("progress_interval_seconds must be positive.")
    bos_id = tokenizer.token_to_id(SPECIAL_TOKENS["bos"])
    eos_id = tokenizer.token_to_id(SPECIAL_TOKENS["eos"])
    if bos_id is None or eos_id is None:
        raise RuntimeError("Tokenizer is missing the required BOS or EOS token.")
    vocabulary_size = len(tokenizer.get_vocab())
    if vocabulary_size > np.iinfo(np.uint16).max:
        raise ValueError("Tokenizer vocabulary is too large for uint16 token files.")

    token_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = token_path.with_name(token_path.name + ".partial")
    progress_path = token_path.with_name(token_path.name + ".progress.json")
    source_stat = jsonl_path.stat()
    progress_identity = {
        "source_path": str(jsonl_path.resolve()),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "tokenizer_sha256": hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest(),
        "max_tokens": max_tokens,
    }

    if token_path.exists():
        raise FileExistsError(f"Token file already exists: {token_path}")
    if partial_path.exists() != progress_path.exists():
        raise RuntimeError(
            f"Incomplete tokenization state for {token_path}; keep both "
            f"{partial_path.name} and {progress_path.name}, or remove both to restart."
        )

    source_offset = 0
    token_count = 0
    documents_read = 0
    lines_read = 0
    resuming = partial_path.exists()
    if resuming:
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if any(progress.get(key) != value for key, value in progress_identity.items()):
            raise ValueError(
                f"Saved tokenization progress does not match {jsonl_path} or its "
                "tokenizer settings. Remove the matching .partial and "
                ".progress.json files to restart this split."
            )
        source_offset = progress["source_offset"]
        token_count = progress["token_count"]
        documents_read = progress["documents_read"]
        lines_read = progress["lines_read"]
        if not 0 <= source_offset <= source_stat.st_size:
            raise ValueError(f"Invalid saved source offset for {jsonl_path}.")

    started_at = time.monotonic()
    last_report = started_at
    source_size = source_stat.st_size
    print(
        f"{'Resuming' if resuming else 'Tokenizing'} {jsonl_path.name}: "
        f"{source_offset / max(source_size, 1):.0%} of source read; "
        f"batch size {batch_size}. Re-run the same command after an interruption "
        "to continue.",
        flush=True,
    )

    def save_progress(
        output: Any,
        offset: int,
        documents: int,
        lines: int,
    ) -> None:
        nonlocal token_count, documents_read, last_report
        output.flush()
        progress = {
            **progress_identity,
            "source_offset": offset,
            "token_count": token_count,
            "documents_read": documents,
            "lines_read": lines,
        }
        temporary_progress_path = progress_path.with_name(
            progress_path.name + ".tmp"
        )
        temporary_progress_path.write_text(
            json.dumps(progress),
            encoding="utf-8",
        )
        os.replace(temporary_progress_path, progress_path)
        documents_read = documents
        now = time.monotonic()
        if now - last_report >= progress_interval_seconds:
            print(
                f"{jsonl_path.name}: {offset / max(source_size, 1):.0%} read, "
                f"{documents_read:,} documents, {token_count:,} tokens, "
                f"{now - started_at:.0f}s elapsed.",
                flush=True,
            )
            last_report = now

    with jsonl_path.open("rb") as source:
        if resuming:
            source.seek(source_offset)
        with partial_path.open("r+b" if resuming else "wb") as output:
            if resuming:
                committed_bytes = token_count * np.dtype(np.uint16).itemsize
                if partial_path.stat().st_size < committed_bytes:
                    raise ValueError(
                        f"Partial token file is shorter than its saved progress: "
                        f"{partial_path}"
                    )
                output.truncate(committed_bytes)
                output.seek(committed_bytes)
            save_progress(output, source_offset, documents_read, lines_read)

            batch_texts: list[str] = []
            stop_after_batch = False
            while True:
                line = source.readline()
                if not line:
                    break
                lines_read += 1
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as error:
                    raise ValueError(
                        f"Invalid JSON in {jsonl_path} at line {lines_read}"
                    ) from error
                text = record.get("text") if isinstance(record, dict) else None
                if isinstance(text, str) and text.strip():
                    batch_texts.append(text)

                if len(batch_texts) >= batch_size:
                    source_offset = source.tell()
                    encoded_batch = tokenizer.encode_batch(batch_texts)
                    for encoding in encoded_batch:
                        ids = [bos_id, *encoding.ids, eos_id]
                        if max_tokens > 0:
                            remaining = max_tokens - token_count
                            if remaining < 2:
                                stop_after_batch = True
                                break
                            if len(ids) > remaining:
                                ids = ids[:remaining]
                                ids[-1] = eos_id
                        np.asarray(ids, dtype=np.uint16).tofile(output)
                        token_count += len(ids)
                        if max_tokens > 0 and token_count >= max_tokens:
                            stop_after_batch = True
                            break
                    batch_texts.clear()
                    save_progress(
                        output,
                        source_offset,
                        documents_read + len(encoded_batch),
                        lines_read,
                    )
                    if stop_after_batch:
                        break

            if batch_texts and not stop_after_batch:
                source_offset = source.tell()
                encoded_batch = tokenizer.encode_batch(batch_texts)
                for encoding in encoded_batch:
                    ids = [bos_id, *encoding.ids, eos_id]
                    if max_tokens > 0:
                        remaining = max_tokens - token_count
                        if remaining < 2:
                            break
                        if len(ids) > remaining:
                            ids = ids[:remaining]
                            ids[-1] = eos_id
                    np.asarray(ids, dtype=np.uint16).tofile(output)
                    token_count += len(ids)
                    if max_tokens > 0 and token_count >= max_tokens:
                        break
                save_progress(
                    output,
                    source_offset,
                    documents_read + len(encoded_batch),
                    lines_read,
                )

    if token_count == 0:
        raise ValueError(f"No text was tokenized from {jsonl_path}.")
    os.replace(partial_path, token_path)
    progress_path.unlink(missing_ok=True)
    print(
        f"Finished {jsonl_path.name}: {token_count:,} tokens from "
        f"{documents_read:,} documents in {time.monotonic() - started_at:.0f}s.",
        flush=True,
    )
    return token_count


def get_batch(
    tokens: np.memmap,
    batch_size: int,
    block_size: int,
    device: torch.device,
    generator: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    maximum_start = len(tokens) - block_size - 1
    if maximum_start < 0:
        raise ValueError(
            f"Token file has {len(tokens)} tokens; at least {block_size + 2} "
            "are required for this block size."
        )
    starts = generator.integers(0, maximum_start + 1, size=batch_size)
    inputs = np.stack([tokens[start : start + block_size] for start in starts])
    targets = np.stack([tokens[start + 1 : start + block_size + 1] for start in starts])
    return (
        torch.from_numpy(inputs.astype(np.int64)).to(device),
        torch.from_numpy(targets.astype(np.int64)).to(device),
    )


def estimate_loss(
    model: SmallGPT,
    train_tokens: np.memmap,
    validation_tokens: np.memmap,
    settings: dict[str, Any],
    device: torch.device,
    train_rng: np.random.Generator,
    validation_rng: np.random.Generator,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    results: list[float] = []
    with torch.inference_mode():
        for tokens, generator in (
            (train_tokens, train_rng),
            (validation_tokens, validation_rng),
        ):
            losses = []
            for _ in range(settings["eval_batches"]):
                inputs, targets = get_batch(
                    tokens,
                    settings["batch_size"],
                    settings["block_size"],
                    device,
                    generator,
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    _, loss = model(inputs, targets)
                if loss is None:
                    raise RuntimeError("Model did not return a loss during evaluation.")
                losses.append(float(loss.item()))
            results.append(sum(losses) / len(losses))
    model.train()
    return results[0], results[1]


def learning_rate_at(step: int, settings: dict[str, Any]) -> float:
    if settings["warmup_steps"] > 0 and step <= settings["warmup_steps"]:
        return settings["learning_rate"] * step / settings["warmup_steps"]
    decay_steps = max(1, settings["max_steps"] - settings["warmup_steps"])
    progress = min(
        1.0,
        max(0.0, (step - settings["warmup_steps"]) / decay_steps),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return settings["min_learning_rate"] + cosine * (
        settings["learning_rate"] - settings["min_learning_rate"]
    )


def continuation_lr_at(
    step: int,
    schedule: dict[str, int | float],
) -> float:
    start_step = int(schedule["start_step"])
    end_step = int(schedule["end_step"])
    start_learning_rate = float(schedule["start_learning_rate"])
    end_learning_rate = float(schedule["end_learning_rate"])
    if end_step <= start_step:
        raise ValueError("Continuation schedule must have a positive duration.")
    if not 0 < end_learning_rate < start_learning_rate:
        raise ValueError(
            "Continuation end learning rate must be positive and below its start rate."
        )
    progress = min(1.0, max(0.0, (step - start_step) / (end_step - start_step)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return end_learning_rate + cosine * (
        start_learning_rate - end_learning_rate
    )


def atomic_torch_save(value: Any, path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(value, temporary_path)
    os.replace(temporary_path, path)


def model_state_on_cpu(model: SmallGPT) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
    }


def write_config(path: Path, config: dict[str, Any]) -> None:
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def _device_from_args(choice: str | None) -> torch.device:
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda" or torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _ensure_data(data_dir: Path, target_text_gib: float) -> None:
    train_jsonl = data_dir / "train.jsonl"
    validation_jsonl = data_dir / "validation.jsonl"
    if train_jsonl.exists() and validation_jsonl.exists():
        return
    if train_jsonl.exists() or validation_jsonl.exists():
        raise FileNotFoundError(
            f"Only one data split exists in {data_dir}; both train.jsonl and "
            "validation.jsonl are required."
        )
    download_fineweb_edu(data_dir, target_text_gib)


def _new_run_config(
    data_dir: Path,
    cache_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    settings = DEFAULTS.copy()
    settings.update(_requested_settings(args))
    if settings["max_steps"] < 1:
        raise ValueError("max_steps must be at least 1.")
    if settings["eval_interval"] < 1 or settings["checkpoint_interval"] < 1:
        raise ValueError("Evaluation and checkpoint intervals must be positive.")
    if settings["eval_batches"] < 1:
        raise ValueError("eval_batches must be at least 1.")
    if settings["tokenizer_training_mib"] < 1:
        raise ValueError("tokenizer_training_mib must be at least 1.")
    if settings["batch_size"] < 1 or settings["max_train_tokens"] < 0:
        raise ValueError("batch_size must be positive and max_train_tokens non-negative.")
    if settings["vocab_size"] < 260:
        raise ValueError("vocab_size must be at least 260 for the byte-level tokenizer.")
    if settings["architecture"] not in {"mlp", "adaptive"}:
        raise ValueError("architecture must be 'mlp' or 'adaptive'.")
    if not 1 <= settings["adaptive_input_dim"] <= settings["n_embd"]:
        raise ValueError("adaptive_input_dim must be between 1 and n_embd.")
    if settings["continuation_steps"] != 0:
        raise ValueError(
            "Continuation schedules can only be started when resuming a checkpoint."
        )
    if settings["continuation_min_learning_rate"] <= 0:
        raise ValueError("continuation_min_learning_rate must be positive.")

    model_config = GPTConfig(
        vocab_size=settings["vocab_size"],
        block_size=settings["block_size"],
        n_layer=settings["n_layer"],
        n_head=settings["n_head"],
        n_embd=settings["n_embd"],
        dropout=settings["dropout"],
    )
    return {
        "model": model_config.to_dict(),
        "training": settings,
        "data_dir": str(data_dir.resolve()),
        "cache_dir": str(cache_dir.resolve()),
        "train_tokens": str((cache_dir / "train.bin").resolve()),
        "validation_tokens": str((cache_dir / "validation.bin").resolve()),
        "tokenizer_path": str((cache_dir / "tokenizer.json").resolve()),
        "created_at": datetime.now().astimezone().isoformat(),
    }


def _prepare_token_files(
    config: dict[str, Any],
    resume: bool,
) -> None:
    tokenizer_path = Path(config["tokenizer_path"])
    train_jsonl = Path(config["data_dir"]) / "train.jsonl"
    train_tokens_path = Path(config["train_tokens"])
    validation_tokens_path = Path(config["validation_tokens"])
    cache_dir = Path(config["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    if tokenizer_path.exists():
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    else:
        print(
            "Training the byte-level tokenizer from the training split "
            f"(up to {config['training']['tokenizer_training_mib']} MiB).",
            flush=True,
        )
        tokenizer = train_tokenizer(
            train_jsonl,
            tokenizer_path,
            config["training"]["vocab_size"],
            config["training"]["tokenizer_training_mib"],
        )
    actual_vocab_size = len(tokenizer.get_vocab())
    if resume and actual_vocab_size != config["model"]["vocab_size"]:
        raise ValueError(
            "Saved tokenizer vocabulary does not match the model configuration."
        )
    if (
        not resume
        and actual_vocab_size > config["training"]["vocab_size"]
    ):
        raise ValueError(
            f"Cached tokenizer has {actual_vocab_size} entries, exceeding this "
            f"run's requested vocabulary size {config['training']['vocab_size']}. "
            "Choose a new --cache-dir."
        )
    config["model"]["vocab_size"] = actual_vocab_size
    max_tokens = config["training"]["max_train_tokens"]
    if not train_tokens_path.exists():
        train_count = encode_jsonl(
            train_jsonl,
            train_tokens_path,
            tokenizer,
            max_tokens,
        )
        print(f"Encoded {train_count:,} training tokens.", flush=True)
    if not validation_tokens_path.exists():
        validation_count = encode_jsonl(
            Path(config["data_dir"]) / "validation.jsonl",
            validation_tokens_path,
            tokenizer,
            max_tokens,
        )
        print(f"Encoded {validation_count:,} validation tokens.", flush=True)
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer was not saved to {tokenizer_path}.")


def _resume_config(
    checkpoint_path: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config_path = checkpoint_path.parent / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Run configuration not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = DEFAULTS.copy()
    settings.update(config["training"])
    original_settings = settings.copy()
    overridable_settings = {
        "max_steps",
        "continuation_steps",
        "continuation_min_learning_rate",
    }
    for key, requested_value in _requested_settings(args).items():
        if key not in overridable_settings and requested_value != settings[key]:
            raise ValueError(
                f"Cannot change {key} while resuming; this run uses "
                f"{settings[key]!r}."
            )
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        settings["max_steps"] = args.max_steps
    if args.continuation_steps is not None:
        if args.continuation_steps < 0:
            raise ValueError("continuation_steps must be non-negative.")
        settings["continuation_steps"] = args.continuation_steps
    if args.continuation_min_learning_rate is not None:
        if args.continuation_min_learning_rate <= 0:
            raise ValueError("continuation_min_learning_rate must be positive.")
        settings["continuation_min_learning_rate"] = (
            args.continuation_min_learning_rate
        )

    continuation_schedule = config.get("continuation_schedule")
    if continuation_schedule is not None:
        if (
            args.continuation_steps is not None
            and args.continuation_steps
            != continuation_schedule["end_step"]
            - continuation_schedule["start_step"]
        ):
            raise ValueError(
                "The saved continuation duration cannot be changed while resuming."
            )
        if (
            args.continuation_min_learning_rate is not None
            and args.continuation_min_learning_rate
            != continuation_schedule["end_learning_rate"]
        ):
            raise ValueError(
                "The saved continuation end rate cannot be changed while resuming."
            )
        if settings["max_steps"] != continuation_schedule["end_step"]:
            raise ValueError(
                "This continuation schedule ends at step "
                f"{continuation_schedule['end_step']}; max_steps must match it."
            )
    elif settings["max_steps"] > original_settings["max_steps"]:
        if settings["continuation_steps"] <= 0:
            raise ValueError(
                "Increasing max_steps requires --continuation-steps to preserve "
                "a smooth learning-rate schedule."
            )
        if args.max_steps is None:
            raise ValueError(
                "--max-steps is required when starting a continuation schedule."
            )
    elif settings["continuation_steps"] > 0:
        raise ValueError(
            "A continuation schedule requires --max-steps to exceed the "
            "checkpoint's original training target."
        )
    return config, settings, original_settings


def train(args: argparse.Namespace) -> Path:
    resume_checkpoint = args.resume
    original_settings: dict[str, Any] | None = None
    if resume_checkpoint is not None:
        resume_checkpoint = resume_checkpoint.resolve()
        config, settings, original_settings = _resume_config(resume_checkpoint, args)
        run_dir = resume_checkpoint.parent
        data_dir = Path(config["data_dir"])
        if not (data_dir / "train.jsonl").exists() or not (
            data_dir / "validation.jsonl"
        ).exists():
            raise FileNotFoundError(
                f"Both data splits are required to resume from {data_dir}."
            )
        device = _device_from_args(args.device)
        checkpoint = torch.load(
            resume_checkpoint,
            map_location=device,
            weights_only=False,
        )
    else:
        data_dir = (args.data_dir or Path("data/fineweb_edu")).resolve()
        output_dir = (args.output_dir or Path("checkpoints")).resolve()
        target_text_gib = (
            args.target_text_gib
            if args.target_text_gib is not None
            else DEFAULTS["target_text_gib"]
        )
        _ensure_data(data_dir, target_text_gib)
        run_dir = output_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        cache_root = args.cache_dir or Path("tokenized-cache")
        data_key = hashlib.sha256(
            str(data_dir.resolve()).encode("utf-8")
        ).hexdigest()[:10]
        tokenizer_settings = (
            f"{data_key}-bpe-v{args.vocab_size or DEFAULTS['vocab_size']}"
            f"-sample{args.tokenizer_training_mib or DEFAULTS['tokenizer_training_mib']}MiB"
        )
        cache_dir = (cache_root / tokenizer_settings).resolve()
        config = _new_run_config(data_dir, cache_dir, args)
        run_dir.mkdir(parents=True, exist_ok=False)
        settings = config["training"]
        device = _device_from_args(args.device)
        checkpoint = None

    _prepare_token_files(config, resume_checkpoint is not None)
    model_config = GPTConfig(**config["model"])
    if settings["architecture"] == "adaptive":
        model = AdaptiveGPT(
            model_config,
            adaptive_input_dim=settings["adaptive_input_dim"],
        ).to(device)
    else:
        model = SmallGPT(model_config).to(device)
    print(
        f"Model: {model.parameter_count():,} parameters | device: {device} | "
        f"architecture: {settings['architecture']} | "
        f"train data: {config['data_dir']}",
        flush=True,
    )

    train_tokens = np.memmap(
        config["train_tokens"],
        dtype=np.uint16,
        mode="r",
    )
    validation_tokens = np.memmap(
        config["validation_tokens"],
        dtype=np.uint16,
        mode="r",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        betas=(0.9, 0.95),
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_rng = np.random.default_rng(settings["seed"])
    validation_rng = np.random.default_rng(settings["seed"] + 1)
    start_step = 0
    best_validation_loss = float("inf")
    continuation_schedule = config.get("continuation_schedule")

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_step = int(checkpoint["step"])
        best_validation_loss = float(checkpoint["best_validation_loss"])
        train_rng.bit_generator.state = checkpoint["train_rng_state"]
        validation_rng.bit_generator.state = checkpoint["validation_rng_state"]
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_rng_state_all"]]
            )
        random.setstate(checkpoint["python_rng_state"])
        if continuation_schedule is None and settings["continuation_steps"] > 0:
            if settings["continuation_steps"] != settings["max_steps"] - start_step:
                raise ValueError(
                    "--continuation-steps must equal max_steps minus the "
                    f"checkpoint step ({settings['max_steps'] - start_step})."
                )
            if original_settings is None:
                raise RuntimeError("Original learning-rate settings were not loaded.")
            start_learning_rate = learning_rate_at(start_step, original_settings)
            end_learning_rate = settings["continuation_min_learning_rate"]
            if end_learning_rate >= start_learning_rate:
                raise ValueError(
                    "Continuation end learning rate must be below the checkpoint's "
                    f"current rate ({start_learning_rate:g})."
                )
            continuation_schedule = {
                "start_step": start_step,
                "end_step": settings["max_steps"],
                "start_learning_rate": start_learning_rate,
                "end_learning_rate": end_learning_rate,
            }
            config["continuation_schedule"] = continuation_schedule
        print(f"Resuming at step {start_step}.", flush=True)

    config["training"] = settings
    write_config(run_dir / "config.json", config)
    metrics_path = run_dir / "metrics.csv"
    is_new_metrics_file = not metrics_path.exists()
    with metrics_path.open("a", newline="", encoding="utf-8") as metrics_file:
        metrics_writer = csv.writer(metrics_file)
        if is_new_metrics_file:
            metrics_writer.writerow(
                ["step", "train_loss", "validation_loss", "learning_rate", "elapsed_seconds"]
            )
        start_time = time.perf_counter()
        model.train()
        for step in range(start_step + 1, settings["max_steps"] + 1):
            if continuation_schedule is None:
                learning_rate = learning_rate_at(step, settings)
            else:
                learning_rate = continuation_lr_at(
                    step,
                    continuation_schedule,
                )
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate
            inputs, targets = get_batch(
                train_tokens,
                settings["batch_size"],
                settings["block_size"],
                device,
                train_rng,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                _, loss = model(inputs, targets)
            if loss is None:
                raise RuntimeError("Model did not return a training loss.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            should_evaluate = (
                step % settings["eval_interval"] == 0
                or step == settings["max_steps"]
            )
            if should_evaluate:
                train_loss, validation_loss = estimate_loss(
                    model,
                    train_tokens,
                    validation_tokens,
                    settings,
                    device,
                    train_rng,
                    validation_rng,
                    use_amp,
                )
                elapsed = time.perf_counter() - start_time
                metrics_writer.writerow(
                    [step, train_loss, validation_loss, learning_rate, elapsed]
                )
                metrics_file.flush()
                print(
                    f"step {step}/{settings['max_steps']} | "
                    f"train loss {train_loss:.4f} | "
                    f"validation loss {validation_loss:.4f} | "
                    f"{elapsed:.1f}s",
                    flush=True,
                )
                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    atomic_torch_save(
                        {
                            "model_state_dict": model_state_on_cpu(model),
                            "model_config": model_config.to_dict(),
                            "validation_loss": validation_loss,
                            "step": step,
                        },
                        run_dir / "best.pt",
                    )

            if (
                step % settings["checkpoint_interval"] == 0
                or step == settings["max_steps"]
            ):
                atomic_torch_save(
                    {
                        "model_state_dict": model_state_on_cpu(model),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "step": step,
                        "best_validation_loss": best_validation_loss,
                        "train_rng_state": train_rng.bit_generator.state,
                        "validation_rng_state": validation_rng.bit_generator.state,
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state_all": (
                            torch.cuda.get_rng_state_all() if use_amp else []
                        ),
                        "python_rng_state": random.getstate(),
                    },
                    run_dir / "last.pt",
                )

    if not (run_dir / "best.pt").exists():
        raise RuntimeError("Training ended without producing a best model checkpoint.")
    print(f"Best model: {run_dir / 'best.pt'}", flush=True)
    print(f"Training metrics: {metrics_path}", flush=True)
    return run_dir


def main() -> None:
    args = parse_args()
    random.seed(args.seed if args.seed is not None else DEFAULTS["seed"])
    np.random.seed(args.seed if args.seed is not None else DEFAULTS["seed"])
    torch.manual_seed(args.seed if args.seed is not None else DEFAULTS["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            args.seed if args.seed is not None else DEFAULTS["seed"]
        )
    try:
        train(args)
    except KeyboardInterrupt:
        print(
            "\nInterrupted. Completed tokenization batches are saved. "
            "Re-run the same command to continue tokenization; if training had "
            "started, resume from the latest last.pt checkpoint when available.",
            flush=True,
        )
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
