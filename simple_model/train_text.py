import argparse
import csv
import copy
import json
import math
import platform
import random
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

from shared_model import (
    ClassificationMonitor,
    EpochMetrics,
    create_adaptive_classifier,
    evaluate_classifier,
    parameter_count,
    train_classifier_epoch,
)

TRAINING_PHRASE_ANCHORS = ("hi", "how are you")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a tiny adaptive-neuron chat-intent classifier and reply "
            "to simple phrases."
        )
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).with_name("text_dataset.json"),
    )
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
    parser.add_argument(
        "--no-chat",
        action="store_true",
        help="Stop after training instead of starting the interactive chat.",
    )
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.learning_rate <= 0
        or args.weight_decay < 0
        or args.patience < 1
    ):
        parser.error(
            "epochs, batch-size, and patience must be positive; learning-rate "
            "must be positive; weight-decay must be non-negative"
        )
    return args


def read_dataset(
    dataset_path: Path,
) -> tuple[list[str], list[str], dict[str, list[str]], str]:
    document = json.loads(dataset_path.read_text(encoding="utf-8"))
    intents = document.get("intents")
    if not isinstance(intents, list) or len(intents) < 2:
        raise ValueError("Dataset must define at least two intents")

    utterances: list[str] = []
    labels: list[str] = []
    responses: dict[str, list[str]] = {}
    seen_examples: set[str] = set()
    for intent in intents:
        name = intent.get("name")
        examples = intent.get("examples")
        intent_responses = intent.get("responses")
        if not isinstance(name, str) or not name:
            raise ValueError("Each intent must have a non-empty name")
        if name in responses:
            raise ValueError(f"Duplicate intent name: {name}")
        if (
            not isinstance(examples, list)
            or len(examples) < 4
            or not all(isinstance(example, str) and example.strip() for example in examples)
        ):
            raise ValueError(f"Intent {name!r} needs at least four non-empty examples")
        if (
            not isinstance(intent_responses, list)
            or not intent_responses
            or not all(
                isinstance(response, str) and response.strip()
                for response in intent_responses
            )
        ):
            raise ValueError(f"Intent {name!r} needs at least one response")

        for example in examples:
            normalized = example.strip().casefold()
            if normalized in seen_examples:
                raise ValueError(f"Duplicate example phrase: {example}")
            seen_examples.add(normalized)
            utterances.append(example.strip())
            labels.append(name)
        responses[name] = intent_responses

    fallback = document.get("fallback_reply")
    if not isinstance(fallback, str) or not fallback.strip():
        raise ValueError("Dataset must define a non-empty fallback_reply")
    return utterances, labels, responses, fallback


def vectorize_splits(
    utterances: list[str],
    labels: list[str],
    seed: int,
    device: torch.device,
    training_phrase_anchors: tuple[str, ...],
) -> tuple[
    dict[str, tuple[torch.Tensor, torch.Tensor]],
    CountVectorizer,
    list[str],
]:
    class_names = sorted(set(labels))
    class_to_index = {name: index for index, name in enumerate(class_names)}
    encoded_labels = np.asarray(
        [class_to_index[label] for label in labels],
        dtype=np.int64,
    )
    indices = np.arange(len(utterances))
    anchor_phrases = {phrase.casefold() for phrase in training_phrase_anchors}
    anchor_indices = np.asarray(
        [
            index
            for index, phrase in enumerate(utterances)
            if phrase.casefold() in anchor_phrases
        ],
        dtype=np.int64,
    )
    missing_anchors = anchor_phrases - {
        phrase.casefold() for phrase in utterances
    }
    if missing_anchors:
        raise ValueError(
            "Training phrase anchors are absent from the dataset: "
            + ", ".join(sorted(missing_anchors))
        )
    split_indices = np.setdiff1d(indices, anchor_indices, assume_unique=True)
    train_validation_indices, test_indices = train_test_split(
        split_indices,
        test_size=0.2,
        random_state=seed,
        stratify=encoded_labels[split_indices],
    )
    train_indices, validation_indices = train_test_split(
        train_validation_indices,
        test_size=0.25,
        random_state=seed + 1,
        stratify=encoded_labels[train_validation_indices],
    )
    train_indices = np.concatenate((train_indices, anchor_indices))

    vectorizer = CountVectorizer(
        binary=True,
        lowercase=True,
        ngram_range=(1, 1),
        token_pattern=r"(?u)\b\w+\b",
    )
    vectorizer.fit([utterances[index] for index in train_indices])

    def convert(
        selected_indices: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selected_text = [utterances[index] for index in selected_indices]
        features = vectorizer.transform(selected_text).toarray().astype(
            np.float32,
            copy=False,
        )
        targets = encoded_labels[selected_indices]
        return (
            torch.as_tensor(features, dtype=torch.float32, device=device),
            torch.as_tensor(targets, dtype=torch.long, device=device),
        )

    return (
        {
            "train": convert(train_indices),
            "validation": convert(validation_indices),
            "test": convert(test_indices),
        },
        vectorizer,
        class_names,
    )


def chat(
    model: torch.nn.Module,
    vectorizer: CountVectorizer,
    class_names: list[str],
    responses: dict[str, list[str]],
    fallback_reply: str,
    device: torch.device,
    seed: int,
) -> None:
    chooser = random.Random(seed)
    print(
        "\nChat with the tiny model. Try 'hi' or 'how are you'. "
        "Type 'quit' to stop."
    )
    while True:
        try:
            message = input("You: ").strip()
        except EOFError:
            break
        if message.casefold() in {"quit", "exit"}:
            break
        if not message:
            continue

        features = vectorizer.transform([message]).toarray().astype(
            np.float32,
            copy=False,
        )
        if not np.any(features):
            print(f"Model: {fallback_reply}")
            continue
        inputs = torch.as_tensor(features, dtype=torch.float32, device=device)
        model.eval()
        with torch.no_grad():
            probabilities = torch.softmax(model(inputs), dim=1)[0]
            confidence, predicted_index = probabilities.max(dim=0)
        confidence_value = float(confidence.item())
        intent = class_names[int(predicted_index.item())]
        reply = chooser.choice(responses[intent])
        print(
            f"Model: {reply} "
            f"(intent {intent}, confidence {confidence_value:.2f})"
        )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = args.output_dir / datetime.now().strftime("chat_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    live_plot = not args.no_live_plot

    utterances, labels, responses, fallback_reply = read_dataset(args.dataset)
    data, vectorizer, class_names = vectorize_splits(
        utterances,
        labels,
        args.seed,
        device,
        training_phrase_anchors=TRAINING_PHRASE_ANCHORS,
    )
    model = create_adaptive_classifier(
        input_dim=len(vectorizer.vocabulary_),
        class_count=len(class_names),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    shuffle_generator = torch.Generator(device=device).manual_seed(args.seed + 10_000)
    monitor = ClassificationMonitor("Tiny adaptive chat-intent model", live_plot)

    config = {
        "task": "tiny chat intent classification with canned replies",
        "dataset_name": "tiny_chat_intents",
        "dataset_path": str(args.dataset.resolve()),
        "intent_names": class_names,
        "examples_per_intent": {
            name: labels.count(name) for name in class_names
        },
        "split_sizes": {
            name: len(split[0]) for name, split in data.items()
        },
        "training_phrase_anchors": list(TRAINING_PHRASE_ANCHORS),
        "architecture": "one AdaptiveLogicalNeuron logit per intent",
        "text_features": "binary word counts; vocabulary learned from training utterances",
        "vocabulary_size": len(vectorizer.vocabulary_),
        "parameter_count": parameter_count(model),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "early_stopping_patience": args.patience,
        "seed": args.seed,
        "device": str(device),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "scikit_learn_version": sklearn.__version__,
        "matplotlib_version": matplotlib.__version__,
        "limitation": (
            "This is a tiny intent classifier with preset replies, not a "
            "generative language model or general language understanding system."
        ),
    }
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )
    model_bundle = {
        "vocabulary": vectorizer.vocabulary_,
        "class_names": class_names,
        "responses": responses,
        "fallback_reply": fallback_reply,
        "vectorizer": {
            "binary": True,
            "lowercase": True,
            "ngram_range": [1, 1],
            "token_pattern": r"(?u)\b\w+\b",
        },
    }
    (run_dir / "text_model_config.json").write_text(
        json.dumps(model_bundle, indent=2),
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
    best_validation_loss = math.inf
    best_epoch = 0
    best_model_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    print(
        f"Training on {device}; examples={len(utterances)}; "
        f"intents={', '.join(class_names)}",
        flush=True,
    )
    print(f"Outputs: {run_dir.resolve()}", flush=True)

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
            if validation_loss < best_validation_loss - 1e-4:
                best_validation_loss = validation_loss
                best_epoch = epoch
                best_model_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(
                    f"Early stopping at epoch {epoch}; "
                    f"best validation loss was at epoch {best_epoch}.",
                    flush=True,
                )
                break

    if best_model_state is None:
        raise RuntimeError("Training ended without a finite validation checkpoint")
    model.load_state_dict(best_model_state)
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
        "best_epoch": best_epoch,
        "final_train_cross_entropy": history[-1].train_cross_entropy,
        "final_validation_cross_entropy": history[-1].validation_cross_entropy,
        "model_state": str((run_dir / "model_state.pt").resolve()),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(
        f"\nTest accuracy={test_accuracy:.3f}; "
        f"test cross-entropy={test_loss:.4f}; "
        f"training compute={compute_seconds:.1f}s",
        flush=True,
    )
    if not args.no_chat:
        chat(
            model,
            vectorizer,
            class_names,
            responses,
            fallback_reply,
            device,
            args.seed,
        )
    monitor.finish()
    print(f"Saved model and training records to: {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
