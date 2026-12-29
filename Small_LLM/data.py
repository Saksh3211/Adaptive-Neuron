import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"
DATASET_LICENSE = "ODC-BY"
GIB = 1024**3


def _write_record(file_handle: Any, text: str, record: dict[str, Any]) -> None:
    json.dump(
        {
            "text": text,
            "id": record.get("id"),
            "url": record.get("url"),
        },
        file_handle,
        ensure_ascii=False,
    )
    file_handle.write("\n")


def download_fineweb_edu(
    output_dir: Path,
    target_text_gib: float,
    validation_every_documents: int = 100,
) -> dict[str, Any]:
    if target_text_gib <= 0:
        raise ValueError("target_text_gib must be positive")
    if validation_every_documents < 2:
        raise ValueError("validation_every_documents must be at least 2")

    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    if train_path.exists() or validation_path.exists():
        raise FileExistsError(
            f"Training data already exists in {output_dir}; choose another directory "
            "or remove only those data files before downloading again."
        )

    from datasets import load_dataset

    output_dir.mkdir(parents=True, exist_ok=True)
    train_partial = output_dir / "train.jsonl.partial"
    validation_partial = output_dir / "validation.jsonl.partial"
    target_bytes = int(target_text_gib * GIB)
    text_bytes = 0
    document_count = 0
    train_documents = 0
    validation_documents = 0
    next_progress_bytes = 128 * 1024**2

    print(
        f"Streaming {DATASET_ID}/{DATASET_CONFIG} until about "
        f"{target_text_gib:.2f} GiB of UTF-8 text is collected.",
        flush=True,
    )
    dataset = load_dataset(
        DATASET_ID,
        name=DATASET_CONFIG,
        split="train",
        streaming=True,
    )
    with (
        train_partial.open("w", encoding="utf-8") as train_file,
        validation_partial.open("w", encoding="utf-8") as validation_file,
    ):
        records: Iterator[dict[str, Any]] = iter(dataset)
        for record in records:
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                continue

            current_size = len(text.encode("utf-8"))
            if document_count % validation_every_documents == 0:
                _write_record(validation_file, text, record)
                validation_documents += 1
            else:
                _write_record(train_file, text, record)
                train_documents += 1
            text_bytes += current_size
            document_count += 1

            if text_bytes >= next_progress_bytes:
                print(
                    f"Collected {text_bytes / GIB:.2f} GiB of text "
                    f"from {document_count:,} documents.",
                    flush=True,
                )
                next_progress_bytes += 128 * 1024**2
            if text_bytes >= target_bytes:
                break

    if train_documents == 0 or validation_documents == 0:
        raise RuntimeError(
            "The stream ended before both training and validation files were populated."
        )

    os.replace(train_partial, train_path)
    os.replace(validation_partial, validation_path)
    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "dataset_license_metadata": DATASET_LICENSE,
        "dataset_card": f"https://huggingface.co/datasets/{DATASET_ID}",
        "text_bytes_collected": text_bytes,
        "target_text_gib": target_text_gib,
        "documents_collected": document_count,
        "train_documents": train_documents,
        "validation_documents": validation_documents,
        "validation_sampling": (
            f"every {validation_every_documents}th source document"
        ),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(
        f"Saved {train_documents:,} training and "
        f"{validation_documents:,} validation documents to {output_dir.resolve()}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a bounded text subset from FineWeb-Edu."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/fineweb_edu"))
    parser.add_argument("--target-text-gib", type=float, default=2.0)
    parser.add_argument("--validation-every-documents", type=int, default=100)
    args = parser.parse_args()
    download_fineweb_edu(
        args.output_dir,
        args.target_text_gib,
        args.validation_every_documents,
    )


if __name__ == "__main__":
    main()
