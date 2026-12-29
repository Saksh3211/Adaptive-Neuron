import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from Adaptive.model import AdaptiveGPT
from MLP.model import GPTConfig, SmallGPT


def generate(
    checkpoint_path: Path,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    device_choice: str,
    tokenizer_override: Path | None = None,
) -> str:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative.")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive.")
    if device_choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
    device = torch.device(
        "cuda"
        if device_choice == "cuda"
        or (device_choice == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    run_dir = checkpoint_path.resolve().parent
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Run configuration not found: {config_path}")
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    tokenizer_path = tokenizer_override or Path(run_config["tokenizer_path"])
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    architecture = run_config["training"].get("architecture", "mlp")
    if architecture == "adaptive":
        model = AdaptiveGPT(
            GPTConfig(**checkpoint["model_config"]),
            adaptive_input_dim=run_config["training"]["adaptive_input_dim"],
        ).to(device)
    elif architecture == "mlp":
        model = SmallGPT(GPTConfig(**checkpoint["model_config"])).to(device)
    else:
        raise ValueError(f"Unsupported saved architecture: {architecture}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    bos_id = tokenizer.token_to_id("<|bos|>")
    if bos_id is None:
        raise RuntimeError("Tokenizer is missing its BOS token.")
    prompt_ids = tokenizer.encode(prompt).ids
    if not prompt_ids:
        prompt_ids = [bos_id]
    token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            context = token_ids[:, -model.config.block_size :]
            logits, _ = model(context)
            next_logits = logits[:, -1, :] / temperature
            if top_k is not None:
                k = min(top_k, next_logits.shape[-1])
                threshold = torch.topk(next_logits, k).values[:, [-1]]
                next_logits = next_logits.masked_fill(next_logits < threshold, -float("inf"))
            probabilities = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            token_ids = torch.cat((token_ids, next_token), dim=1)
            eos_id = tokenizer.token_to_id("<|eos|>")
            if eos_id is not None and int(next_token.item()) == eos_id:
                break
    return tokenizer.decode(token_ids[0].tolist(), skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained small LLM.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    print(
        generate(
            args.checkpoint,
            args.prompt,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.device,
            args.tokenizer,
        )
    )


if __name__ == "__main__":
    main()
