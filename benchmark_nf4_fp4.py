#!/usr/bin/env python3
"""Reproducible NF4 vs FP4 4-bit inference benchmark using bitsandbytes.

Example:
  python benchmark_nf4_fp4.py --quant-type nf4 --output results_nf4.json
  python benchmark_nf4_fp4.py --quant-type fp4 --output results_fp4.json

Run each format in a fresh process on the same GPU. The script intentionally
requires CUDA so that CPU fallback cannot silently invalidate latency/VRAM data.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import transformers
import bitsandbytes as bnb
import accelerate
import datasets
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_DEFAULT = "facebook/opt-1.3b"
DATASET_NAME = "wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"

PROMPTS = [
    "The history of science is a record of how people have tried to understand the natural world.",
    "A language model predicts the next token based on the previous tokens in a sequence.",
    "Climate systems are influenced by interactions between the atmosphere, oceans, land, and ice.",
    "In computer science, an algorithm is a finite sequence of well-defined instructions.",
    "The development of modern computing has changed communication, research, and education.",
    "Neural networks learn patterns in data by adjusting their parameters during optimization.",
    "A good scientific experiment changes one factor at a time and controls other variables.",
    "The purpose of data compression is to represent information using fewer bits.",
]


def gib(value: int) -> float:
    return value / (1024 ** 3)


def evaluate_perplexity(model, tokenizer, device: torch.device, max_eval_tokens: int) -> tuple[float, int]:
    """Compute sliding-window perplexity on the WikiText-2 raw test split."""
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split="test")
    text = "\n\n".join(line for line in dataset["text"] if line.strip())
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded.input_ids
    if max_eval_tokens > 0:
        input_ids = input_ids[:, :max_eval_tokens]

    seq_len = input_ids.shape[1]
    max_context = int(getattr(model.config, "max_position_embeddings", 2048))
    max_length = min(1024, max_context)
    stride = min(512, max_length)
    if max_length < 2:
        raise RuntimeError(f"Model context window is too small: {max_length}")

    total_nll = 0.0
    total_tokens = 0
    previous_end = 0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        target_len = end - previous_end
        batch_ids = input_ids[:, begin:end].to(device)
        labels = batch_ids.clone()
        if target_len < labels.shape[1]:
            labels[:, :-target_len] = -100

        with torch.inference_mode():
            outputs = model(input_ids=batch_ids, labels=labels, use_cache=False)

        # CausalLM loss shifts labels by one token internally.
        valid_tokens = int((labels[:, 1:] != -100).sum().item())
        total_nll += float(outputs.loss.item()) * valid_tokens
        total_tokens += valid_tokens
        previous_end = end

        if end == seq_len:
            break

    if total_tokens == 0:
        raise RuntimeError("No valid tokens were scored for perplexity")
    return math.exp(total_nll / total_tokens), total_tokens


def benchmark_generation(model, tokenizer, device: torch.device, warmup: int, repeats: int,
                         prompt_length: int, new_tokens: int) -> dict:
    """Measure request latency and generated-token throughput at batch size 1."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    batches = []
    for prompt in PROMPTS:
        batch = tokenizer(
            prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=prompt_length,
        )
        batches.append({key: value.to(device) for key, value in batch.items()})

    model.config.use_cache = True
    durations = []
    generated_total = 0

    for index in range(warmup + repeats):
        batch = batches[index % len(batches)]
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                **batch,
                do_sample=False,
                use_cache=True,
                min_new_tokens=new_tokens,
                max_new_tokens=new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start

        if index >= warmup:
            durations.append(elapsed)
            generated_total += int(output_ids.shape[1] - batch["input_ids"].shape[1])

    total_time = sum(durations)
    return {
        "latency_ms_p50": statistics.median(durations) * 1000,
        "latency_ms_mean": statistics.mean(durations) * 1000,
        "tokens_per_second": generated_total / total_time if total_time else None,
        "requests_measured": repeats,
        "prompt_length_tokens": prompt_length,
        "new_tokens_per_request": new_tokens,
        "batch_size": 1,
        "warmup_requests": warmup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NF4 vs FP4 inference benchmark")
    parser.add_argument("--quant-type", choices=["nf4", "fp4"], required=True)
    parser.add_argument("--model", default=MODEL_DEFAULT)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-eval-tokens", type=int, default=200_000,
                        help="Maximum WikiText test tokens; 0 means use the full test split")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=64)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU is required for this benchmark. No CPU fallback is performed, "
            "because CPU timings are not comparable to GPU inference timings."
        )

    device = torch.device("cuda:0")
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.cuda.empty_cache()

    # Keep every setting identical except bnb_4bit_quant_type.
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=args.quant_type,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant_config,
        dtype=torch.float16,
        device_map={"": 0},
    )
    model.eval()

    loaded_allocated = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    perplexity, eval_tokens = evaluate_perplexity(
        model, tokenizer, device, args.max_eval_tokens
    )
    generation = benchmark_generation(
        model, tokenizer, device,
        warmup=args.warmup,
        repeats=args.repeats,
        prompt_length=args.prompt_length,
        new_tokens=args.new_tokens,
    )
    torch.cuda.synchronize(device)

    result = {
        "format": args.quant_type.upper(),
        "model": args.model,
        "model_revision_commit": getattr(model.config, "_commit_hash", None),
        "dataset": f"{DATASET_NAME}/{DATASET_CONFIG}:test",
        "metrics": {
            "perplexity": perplexity,
            "perplexity_tokens": eval_tokens,
            **generation,
            "vram_model_loaded_allocated_gib": gib(loaded_allocated),
            "vram_peak_allocated_gib": gib(torch.cuda.max_memory_allocated(device)),
            "vram_peak_reserved_gib": gib(torch.cuda.max_memory_reserved(device)),
        },
        "environment": {
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_memory_gib": gib(torch.cuda.get_device_properties(device).total_memory),
            "cuda_runtime": torch.version.cuda,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "bitsandbytes": bnb.__version__,
            "accelerate": accelerate.__version__,
            "datasets": datasets.__version__,
            "compute_dtype": "float16",
            "double_quant": False,
        },
    }

    output_path = Path(args.output or f"results_{args.quant_type}.json")
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nSaved: {output_path.resolve()}")


if __name__ == "__main__":
    main()
