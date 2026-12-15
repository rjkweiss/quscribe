"""
Merge a LoRA adapter into its base model, so vLLM can serve it as a plain
model (no LoRA support needed for Qwen3.5's linear-attention layers).

The merged folder gets the base model's processor, chat template and
generation settings, so it is served exactly like the base model.

Usage:
    python tools/finetune/gpu/merge_lora.py --model models/qwen3.5-9b \\
        --adapter runs/qwen9b_lora/final --output models/qwen3.5-9b-lora
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt")
WEIGHT_INDEX_NAMES = ("model.safetensors.index.json",
                      "pytorch_model.bin.index.json")


def copy_missing_files(base: Path, output: Path) -> list[str]:
    """
    Copy the base folder's non-weight files that the merged folder lacks
    (chat template, tokenizer and processor settings, generation config).

    Args:
        base: The base model folder.
        output: The merged model folder.

    Returns:
        list[str]: Names of the copied files.
    """
    copied = []
    for path in sorted(base.iterdir()):
        if not path.is_file() or (output / path.name).exists():
            continue
        if path.suffix in WEIGHT_SUFFIXES or path.name in WEIGHT_INDEX_NAMES:
            continue
        shutil.copy2(path, output / path.name)
        copied.append(path.name)
    return copied


def weight_prefixes(output: Path) -> set[str]:
    """
    List the top-level weight-name prefixes in the merged checkpoint.

    Args:
        output: The merged model folder.

    Returns:
        set[str]: E.g. {"lm_head", "model.language_model", "model.visual"}.
    """
    from safetensors import safe_open

    prefixes = set()
    for path in output.glob("*.safetensors"):
        with safe_open(path, "pt") as handle:
            for key in handle.keys():
                parts = key.split(".")
                prefixes.add(".".join(parts[:2]) if parts[0] == "model"
                             else parts[0])
    return prefixes


def main() -> None:
    """
    Merge, save, and report what was written.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--model", type=Path, required=True,
                        help="base model folder")
    parser.add_argument("--adapter", type=Path, required=True,
                        help="adapter folder (e.g. runs/x/final)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available()
                        else "cpu")
    arguments = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    base = AutoModelForImageTextToText.from_pretrained(
        arguments.model, dtype=torch.bfloat16,
        device_map={"": arguments.device},
    )
    merged = PeftModel.from_pretrained(base, arguments.adapter)
    merged = merged.merge_and_unload()
    arguments.output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(arguments.output, max_shard_size="5GB")
    AutoProcessor.from_pretrained(arguments.model).save_pretrained(
        arguments.output
    )
    copied = copy_missing_files(arguments.model, arguments.output)
    print(f"Merged model written to {arguments.output}")
    print("Copied from base:", ", ".join(copied) or "nothing")
    print("Weight prefixes:", ", ".join(sorted(weight_prefixes(
        arguments.output))))


if __name__ == "__main__":
    main()
