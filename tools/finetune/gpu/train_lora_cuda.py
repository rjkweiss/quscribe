"""
Fine-tune the Diagram Parser's model with LoRA on an NVIDIA GPU.

This is the GPU counterpart of train_mlx.py. It reads the same data
(make_training_data.py's train.jsonl / validation.jsonl), builds the prompt
exactly as the model will see it at inference (system prompt, figure, user
text, thinking off), and trains only on the answer.

It can be stopped and resumed: every ``--save-every`` steps, on reaching
``--max-minutes``, and on Ctrl-C or SIGTERM it saves the adapter plus the
optimizer, schedule and data position to ``<output>/checkpoint``. Running
the same command again continues from there.

Output folder::

    checkpoint/            adapter + trainer_state.pt (for resuming)
    snapshots/step_NNNNN/  adapter at each save (learning curve)
    final/                 adapter when training finished
    progress.jsonl         loss, learning rate, speed, memory, validation
    run_config.json        the options of the first run

Usage:
    python tools/finetune/gpu/train_lora_cuda.py --model models/qwen3.5-9b \\
        --data data/finetune --output runs/qwen9b_lora --max-minutes 150
"""

from __future__ import annotations

import argparse
import json
import math
import random
import signal
import sys
import time
from pathlib import Path

import torch
from PIL import Image

STATE_FILE = "trainer_state.pt"
# Leaf names of the language model's linear layers in Qwen3.5: full
# attention, Gated DeltaNet (linear attention) and MLP. The vision tower
# uses other names (qkv, proj, linear_fc1/2), so it stays frozen.
LORA_LEAF_NAMES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
    "gate_proj", "up_proj", "down_proj",
)
VISION_MARKERS = ("visual", "vision")
IGNORE_INDEX = -100


def log(message: str) -> None:
    """
    Print a message immediately.

    Args:
        message: The text.
    """
    print(message, flush=True)


def read_rows(path: Path) -> list[dict]:
    """
    Read a training JSONL file.

    Args:
        path: The file.

    Returns:
        list[dict]: The rows.
    """
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def chat_messages(row: dict) -> tuple[list[dict], str]:
    """
    Turn a training row into processor chat messages and the answer.

    Args:
        row: A row with system, user and assistant messages.

    Returns:
        tuple[list[dict], str]: The prompt messages (system, then the user's
            text and figure) and the assistant's answer.
    """
    system, user, assistant = row["messages"]
    # Same shape as the pipeline's requests (openai_model.py): the system
    # prompt as plain text, and the user's text before the figure.
    messages = [
        {"role": "system", "content": system["content"]},
        {"role": "user",
         "content": [{"type": "text", "text": user["content"]},
                     {"type": "image"}]},
    ]
    return messages, assistant["content"]


def end_of_turn(processor) -> str:
    """
    Find the token that ends an assistant turn.

    Args:
        processor: The model's processor.

    Returns:
        str: ``<|im_end|>`` for Qwen, else the tokenizer's EOS token.
    """
    tokenizer = processor.tokenizer
    if "<|im_end|>" in tokenizer.get_vocab():
        return "<|im_end|>"
    return tokenizer.eos_token


def encode_example(
    processor, row: dict, image_root: Path, max_length: int
) -> dict | None:
    """
    Build model inputs and labels for one row.

    The prompt is rendered with the generation prompt and thinking off,
    exactly as at inference; the answer and end-of-turn token follow it.
    Only those answer tokens carry loss.

    Args:
        processor: The model's processor.
        row: The training row.
        image_root: Folder that the row's image path is relative to.
        max_length: Longest sequence to train on; longer rows are skipped.

    Returns:
        dict | None: Tensors for the model (with ``labels``), or None if the
            row is too long.
    """
    messages, answer = chat_messages(row)
    image = Image.open(image_root / row["images"][0]).convert("RGB")
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full = prompt + answer + end_of_turn(processor)
    prompt_inputs = processor(text=[prompt], images=[image],
                              return_tensors="pt")
    inputs = processor(text=[full], images=[image], return_tensors="pt")
    input_ids = inputs["input_ids"][0]
    if input_ids.shape[0] > max_length:
        return None

    prompt_ids = prompt_inputs["input_ids"][0]
    shared = min(prompt_ids.shape[0], input_ids.shape[0])
    mismatch = (prompt_ids[:shared] != input_ids[:shared]).nonzero()
    prompt_length = int(mismatch[0]) if mismatch.numel() else shared
    labels = input_ids.clone()
    labels[:prompt_length] = IGNORE_INDEX
    inputs["labels"] = labels.unsqueeze(0)
    return dict(inputs)


def lora_target_regex(model) -> tuple[str, int]:
    """
    Build a PEFT target pattern for the language model's linear layers.

    Args:
        model: The loaded model.

    Returns:
        tuple[str, int]: A regex matching every targeted module's full name,
            and how many modules it matches.

    Raises:
        SystemExit: If no module matches (an unexpected architecture).
    """
    names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.rsplit(".", 1)[-1] in LORA_LEAF_NAMES
        and not any(marker in name for marker in VISION_MARKERS)
    ]
    if not names:
        sys.exit("No LoRA target layers found; is this a Qwen3.5 model?")
    leaves = "|".join(sorted({name.rsplit(".", 1)[-1] for name in names}))
    pattern = rf"^(?!.*(?:{'|'.join(VISION_MARKERS)})).*\.(?:{leaves})$"
    return pattern, len(names)


def build_model(arguments: argparse.Namespace):
    """
    Load the base model and processor and add LoRA adapters.

    Args:
        arguments: The command-line options.

    Returns:
        tuple: The PEFT model and the processor.
    """
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(arguments.model)
    model = AutoModelForImageTextToText.from_pretrained(
        arguments.model,
        dtype=torch.bfloat16,
        device_map={"": arguments.device},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if arguments.grad_checkpoint:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()

    checkpoint = arguments.output / "checkpoint"
    if (checkpoint / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(
            model, checkpoint, is_trainable=True
        )
        log(f"Loaded adapter from {checkpoint}")
    else:
        pattern, count = lora_target_regex(model)
        log(f"LoRA on {count} language-model layers")
        config = LoraConfig(
            r=arguments.rank,
            lora_alpha=2 * arguments.rank,
            lora_dropout=arguments.dropout,
            target_modules=pattern,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model, processor


def append_progress(output: Path, event: dict) -> None:
    """
    Append one event to progress.jsonl.

    Args:
        output: The run folder.
        event: The event fields.
    """
    event = {"time": round(time.time(), 1), **event}
    with (output / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def epoch_order(count: int, epoch: int, seed: int) -> list[int]:
    """
    Shuffle the training rows the same way every time for a given epoch.

    Args:
        count: Number of rows.
        epoch: The epoch number.
        seed: The run's seed.

    Returns:
        list[int]: Row indices in training order.
    """
    order = list(range(count))
    random.Random(seed * 1000 + epoch).shuffle(order)
    return order


def to_device(inputs: dict, device: str) -> dict:
    """
    Move model inputs to the GPU.

    Args:
        inputs: Tensors from ``encode_example``.
        device: The device.

    Returns:
        dict: The same tensors on the device.
    """
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }


@torch.no_grad()
def validation_loss(model, processor, rows, image_root, arguments) -> float:
    """
    Average answer loss over the validation rows.

    Args:
        model: The model being trained.
        processor: The processor.
        rows: Validation rows (at most ``--val-rows`` are used).
        image_root: Folder the image paths are relative to.
        arguments: The command-line options.

    Returns:
        float: Mean loss, or NaN if no row fit.
    """
    model.eval()
    losses = []
    for row in rows[: arguments.val_rows]:
        example = encode_example(
            processor, row, image_root, arguments.max_length
        )
        if example is None:
            continue
        inputs = to_device(example, arguments.device)
        losses.append(model(**inputs).loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def save_checkpoint(model, optimizer, scheduler, state, output) -> None:
    """
    Save the adapter and everything needed to resume.

    Args:
        model: The PEFT model.
        optimizer: The optimizer.
        scheduler: The learning-rate schedule.
        state: Position in training (epoch, row, step) and RNG state.
        output: The run folder.
    """
    checkpoint = output / "checkpoint"
    model.save_pretrained(checkpoint)
    torch.save({
        **state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else None
        ),
    }, checkpoint / STATE_FILE)
    snapshot = output / "snapshots" / f"step_{state['step']:05d}"
    model.save_pretrained(snapshot)


def parse_arguments() -> argparse.Namespace:
    """
    Read the command-line options.

    Returns:
        argparse.Namespace: The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--model", required=True,
                        help="Hugging Face model folder or id")
    parser.add_argument("--data", type=Path, required=True,
                        help="folder with train.jsonl and validation.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--grad-accum", type=int, default=8,
                        help="examples per optimizer step (batch size 1)")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--save-every", type=int, default=50,
                        help="optimizer steps between checkpoints")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-rows", type=int, default=40)
    parser.add_argument("--max-minutes", type=float, default=0,
                        help="save and stop after this long (0 = no limit)")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="stop after this many steps (0 = all; for tests)")
    parser.add_argument("--seed", type=int, default=6180)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-grad-checkpoint", dest="grad_checkpoint",
                        action="store_false")
    return parser.parse_args()


def main() -> None:
    """
    Train (or resume training) and save the adapter.
    """
    from transformers import get_cosine_schedule_with_warmup

    arguments = parse_arguments()
    arguments.output.mkdir(parents=True, exist_ok=True)
    config_path = arguments.output / "run_config.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(
            {k: str(v) for k, v in vars(arguments).items()}, indent=2
        ) + "\n", encoding="utf-8")

    train_rows = read_rows(arguments.data / "train.jsonl")
    validation_rows = read_rows(arguments.data / "validation.jsonl")
    torch.manual_seed(arguments.seed)
    model, processor = build_model(arguments)
    model.train()

    total_steps = math.ceil(
        len(train_rows) * arguments.epochs / arguments.grad_accum
    )
    if arguments.max_steps:
        total_steps = min(total_steps, arguments.max_steps)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=arguments.learning_rate, weight_decay=0.0
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, arguments.warmup_steps, total_steps
    )
    state = {"epoch": 0, "row": 0, "step": 0, "skipped": 0}
    state_path = arguments.output / "checkpoint" / STATE_FILE
    if state_path.exists():
        saved = torch.load(state_path, weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        if saved.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        state = {key: saved[key] for key in state}
        log(f"Resuming at step {state['step']} of {total_steps} "
            f"(epoch {state['epoch']}, row {state['row']})")
    if state["step"] >= total_steps:
        log("Training already finished.")
        return

    stop_requested = {"flag": False}

    def request_stop(signum, frame):
        stop_requested["flag"] = True
        log("Stop requested: saving at the end of this step.")

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    started = time.monotonic()
    append_progress(arguments.output, {
        "event": "start", "step": state["step"], "total_steps": total_steps,
        "train_rows": len(train_rows),
    })
    image_root = arguments.data
    window_loss, window_tokens, window_start = 0.0, 0, time.monotonic()
    micro = 0
    full_epochs = math.ceil(arguments.epochs)
    finished = False
    while not finished and state["epoch"] < full_epochs:
        order = epoch_order(len(train_rows), state["epoch"], arguments.seed)
        while state["row"] < len(order):
            row = train_rows[order[state["row"]]]
            state["row"] += 1
            example = encode_example(
                processor, row, image_root, arguments.max_length
            )
            if example is None:
                state["skipped"] += 1
                continue
            example = to_device(example, arguments.device)
            loss = model(**example).loss / arguments.grad_accum
            loss.backward()
            window_loss += loss.item() * arguments.grad_accum
            window_tokens += int(example["input_ids"].shape[1])
            micro += 1
            if micro % arguments.grad_accum:
                continue

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            state["step"] += 1
            elapsed = time.monotonic() - window_start
            event = {
                "event": "train", "step": state["step"],
                "total_steps": total_steps, "epoch": state["epoch"],
                "loss": round(window_loss / arguments.grad_accum, 4),
                "lr": scheduler.get_last_lr()[0],
                "tokens_per_second": round(window_tokens / elapsed, 1),
                "seconds_per_step": round(elapsed, 2),
                "peak_memory_gb": round(
                    torch.cuda.max_memory_allocated() / 2**30, 1
                ) if torch.cuda.is_available() else 0.0,
            }
            append_progress(arguments.output, event)
            log(f"step {state['step']}/{total_steps} loss {event['loss']}"
                f" {event['seconds_per_step']}s/step"
                f" mem {event['peak_memory_gb']}GB")
            window_loss, window_tokens, window_start = 0.0, 0, time.monotonic()

            if state["step"] % arguments.eval_every == 0:
                value = validation_loss(
                    model, processor, validation_rows, image_root, arguments
                )
                append_progress(arguments.output, {
                    "event": "validation", "step": state["step"],
                    "val_loss": round(value, 4),
                })
                log(f"validation loss {value:.4f}")

            out_of_time = (
                arguments.max_minutes
                and time.monotonic() - started > arguments.max_minutes * 60
            )
            finished = state["step"] >= total_steps
            if (state["step"] % arguments.save_every == 0 or finished
                    or out_of_time or stop_requested["flag"]):
                save_checkpoint(
                    model, optimizer, scheduler, state, arguments.output
                )
                log(f"saved checkpoint at step {state['step']}")
            if finished:
                break
            if out_of_time or stop_requested["flag"]:
                append_progress(arguments.output, {
                    "event": "stopped", "step": state["step"],
                })
                log("Stopped; run the same command again to resume.")
                return
        if not finished:
            state["epoch"] += 1
            state["row"] = 0

    final = arguments.output / "final"
    model.save_pretrained(final)
    value = validation_loss(
        model, processor, validation_rows, image_root, arguments
    )
    append_progress(arguments.output, {
        "event": "end", "step": state["step"], "val_loss": round(value, 4),
        "skipped_rows": state["skipped"],
    })
    log(f"Finished: adapter in {final} (validation loss {value:.4f}, "
        f"{state['skipped']} rows skipped as too long)")


if __name__ == "__main__":
    main()
