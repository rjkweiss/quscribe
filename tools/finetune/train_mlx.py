"""
Fine-tune the Diagram Parser's model with LoRA on a Mac, in resumable
sessions.

Each call trains for at most ``--minutes`` and then saves, so a long run can
be spread over several nights. The first call fixes the training options in
``<run>/run_config.json``; later calls only continue that run.

A run folder holds::

    run_config.json            the frozen training options
    progress.jsonl             mlx-vlm's training events (loss, memory, ...)
    adapters/                  the latest weights (adapters.safetensors)
    snapshots/iter_NNNNN/      the weights and trainer state at the end of
                               each session; sessions resume from the newest
    snapshots/final/           the weights when the run finished
    stop                       create this file to end a session early

Usage:
    # first session (fixes the options)
    python tools/finetune/train_mlx.py --run runs/qwen4b_lora \\
        --model models/qwen3.5-4b-4bit --data data/finetune --minutes 15

    # every later session
    python tools/finetune/train_mlx.py --run runs/qwen4b_lora --minutes 240

    # where is it?
    python tools/finetune/train_mlx.py --run runs/qwen4b_lora --status

Ctrl-C asks the session to save and stop (it finishes within about one
report, a minute or two). A second Ctrl-C kills it, losing that session.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CONFIG_FILE = "run_config.json"
PROGRESS_FILE = "progress.jsonl"
STOP_FILE = "stop"
STATE_FILE = "trainer_state.safetensors"
WEIGHTS_FILE = "adapters.safetensors"
ADAPTER_CONFIG_FILE = "adapter_config.json"
SESSION_END_EVENTS = {"capped", "stopped"}
DEFAULT_OPTIONS = {
    "train_type": "lora",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "learning_rate": 1e-4,
    "lr_schedule": "cosine_decay",
    "min_learning_rate": 1e-5,
    "warmup_steps": 20,
    "epochs": 1,
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "max_seq_length": 2048,
    "grad_checkpoint": True,
    "train_on_completions": True,
    "steps_per_report": 10,
    "steps_per_eval": 100,
    "steps_per_save": 50,
    "val_batches": 25,
    "seed": 6180,
    # The parser calls the model with thinking off, so train it that way.
    "dataset_config": {"chat_template_kwargs": {"enable_thinking": False}},
}


def read_events(run: Path) -> list[dict]:
    """
    Read the run's training events.

    Args:
        run: The run folder.

    Returns:
        list[dict]: The events, oldest first (unreadable lines skipped).
    """
    path = run / PROGRESS_FILE
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def latest_snapshot(run: Path) -> Path | None:
    """
    Find the newest session snapshot that can be resumed from.

    Args:
        run: The run folder.

    Returns:
        Path | None: The snapshot folder, or None before the first one.
    """
    snapshots = sorted(
        path
        for path in (run / "snapshots").glob("iter_*")
        if (path / STATE_FILE).exists() and (path / WEIGHTS_FILE).exists()
    )
    return snapshots[-1] if snapshots else None


def is_finished(events: list[dict]) -> bool:
    """
    Tell whether the run has trained all its iterations.

    Args:
        events: The run's training events.

    Returns:
        bool: True once an ``end`` event was written.
    """
    return any(event.get("event") == "end" for event in events)


def command_line(options: dict) -> list[str]:
    """
    Turn training options into ``mlx_vlm.train`` flags.

    Args:
        options: Option names (with underscores) and values.

    Returns:
        list[str]: The flags, e.g. ``["--lora-rank", "16", ...]``.
    """
    flags = []
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            flags.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, dict):
            flags += [flag, json.dumps(value)]
        else:
            flags += [flag, str(value)]
    return flags


def session_command(
    run: Path, options: dict, minutes: float, memory_gb: float
) -> list[str]:
    """
    Build the command for one training session.

    Args:
        run: The run folder.
        options: The frozen training options.
        minutes: Wall-time budget of this session.
        memory_gb: Memory cap; the session saves and stops above it.

    Returns:
        list[str]: The command to run.
    """
    session = dict(options)
    session["adapter_file"] = str(run / "adapters" / WEIGHTS_FILE)
    session["progress_file"] = str(run / PROGRESS_FILE)
    session["max_minutes"] = minutes
    session["max_memory_gb"] = memory_gb
    snapshot = latest_snapshot(run)
    if snapshot is not None:
        session["resume_adapter_file"] = str(snapshot / WEIGHTS_FILE)
        session["resume_state"] = str(snapshot / STATE_FILE)
    return [sys.executable, "-m", "mlx_vlm.train", *command_line(session)]


def take_snapshot(run: Path, name: str, with_state: bool) -> Path:
    """
    Copy the current weights (and trainer state) into ``snapshots/<name>``.

    Args:
        run: The run folder.
        name: The snapshot name.
        with_state: Whether to keep the trainer state for resuming.

    Returns:
        Path: The snapshot folder.
    """
    source = run / "adapters"
    target = run / "snapshots" / name
    target.mkdir(parents=True, exist_ok=True)
    files = [WEIGHTS_FILE, ADAPTER_CONFIG_FILE]
    if with_state:
        files.append(STATE_FILE)
    for file_name in files:
        shutil.copy2(source / file_name, target / file_name)
    return target


def keep_awake() -> subprocess.Popen | None:
    """
    Stop the Mac from idle-sleeping while this process runs.

    Returns:
        subprocess.Popen | None: The caffeinate process, or None if this is
            not a Mac.
    """
    if shutil.which("caffeinate") is None:
        return None
    return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])


def run_session(command: list[str], run: Path) -> int:
    """
    Run one session in the foreground; Ctrl-C asks it to save and stop.

    Args:
        command: The training command.
        run: The run folder (where the stop file goes).

    Returns:
        int: The training process's exit code.
    """
    process = subprocess.Popen(command, start_new_session=True)
    try:
        return process.wait()
    except KeyboardInterrupt:
        (run / STOP_FILE).touch()
        print(
            "\nStopping at the next report (a minute or two); weights and "
            "state will be saved. Press Ctrl-C again to kill it instead.",
            flush=True,
        )
        try:
            return process.wait()
        except KeyboardInterrupt:
            process.kill()
            return process.wait()


def describe_status(run: Path) -> str:
    """
    Summarise where a run is.

    Args:
        run: The run folder.

    Returns:
        str: A few lines of status.
    """
    events = read_events(run)
    if not events:
        return f"{run}: not started"
    starts = [event for event in events if event.get("event") == "start"]
    trains = [event for event in events if event.get("event") == "train"]
    validations = [
        event for event in events if event.get("event") == "validation"
    ]
    total = starts[-1].get("iters") if starts else None
    lines = [f"run:        {run}"]
    if trains:
        last = trains[-1]
        lines.append(
            f"iteration:  {last.get('iteration')} of {total}"
            f"  (train loss {last.get('train_loss', float('nan')):.4f},"
            f" {last.get('tokens_per_second', 0):.0f} tokens/s,"
            f" peak memory {last.get('peak_memory', 0):.1f} GB)"
        )
    if validations:
        last = validations[-1]
        lines.append(
            f"validation: loss {last.get('val_loss', float('nan')):.4f}"
            f" at iteration {last.get('iteration')}"
        )
    lines.append(f"sessions:   {len(starts)}")
    snapshots = sorted((run / "snapshots").glob("*"))
    lines.append(
        "snapshots:  " + (", ".join(p.name for p in snapshots) or "none")
    )
    lines.append("finished:   " + ("yes" if is_finished(events) else "no"))
    return "\n".join(lines)


def load_or_create_config(arguments: argparse.Namespace) -> dict:
    """
    Read the run's frozen options, or fix them on the first session.

    Args:
        arguments: The command-line options.

    Returns:
        dict: The training options.

    Raises:
        SystemExit: If the first session lacks ``--model``/``--data``, or a
            later one tries to change them.
    """
    path = arguments.run / CONFIG_FILE
    if path.exists():
        options = json.loads(path.read_text(encoding="utf-8"))
        for name in ("model", "data"):
            given = getattr(arguments, name)
            if given and str(given) != options[name]:
                sys.exit(
                    f"This run was started with --{name} {options[name]}; "
                    f"start a new --run to change it."
                )
        return options
    if not arguments.model or not arguments.data:
        sys.exit("The first session of a run needs --model and --data.")
    options = {"model": str(arguments.model), "data": str(arguments.data)}
    options.update(DEFAULT_OPTIONS)
    for name in ("epochs", "learning_rate", "lora_rank"):
        value = getattr(arguments, name)
        if value is not None:
            options[name] = value
    if arguments.lora_rank is not None:
        options["lora_alpha"] = 2 * arguments.lora_rank
    arguments.run.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(options, indent=2) + "\n", encoding="utf-8")
    return options


def parse_arguments() -> argparse.Namespace:
    """
    Read the command-line options.

    Returns:
        argparse.Namespace: The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--run", type=Path, required=True,
                        help="run folder, e.g. runs/qwen4b_lora")
    parser.add_argument("--model", type=Path,
                        help="MLX model folder (first session only)")
    parser.add_argument("--data", type=Path,
                        help="folder with train.jsonl (first session only)")
    parser.add_argument("--minutes", type=float, default=120,
                        help="length of this session")
    parser.add_argument("--max-memory-gb", type=float, default=12,
                        help="save and stop above this much memory")
    parser.add_argument("--epochs", type=int,
                        help="first session only (default 1)")
    parser.add_argument("--learning-rate", type=float,
                        help="first session only (default 1e-4)")
    parser.add_argument("--lora-rank", type=int,
                        help="first session only (default 16; alpha = 2x)")
    parser.add_argument("--status", action="store_true",
                        help="print where the run is and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="check the options with mlx-vlm and exit")
    return parser.parse_args()


def main() -> None:
    """
    Run one training session, then snapshot it.
    """
    arguments = parse_arguments()
    run = arguments.run
    if arguments.status:
        print(describe_status(run))
        return
    if is_finished(read_events(run)):
        print(f"{run} has finished training.\n{describe_status(run)}")
        return

    options = load_or_create_config(arguments)
    command = session_command(
        run, options, arguments.minutes, arguments.max_memory_gb
    )
    if arguments.dry_run:
        result = subprocess.run([*command, "--dry-run"], check=False)
        sys.exit(result.returncode)

    (run / STOP_FILE).unlink(missing_ok=True)
    snapshot = latest_snapshot(run)
    print(
        f"Session of up to {arguments.minutes:g} min, "
        + (f"resuming from {snapshot.name}." if snapshot else "from scratch."),
        flush=True,
    )
    keep_awake()
    exit_code = run_session(command, run)
    (run / STOP_FILE).unlink(missing_ok=True)

    events = read_events(run)
    last = events[-1] if events else {}
    if last.get("event") in SESSION_END_EVENTS and "iteration" not in last:
        print("The session stopped before its first report; nothing new.")
    elif last.get("event") in SESSION_END_EVENTS:
        name = f"iter_{int(last.get('iteration', 0)):05d}"
        saved = take_snapshot(run, name, with_state=True)
        print(f"Saved snapshot {saved}.")
    elif last.get("event") == "end":
        saved = take_snapshot(run, "final", with_state=False)
        print(f"Training finished. Final weights in {saved}.")
    else:
        print(
            f"The session ended without saving (exit code {exit_code}). "
            f"The next session resumes from the last snapshot."
        )
    print(describe_status(run))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
