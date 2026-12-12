"""Fill figure metadata from the text extracted from the papers.

Reads figure_context.json and, for each item in data/real/metadata:
- fills title, caption, context_excerpt, source.page and source.version
    where the field is missing or still contains a TODO (filled-in fields
    are left alone);
- overwrites the fields listed under "replace" (wrong labels, wrong
    authors), printing the old and new value;
- appends the item's note to notation_notes, once.

The license is never touched.

Usage:
    python tools/realset/apply_context.py figure_context.json
    python tools/realset/apply_context.py figure_context.json --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_METADATA = (
    Path(__file__).resolve().parents[2] / "data" / "real" / "metadata"
)
PLACEHOLDER = "TODO"


def needs_filling(value: object) -> bool:
    """
    Tell whether a metadata value is still a placeholder.

    Args:
        value: The current value, or None if the field is missing.

    Returns:
        bool: True if the value is missing or a string containing TODO.
    """
    return value is None or (
        isinstance(value, str) and PLACEHOLDER in value
    )


def get_field(metadata: dict, path: str) -> object:
    """
    Read a possibly nested field such as "source.page".

    Args:
        metadata: The item's metadata.
        path: Field names joined by dots.

    Returns:
        object: The value, or None if any part of the path is missing.
    """
    value: object = metadata
    for name in path.split("."):
        if not isinstance(value, dict) or name not in value:
            return None
        value = value[name]
    return value


def set_field(metadata: dict, path: str, value: object) -> None:
    """
    Write a possibly nested field, creating parent objects as needed.

    Args:
        metadata: The item's metadata, changed in place.
        path: Field names joined by dots.
        value: The new value.
    """
    *parents, name = path.split(".")
    target = metadata
    for parent in parents:
        target = target.setdefault(parent, {})
    target[name] = value


def apply_entry(metadata: dict, entry: dict) -> list[str]:
    """
    Apply one item's fills, replacements and note.

    Args:
        metadata: The item's metadata, changed in place.
        entry: The item's entry from figure_context.json.

    Returns:
        list[str]: One line per change, for the report.
    """
    changes = []
    for path, value in entry.get("fill", {}).items():
        if needs_filling(get_field(metadata, path)):
            set_field(metadata, path, value)
            changes.append(f"  filled {path}")
    for path, value in entry.get("replace", {}).items():
        old_value = get_field(metadata, path)
        if old_value != value:
            set_field(metadata, path, value)
            changes.append(f"  replaced {path}: {old_value!r} -> {value!r}")
    note = entry.get("note")
    notes = metadata.get("notation_notes") or ""
    if note and note not in notes:
        metadata["notation_notes"] = f"{notes} {note}".strip()
        changes.append("  added a note to notation_notes")
    return changes


def main() -> None:
    """
    Apply figure_context.json to every metadata file it covers.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("context", type=Path,
                        help="path to figure_context.json")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA,
                        help="metadata folder (default: data/real/metadata)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the changes without writing them")
    arguments = parser.parse_args()

    items = json.loads(arguments.context.read_text(encoding="utf-8"))[
        "items"
    ]
    found = set()
    changed = 0
    for metadata_path in sorted(arguments.metadata.glob("*.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        figure_id = metadata.get("figure_id", metadata_path.stem)
        if figure_id not in items:
            continue
        found.add(figure_id)
        changes = apply_entry(metadata, items[figure_id])
        if not changes:
            continue
        changed += 1
        print(figure_id)
        print("\n".join(changes))
        if not arguments.dry_run:
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    missing = sorted(set(items) - found)
    if missing:
        print(f"\nNo metadata file for: {', '.join(missing)}")
    action = "Would change" if arguments.dry_run else "Changed"
    print(f"\n{action} {changed} of {len(found)} items covered by "
          f"{arguments.context.name}. The license is left to you.")


if __name__ == "__main__":
    main()
