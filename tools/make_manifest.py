"""Write an evaluation manifest for a figure set, optionally the core subset.

Uses the clean/ images only, so sets without a with_caption/ folder work.

Usage:
    python tools/make_manifest.py data/real --output manifests/real.jsonl
    python tools/make_manifest.py data/real --core-only \
        --output manifests/real_core.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quscribe.evaluation.dataset import import_figure_set, write_manifest

IMAGE_VARIANT = "clean"


def core_subset_ids(source: Path) -> set[str]:
    """
    Find the figures marked ``"core_subset": true`` in their metadata.

    Args:
        source: Root folder of the figure set.

    Returns:
        set[str]: The figure ids in the core subset.
    """
    core_ids = set()
    for metadata_path in (source / "metadata").glob("*.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("core_subset") is True:
            core_ids.add(metadata["figure_id"])
    return core_ids


def main() -> None:
    """
    Write the manifest and report how many figures it holds.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path,
                        help="figure set folder (metadata/, qasm/, clean/)")
    parser.add_argument("--output", type=Path, required=True,
                        help="manifest file to write (.jsonl)")
    parser.add_argument("--core-only", action="store_true",
                        help="keep only figures with core_subset: true")
    arguments = parser.parse_args()

    items = import_figure_set(arguments.source, IMAGE_VARIANT)
    if arguments.core_only:
        core_ids = core_subset_ids(arguments.source)
        items = [item for item in items if item.item_id in core_ids]

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(items, arguments.output)
    print(f"Wrote {len(items)} figures to {arguments.output}")


if __name__ == "__main__":
    main()
