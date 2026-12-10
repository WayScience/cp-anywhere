"""The dataset manifest: what a dataset contains and which tasks it can support.

A manifest is one JSON file per dataset under ``benchmarks/datasets/manifests``. It
is written after inspecting real files, before any score is computed. A task that a
dataset cannot support is recorded with the reason, so it never silently drops out
of a report.

    uv run --no-sync python -m scripts.validation.dataset_manifest \\
        benchmarks/datasets/manifests/*.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

TASKS = (
    "image_quality",
    "nuclear_segmentation",
    "foreground_segmentation",
    "secondary_with_reference_nuclei",
    "secondary_with_predicted_nuclei",
    "cytoplasm_segmentation",
    "end_to_end",
    "candidate_selection",
)
ANNOTATIONS = ("nuclei", "cells", "cytoplasm", "foreground")
KINDS = ("instance", "binary", "none")
PROVENANCE = ("human", "algorithm", "synthetic", "derived", "none")
TOP_LEVEL = (
    "dataset",
    "version",
    "source_url",
    "doi",
    "license",
    "access",
    "images",
    "annotations",
    "nucleus_to_cell_relationship",
    "alignment",
    "splits",
    "overlap_with_other_benchmarks",
    "cells_without_nuclei",
    "supported_tasks",
    "conditions_available",
    "notes",
)
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _need(data: Any, keys: tuple[str, ...], where: str, errors: list[str]) -> bool:
    if not isinstance(data, dict):
        errors.append(f"{where}: expected an object")
        return False
    for key in keys:
        if key not in data:
            errors.append(f"{where}: missing '{key}'")
    return True


def validate(manifest: dict[str, Any]) -> list[str]:
    """Problems with a manifest, as plain sentences. An empty list means it is sound."""
    errors: list[str] = []
    if not _need(manifest, TOP_LEVEL, "manifest", errors):
        return errors
    name = manifest.get("dataset", "?")
    if not manifest.get("license"):
        errors.append(f"{name}: license must be stated")
    access = manifest.get("access", {})
    if _need(access, ("downloadable", "requires_login", "archives"), "access", errors):
        for archive in access.get("archives", []):
            pinned = SHA256.match(str(archive.get("sha256") or "")) or archive.get(
                "pinned_members"
            )
            if access.get("downloadable") and not pinned:
                errors.append(
                    f"{name}: archive {archive.get('name')} needs a SHA-256 "
                    "or pinned_members"
                )
    annotations = manifest.get("annotations", {})
    if _need(annotations, ANNOTATIONS, "annotations", errors):
        for key in ANNOTATIONS:
            item = annotations.get(key, {})
            if not _need(item, ("present", "kind", "provenance"), key, errors):
                continue
            if item["kind"] not in KINDS:
                errors.append(f"{name}: annotations.{key}.kind '{item['kind']}'")
            if item["provenance"] not in PROVENANCE:
                errors.append(f"{name}: annotations.{key}.provenance")
            if item["present"] == (item["kind"] == "none"):
                errors.append(f"{name}: annotations.{key} present and kind disagree")
            if item["present"] and item["provenance"] == "none":
                errors.append(f"{name}: annotations.{key} needs a provenance")
    tasks = manifest.get("supported_tasks", {})
    if _need(tasks, TASKS, "supported_tasks", errors):
        for task in tasks:
            if task not in TASKS:
                errors.append(f"{name}: unknown task '{task}'")
            item = tasks[task]
            if not isinstance(item.get("supported"), bool) or not item.get("reason"):
                errors.append(f"{name}: task '{task}' needs supported and a reason")
        _check_task_logic(name, annotations, tasks, errors)
    alignment = manifest.get("alignment", {})
    if _need(alignment, ("checked", "method", "result"), "alignment", errors) and (
        alignment["checked"] and not alignment["method"]
    ):
        errors.append(f"{name}: alignment checked without a method")
    return errors


def _check_task_logic(
    name: str, annotations: dict[str, Any], tasks: dict[str, Any], errors: list[str]
) -> None:
    """A task cannot be supported without the annotation it scores against."""

    def present(key: str) -> bool:
        return bool(annotations.get(key, {}).get("present"))

    def instance(key: str) -> bool:
        return present(key) and annotations[key].get("kind") == "instance"

    needs = {
        "nuclear_segmentation": instance("nuclei"),
        "foreground_segmentation": present("foreground")
        or present("nuclei")
        or present("cells"),
        "secondary_with_reference_nuclei": instance("nuclei") and instance("cells"),
        "secondary_with_predicted_nuclei": instance("cells"),
        "cytoplasm_segmentation": present("cytoplasm"),
        "end_to_end": instance("cells"),
        "candidate_selection": instance("cells"),
    }
    for task, possible in needs.items():
        item = tasks.get(task, {})
        if item.get("supported") and not possible:
            errors.append(
                f"{name}: task '{task}' is marked supported without its reference"
            )


def load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    failed = 0
    for path in args.manifests:
        problems = validate(load(path))
        print(f"{path.name}: {'ok' if not problems else f'{len(problems)} problem(s)'}")
        for problem in problems:
            print(f"  - {problem}")
        failed += bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
