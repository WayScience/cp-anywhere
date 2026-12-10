"""Run the benchmark from one configuration file.

    uv run --no-sync python -m scripts.validation.run_benchmarks \\
        --config benchmarks/configurations/default.json \\
        --data ~/.cache/cp-anywhere/cell-benchmark --out benchmarks/results/run1

For every dataset in the configuration this builds the image folder (downloading and
checking pinned archives, unless ``--no-build``), then runs the tracks its manifest
supports, then writes one report. A step that fails is written to ``failures.json``
and the run goes on, so a bad dataset never hides the others.

Which tracks run comes from the dataset manifest, not from a guess:

- ``secondary`` (whole-cell candidates, with predicted and with reference nuclei)
  needs ``secondary_with_predicted_nuclei`` supported.
- ``nuclear`` and ``cell_foreground`` run whenever nuclear or foreground references
  exist.
- ``quality`` runs when the configuration names a known condition for the dataset.

The configuration records the seed and the number of random candidates, so the same
file gives the same candidates.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Any

from scripts.validation import dataset_manifest

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "benchmarks" / "datasets" / "manifests"
TRACKS = ("secondary", "nuclear", "quality")


def load_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    problems = validate_config(config)
    if problems:
        raise ValueError("; ".join(problems))
    return config


def validate_config(config: dict[str, Any]) -> list[str]:
    """Problems with a configuration, as sentences."""
    problems = []
    for key in ("seed", "random_candidates", "datasets"):
        if key not in config:
            problems.append(f"missing '{key}'")
    for item in config.get("datasets", []):
        name = item.get("name", "?")
        manifest = MANIFESTS / f"{name}.json"
        if not manifest.exists():
            problems.append(f"{name}: no manifest in benchmarks/datasets/manifests")
            continue
        for problem in dataset_manifest.validate(dataset_manifest.load(manifest)):
            problems.append(f"{name}: {problem}")
        for track in item.get("tracks", []):
            if track not in TRACKS:
                problems.append(f"{name}: unknown track '{track}'")
        quality = item.get("quality") or {}
        if "quality" in item.get("tracks", []) and not (
            quality.get("condition") or quality.get("degradations")
        ):
            problems.append(
                f"{name}: the quality track needs a 'condition' or 'degradations'"
            )
    return problems


def plan(item: dict[str, Any]) -> list[str]:
    """The steps for one dataset, from its manifest and the tracks it asks for."""
    manifest = dataset_manifest.load(MANIFESTS / f"{item['name']}.json")
    tasks = manifest["supported_tasks"]
    wanted = item.get("tracks") or list(TRACKS)
    steps = []
    if "secondary" in wanted and tasks["secondary_with_predicted_nuclei"]["supported"]:
        steps.append("secondary")
    annotations = manifest["annotations"]
    has_reference = any(annotations[k]["present"] for k in ("nuclei", "foreground"))
    if "nuclear" in wanted and has_reference:
        steps.append("nuclear")
    if "quality" in wanted and item.get("quality"):
        steps.append("quality")
    return steps


def run_step(
    step: str, item: dict[str, Any], folder: Path, out: Path, config: dict[str, Any]
) -> None:
    from scripts.validation import (
        candidate_results,
        quality_tracks,
        track_results,
    )

    name = item["name"]
    seed, count = int(config["seed"]), int(config["random_candidates"])
    limit = item.get("limit")
    if step == "secondary":
        candidate_results.run(
            name, folder, out, count, seed, limit, candidate_results.NUCLEI_SOURCES
        )
    elif step == "nuclear":
        track_results.run(
            name, folder, out, int(config.get("nuclear_random", 20)), seed, limit
        )
    elif step == "quality":
        condition = item["quality"]
        quality_tracks.run(
            name,
            folder,
            out,
            condition.get("condition"),
            condition.get("stack"),
            limit,
            degradations=bool(condition.get("degradations")),
            seed=seed,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, required=True, help="folder of built datasets"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--plan", action="store_true", help="print the steps and stop")
    args = parser.parse_args()
    config = load_config(args.config)
    failures: list[dict[str, str]] = []
    folders: dict[str, Path] = {}
    for item in config["datasets"]:
        name = item["name"]
        steps = plan(item)
        print(f"{name}: {', '.join(steps) or 'no tracks'}")
        if args.plan:
            continue
        folder = args.data / name / item.get("folder", name)
        folders[name] = folder
        try:
            if not args.no_build and not (folder / "manifest.json").exists():
                from scripts.validation import build_cell_benchmark

                build_cell_benchmark.main([name, "--out", str(args.data / name)])
            for step in steps:
                run_step(step, item, folder, args.out / name, config)
        except Exception as error:
            failures.append(
                {"dataset": name, "error": repr(error), "trace": traceback.format_exc()}
            )
            print(f"{name}: failed, see failures.json")
    if args.plan:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "failures.json").write_text(json.dumps(failures, indent=1) + "\n")
    from scripts.validation import benchmark_report

    print(benchmark_report.build(args.out, MANIFESTS, folders, args.out / "report"))


if __name__ == "__main__":
    main()
