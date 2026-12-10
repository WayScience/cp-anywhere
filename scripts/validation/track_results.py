"""Nuclear and foreground tracks, scored on their own.

The whole-cell run in ``candidate_results.py`` needs nuclei and cells. These tracks
need less, so they work for datasets that have only one stain or only binary masks:

- ``nuclear``: candidate nuclear segmentations against ``ref_nuclei`` (instance
  scores), or against ``ref_nuclei_foreground`` (foreground scores and the error
  against a stated object count) when the reference is a binary mask. A binary mask
  is never turned into instances.
- ``cell_foreground``: the whole-cell candidates, grown from predicted nuclei,
  against ``ref_cell_foreground`` (foreground scores only).

Pretrained models (StarDist, InstanSeg, Cellpose, SplineDist) are candidates too.
When this build lacks a model, its rows say ``unavailable`` and stay in the table.

No blind score exists for nuclear or foreground candidates, so the rules here are
``baseline``, ``best_fixed`` (the single best candidate over the dataset, chosen
with the reference) and ``oracle`` (the best candidate per image). The gap between
``oracle`` and ``best_fixed`` and ``baseline`` shows whether better candidates
exist at all.

    uv run --no-sync python -m scripts.validation.track_results \\
        --dataset bbbc039=../celldata_adapters/bbbc039/bbbc039 --out results/bbbc039

Tables are merged into the ones ``candidate_results`` writes (same files, ``task``
column), replacing earlier rows of the same tasks.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cp_anywhere import autosegment
from scripts.validation import segmentation_scores as scoring
from scripts.validation.candidate_results import (
    FEATURE,
    OK,
    REFERENCE,
    RUN,
    SEED,
    Candidate,
    _diameter,
    _failure,
    image_features,
    load_dataset,
    parameters_table,
    peak_rss_mb,
    scalar_conditions,
    secondary_candidates,
)
from scripts.validation.cell_stage_benchmark import interval

NUCLEAR_THRESHOLDS = ("otsu", "robust_background", "li")
PRETRAINED = {
    "stardist": autosegment.StarDistPipeline,
    "instanseg": autosegment.InstanSegPipeline,
    "cellpose": autosegment.CellposePipeline,
    "splinedist": autosegment.SplineDistPipeline,
}
TASKS = ("nuclear", "cell_foreground")


@dataclass(frozen=True)
class NuclearCandidate:
    candidate_id: str
    label: str
    origin: str
    is_baseline: bool
    pipeline: str
    settings: dict[str, Any]


def nuclear_candidates(random_count: int, seed: int) -> list[NuclearCandidate]:
    """Threshold choices for both classical pipelines, seeded random settings, models."""
    out: list[NuclearCandidate] = []
    for pipeline in ("classical", "classical_staining"):
        for threshold in NUCLEAR_THRESHOLDS:
            number = len(out)
            out.append(
                NuclearCandidate(
                    f"n{number:03d}",
                    f"{pipeline}, {threshold}",
                    "grid",
                    number == 0,
                    pipeline,
                    {"nuclei_threshold": threshold},
                )
            )
    rng = np.random.default_rng(seed)
    space = autosegment.CLASSICAL_SIZED_PARAMETER_SPACE
    for number in range(1, random_count + 1):
        settings: dict[str, Any] = {
            "nuclei_threshold": str(rng.choice(space["nuclei_threshold"])),
            "nuclei_unclump_method": str(rng.choice(space["nuclei_unclump_method"])),
            "nuclei_watershed_method": str(
                rng.choice(space["nuclei_watershed_method"])
            ),
        }
        for key in (
            "nuclei_threshold_correction_factor",
            "nuclei_threshold_range_min",
            "nuclei_diameter_scale",
        ):
            low, high = space[key]
            settings[key] = round(float(rng.uniform(float(low), float(high))), 4)
        pipeline = str(rng.choice(["classical", "classical_staining"]))
        out.append(
            NuclearCandidate(
                f"n{len(out):03d}",
                f"setting {number}",
                "random",
                False,
                pipeline,
                settings,
            )
        )
    for name in PRETRAINED:
        out.append(
            NuclearCandidate(
                f"n{len(out):03d}", f"pretrained {name}", "pretrained", False, name, {}
            )
        )
    return out


def run_nuclear(
    candidate: NuclearCandidate, nuclei: np.ndarray, diameter: float | None
) -> np.ndarray:
    if candidate.origin == "pretrained":
        return PRETRAINED[candidate.pipeline]().run(nuclei, nuclei).nuclei
    cls = (
        autosegment.StainingAwarePipeline
        if candidate.pipeline == "classical_staining"
        else autosegment.ClassicalPipeline
    )
    pipeline = cls(overrides=candidate.settings, typical_diameter_px=diameter)
    return pipeline.run_nuclei(nuclei).labels


def _execute(run: Any) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        labels = run()
    except Exception as error:
        unavailable = isinstance(error, RuntimeError) and "not " in str(error)
        return {
            "labels": None,
            "status": "unavailable" if unavailable else "error",
            "reason": _failure(error),
            "seconds": time.perf_counter() - started,
            "rss": peak_rss_mb(),
        }
    empty = not labels.any()
    return {
        "labels": labels,
        "status": "no_objects" if empty else OK,
        "reason": "no objects were found" if empty else "",
        "seconds": time.perf_counter() - started,
        "rss": peak_rss_mb(),
    }


def _stated_count(item: dict[str, Any]) -> float | None:
    """A count the dataset states for the image (synthetic datasets), if any."""
    condition = item.get("condition", {})
    for value in (
        item.get("n_stated_objects"),
        item.get("n_stated_cells"),
        condition.get("cell_count"),
    ):
        if isinstance(value, int | float):
            return float(value)
    return None


def _scores(
    labels: np.ndarray, reference: np.ndarray, kind: str, stated: float | None
) -> dict[str, float]:
    if kind == "instance":
        raw = scoring.instance_scores(labels, reference)
    else:
        raw = scoring.foreground_scores(labels, reference)
        count = float(np.unique(labels[labels > 0]).size)
        raw["n_pred"] = count
        if stated is not None:
            raw["n_ref"] = stated
            raw["count_error"] = count - stated
    return {f"{REFERENCE}{key}": value for key, value in raw.items()}


def run_field(
    dataset: str,
    item: dict[str, Any],
    data: Any,
    manifest: dict[str, Any],
    nuclear: list[NuclearCandidate],
    cells: list[Candidate],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    nuclei = data["nuclei_image"].astype(np.float32)
    images = {"nuclei": nuclei}
    if "cell_image" in data.files:
        images["cells"] = data["cell_image"].astype(np.float32)
    diameter = _diameter(manifest, nuclei)
    sized = autosegment.ClassicalPipeline(typical_diameter_px=diameter)
    predicted = sized.run_nuclei(nuclei)
    base = {
        "dataset": dataset,
        "image_id": item["id"],
        "group_id": item.get("group", item["id"]),
    }
    row = {
        **base,
        **scalar_conditions(item),
        **image_features(images, predicted.labels),
    }
    row[f"{FEATURE}estimated_nuclear_diameter_px"] = (
        float("nan") if diameter is None else float(diameter)
    )
    stated = _stated_count(item)
    rows: list[dict[str, Any]] = []
    nuclear_reference = (
        ("instance", data["ref_nuclei"].astype(np.int64))
        if "ref_nuclei" in data.files
        else (
            ("foreground", data["ref_nuclei_foreground"].astype(np.int64))
            if "ref_nuclei_foreground" in data.files
            else None
        )
    )
    if nuclear_reference is not None and nuclear_reference[1].any():
        kind, reference = nuclear_reference
        for candidate in nuclear:
            outcome = _execute(lambda c=candidate: run_nuclear(c, nuclei, diameter))
            rows.append(
                _row(
                    base,
                    "nuclear",
                    candidate.candidate_id,
                    outcome,
                    kind,
                    reference,
                    stated,
                )
            )
    if "ref_cell_foreground" in data.files and "cells" in images:
        reference = data["ref_cell_foreground"].astype(np.int64)
        seeds = predicted
        for candidate in cells:
            outcome = _execute(
                lambda c=candidate: (
                    replace(autosegment.ClassicalPipeline(), overrides=c.settings)
                    .run_from_nuclei(seeds, images["cells"])
                    .cells
                )
            )
            rows.append(
                _row(
                    base,
                    "cell_foreground",
                    candidate.candidate_id,
                    outcome,
                    "foreground",
                    reference,
                    None,
                )
            )
    return row, rows


def _row(
    base: dict[str, Any],
    task: str,
    candidate_id: str,
    outcome: dict[str, Any],
    kind: str,
    reference: np.ndarray,
    stated: float | None,
) -> dict[str, Any]:
    metrics = (
        _scores(outcome["labels"], reference, kind, stated)
        if outcome["labels"] is not None
        else {}
    )
    return {
        **base,
        "task": task,
        "nuclei_source": "predicted",
        "reference_name": "reference",
        "candidate_id": candidate_id,
        f"{REFERENCE}kind": kind,
        f"{RUN}status": outcome["status"],
        f"{RUN}failure_reason": outcome["reason"],
        f"{RUN}seconds": outcome["seconds"],
        f"{RUN}peak_rss_mb": outcome["rss"],
        **metrics,
    }


def primary_metric(kind: str) -> str:
    return f"{REFERENCE}f1" if kind == "instance" else f"{REFERENCE}dice"


def select_and_summarize(
    metrics: pd.DataFrame, baseline_ids: dict[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Baseline, best fixed and per-image best for each task."""
    picks: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for raw_key, group in metrics.groupby(["dataset", "task"]):
        dataset, task = raw_key if isinstance(raw_key, tuple) else (raw_key, "")
        kind = str(group[f"{REFERENCE}kind"].iloc[0])
        column = primary_metric(kind)
        ok = group[group[f"{RUN}status"] == OK]
        if ok.empty:
            continue
        best_fixed = ok.groupby("candidate_id")[column].mean().idxmax()
        oracle = ok.loc[ok.groupby("image_id")[column].idxmax()].set_index("image_id")
        rules: dict[str, dict[str, str]] = {
            "baseline": {},
            "best_fixed": {},
            "oracle": {},
        }
        for image_id in ok["image_id"].unique():
            rules["baseline"][image_id] = baseline_ids[task]
            rules["best_fixed"][image_id] = str(best_fixed)
            rules["oracle"][image_id] = str(oracle.loc[image_id, "candidate_id"])
        scores = ok.set_index(["image_id", "candidate_id"])[column]
        best_mean = np.mean(
            [scores.get((i, c), np.nan) for i, c in rules["oracle"].items()]
        )
        for rule, chosen in rules.items():
            values = np.array([scores.get((i, c), np.nan) for i, c in chosen.items()])
            for image_id, candidate_id in chosen.items():
                picks.append(
                    {
                        "dataset": dataset,
                        "task": task,
                        "nuclei_source": "predicted",
                        "reference_name": "reference",
                        "image_id": image_id,
                        "scope": "image",
                        "rule": rule,
                        "candidate_id": candidate_id,
                    }
                )
            mean, low, high = interval(values[~np.isnan(values)].tolist())
            summary.append(
                {
                    "dataset": dataset,
                    "nuclei_source": "predicted",
                    "reference_name": "reference",
                    "task": task,
                    "rule": rule,
                    "images": int(values.size),
                    "metric": column,
                    "mean_f1": mean if kind == "instance" else np.nan,
                    "mean_score": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "regret_vs_oracle": float(best_mean - mean),
                }
            )
    return pd.DataFrame(picks), pd.DataFrame(summary)


def merge(
    out: Path, name: str, new: pd.DataFrame, replace_tasks: tuple[str, ...]
) -> pd.DataFrame:
    """Add rows to a table on disk, replacing earlier rows of the same tasks."""
    path = out / f"{name}.parquet"
    if path.exists() and not new.empty:
        old = pd.read_parquet(path)
        if "task" in old.columns:
            old = old[~old["task"].isin(replace_tasks)]
        new = pd.concat([old, new], ignore_index=True)
    return new


def run(
    name: str, folder: Path, out: Path, random_count: int, seed: int, limit: int | None
) -> dict[str, pd.DataFrame]:
    manifest, fields = load_dataset(folder)
    nuclear = nuclear_candidates(random_count, seed)
    cells = secondary_candidates(0, seed)
    image_rows, metric_rows = [], []
    for item in fields[:limit]:
        with np.load(folder / f"{item['id']}.npz") as data:
            image_row, rows = run_field(name, item, data, manifest, nuclear, cells)
        image_rows.append(image_row)
        metric_rows.extend(rows)
        print(f"{name} {item['id']}: {len(rows)} rows", flush=True)
    metrics = pd.DataFrame(metric_rows)
    parameters = pd.DataFrame(
        [
            {
                "task": "nuclear",
                "candidate_id": c.candidate_id,
                "label": c.label,
                "origin": c.origin,
                "is_baseline": c.is_baseline,
                "method": c.pipeline,
                "seed": seed if c.origin == "random" else None,
                "random_count": random_count,
                "parameters_json": json.dumps(c.settings, sort_keys=True),
                **{f"param_{k}": v for k, v in c.settings.items()},
            }
            for c in nuclear
        ]
    )
    cell_parameters = parameters_table(cells, seed, 0).assign(task="cell_foreground")
    parameters = pd.concat([parameters, cell_parameters], ignore_index=True)
    baselines = {
        "nuclear": nuclear[0].candidate_id,
        "cell_foreground": cells[0].candidate_id,
    }
    picks, summary = (
        select_and_summarize(metrics, baselines)
        if not metrics.empty
        else (pd.DataFrame(), pd.DataFrame())
    )
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "candidate_parameters": parameters,
        "candidate_metrics": metrics,
        "selected_candidates": picks,
        "dataset_summary": summary,
    }
    merged = {key: merge(out, key, table, TASKS) for key, table in tables.items()}
    previous = out / "image_measurements.parquet"
    images = pd.DataFrame(image_rows)
    if previous.exists():
        # Keep the whole-cell run's richer columns for images it measured.
        old = pd.read_parquet(previous)
        images = pd.concat(
            [old[~old["image_id"].isin(images["image_id"])], images], ignore_index=True
        )
    merged["image_measurements"] = images
    for key, table in merged.items():
        if not table.empty:
            table.to_parquet(out / f"{key}.parquet", index=False)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, metavar="NAME=DIR")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--random", type=int, default=20)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    name, _, folder = args.dataset.partition("=")
    tables = run(
        name, Path(folder).expanduser(), args.out, args.random, args.seed, args.limit
    )
    summary = tables["dataset_summary"]
    shown = summary[summary["task"].isin(TASKS)]
    print(shown.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
