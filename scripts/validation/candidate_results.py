"""Run every segmentation candidate on every image and keep all the results.

For each image the run records the image measurements, every candidate's settings,
every candidate's accuracy against each reference, and which candidate each
selection rule would pick. Nothing is reduced to a winner, so a decision model can
learn from the full set, and a report can tell poor selection (a good candidate
existed and was not picked) from poor availability (no candidate was good).

    uv run --no-sync python -m scripts.validation.candidate_results \\
        --dataset helacytonuc=../celldata_repro/helacytonuc --out results/helacytonuc

Tables written under ``--out`` (Parquet):

- ``image_measurements``: one row per image. ``meta_*`` columns come from the
  dataset manifest (experiment, condition). ``feat_*`` columns are computed from
  the image alone and are safe to use as model inputs.
- ``candidate_parameters``: one row per candidate (settings, origin, baseline flag).
- ``candidate_metrics``: one row per image, candidate, nuclei source and reference.
  ``ref_*`` columns compare with the reference and must never be a model input.
  ``feat_current_score`` and ``feat_proposed_score`` are the blind scores for that
  image. ``run_*`` columns record status, failure reason, seconds and memory.
- ``selected_candidates``: the candidate each rule picks, per image or per dataset.
- ``dataset_summary``: mean accuracy of each rule, the best achievable accuracy,
  and the regret between them, with a 95 percent interval over images.

``group_id`` keeps related images together so training and evaluation can split by
group. Reference columns start with ``ref_``, image columns with ``feat_`` and
experimental metadata with ``meta_``. ``inference_columns`` returns only what a
model may see at run time.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cp_anywhere import autosegment, quality
from cp_anywhere.segment import estimate_object_size_um
from scripts.validation import segmentation_scores as scoring
from scripts.validation.cell_score_benchmark import METHODS, random_settings
from scripts.validation.cell_stage_benchmark import fixed_primary, grid, interval

FEATURE = "feat_"
REFERENCE = "ref_"
META = "meta_"
RUN = "run_"
ID_COLUMNS = (
    "dataset",
    "image_id",
    "group_id",
    "task",
    "nuclei_source",
    "reference_name",
    "candidate_id",
)
REFERENCES = {
    "human": ("ref_cells", "ref_nuclei"),
    "cellprofiler": ("cp_cells", "cp_nuclei"),
}
NUCLEI_SOURCES = ("predicted", "reference")
SEED = 12345
OK = "ok"
CHANNELS = {"nuclei": "nuclei", "cells": "cells"}
_MEASURE_ONLY = quality.QcCriterion(
    metric="FocusScore", channel="nuclei", minimum=-1e300, maximum=1e300
)


def inference_columns(table: pd.DataFrame) -> list[str]:
    """Columns a model may use at run time: ids, metadata and image features."""
    return [
        column
        for column in table.columns
        if column in ID_COLUMNS
        or (column.startswith((FEATURE, META)) and not column.startswith(REFERENCE))
    ]


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    label: str
    origin: str
    is_baseline: bool
    settings: dict[str, Any]


def secondary_candidates(random_count: int, seed: int) -> list[Candidate]:
    """The method grid, then seeded random settings. The baseline is first."""
    out = [
        Candidate(f"c{number:03d}", label, "grid", number == 0, dict(setting))
        for number, (label, setting) in enumerate(grid())
    ]
    for number, setting in enumerate(random_settings(random_count, seed), start=1):
        out.append(
            Candidate(
                f"c{len(out):03d}", f"setting {number}", "random", False, dict(setting)
            )
        )
    return out


def peak_rss_mb() -> float:
    """High-water mark of this process. It never falls, so it bounds a candidate's use."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 * 1024 if sys.platform == "darwin" else 1024)


def illumination_cv(image: np.ndarray, blocks: int = 8) -> float:
    """Spread of the dim background across the field: lower tenth of each block."""
    rows, cols = image.shape
    step_r, step_c = max(rows // blocks, 1), max(cols // blocks, 1)
    floors = [
        np.percentile(image[r : r + step_r, c : c + step_c], 10)
        for r in range(0, step_r * blocks, step_r)
        for c in range(0, step_c * blocks, step_c)
    ]
    mean = float(np.mean(floors))
    return float(np.std(floors) / mean) if mean > 0 else float("nan")


def image_features(
    images: dict[str, np.ndarray], primary_labels: np.ndarray
) -> dict[str, float]:
    """Measurements from the image alone: quality, illumination, crowding.

    ``images`` holds the channels the dataset has: ``nuclei`` always, ``cells`` when
    there is a second stain.
    """
    profile = quality.QcProfile.from_criteria(
        name="measure_only", version="1", criteria=[_MEASURE_ONLY]
    )
    report = quality.assess_image(images, profile)
    features = {
        f"{FEATURE}{key}": float(value) for key, value in report.metrics.items()
    }
    count = float(np.unique(primary_labels[primary_labels > 0]).size)
    megapixels = primary_labels.size / 1e6
    for channel, plane in images.items():
        features[f"{FEATURE}illumination_cv_{channel}"] = illumination_cv(plane)
    features[f"{FEATURE}predicted_nuclei"] = count
    features[f"{FEATURE}predicted_nuclei_per_megapixel"] = count / megapixels
    features[f"{FEATURE}predicted_nuclear_foreground"] = float(
        (primary_labels > 0).mean()
    )
    return features


def scalar_conditions(item: dict[str, Any]) -> dict[str, Any]:
    """Experimental metadata that fits a table cell: numbers, text and flags."""
    return {
        f"{META}{key}": value
        for key, value in item.get("condition", {}).items()
        if isinstance(value, str | int | float | bool)
    }


def load_dataset(folder: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    return manifest, manifest["fields"]


def _references(data: Any) -> dict[str, tuple[str, str]]:
    """References that have whole-cell labels. Nuclear labels are optional."""
    return {name: keys for name, keys in REFERENCES.items() if keys[0] in data.files}


def _diameter(manifest: dict[str, Any], nuclei: np.ndarray) -> float | None:
    fixed = manifest.get("nuclear_diameter_px")
    return float(fixed) if fixed else estimate_object_size_um(nuclei, 1.0)


def _blind_scores(
    pipeline: autosegment.ClassicalPipeline,
    images: dict[str, dict[str, np.ndarray]],
    diameters: dict[str, float | None],
    candidates: list[Candidate],
    nuclei: dict[str, np.ndarray] | None,
) -> Any:
    extras = [c.settings for c in candidates if c.origin == "random"]
    comparison = autosegment.compare_cell_methods(
        pipeline,
        images,
        channels=CHANNELS,
        diameters=diameters,
        methods=METHODS,
        settings=extras,
        nuclei=nuclei,
    )
    if len(comparison.candidates) != len(candidates):
        raise RuntimeError("comparison and benchmark candidate lists differ")
    return comparison


def _failure(error: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(error), error)).strip()[:300]


def run_field(
    dataset: str,
    item: dict[str, Any],
    data: Any,
    manifest: dict[str, Any],
    candidates: list[Candidate],
    sources: tuple[str, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Image measurements and one metrics row per candidate, source and reference."""
    pipeline = autosegment.ClassicalPipeline()
    images = {
        "nuclei": data["nuclei_image"].astype(np.float32),
        "cells": data["cell_image"].astype(np.float32),
    }
    diameter = _diameter(manifest, images["nuclei"])
    sized = replace(pipeline, typical_diameter_px=diameter)
    started = time.perf_counter()
    predicted = sized.run_nuclei(images["nuclei"])
    nuclei_seconds = time.perf_counter() - started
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
    references = _references(data)
    rows: list[dict[str, Any]] = []
    for source in sources:
        if source == "reference" and "ref_nuclei" not in data.files:
            continue
        seeds = (
            predicted
            if source == "predicted"
            else fixed_primary(data["ref_nuclei"].astype(np.int64))
        )
        fixed = (
            None
            if source == "predicted"
            else {item["id"]: seeds.labels.astype(np.int64)}
        )
        scores = _score_field(pipeline, images, diameter, candidates, fixed, item["id"])
        for candidate in candidates:
            outcome = _run_candidate(sized, candidate, seeds, images["cells"])
            for name, (cells_key, _) in references.items():
                reference = data[cells_key].astype(np.int64)
                row_metrics = (
                    {
                        f"{REFERENCE}{key}": value
                        for key, value in scoring.instance_scores(
                            outcome["cells"], reference
                        ).items()
                    }
                    if outcome["cells"] is not None
                    else {}
                )
                rows.append(
                    {
                        **base,
                        "task": "secondary",
                        "nuclei_source": source,
                        "reference_name": name,
                        "candidate_id": candidate.candidate_id,
                        f"{RUN}status": outcome["status"],
                        f"{RUN}failure_reason": outcome["reason"],
                        f"{RUN}seconds": outcome["seconds"],
                        f"{RUN}nuclei_seconds": nuclei_seconds
                        if source == "predicted"
                        else 0.0,
                        f"{RUN}peak_rss_mb": outcome["rss"],
                        **scores.get(candidate.candidate_id, {}),
                        **row_metrics,
                    }
                )
    return row, rows


def _run_candidate(
    pipeline: autosegment.ClassicalPipeline,
    candidate: Candidate,
    seeds: Any,
    cell_image: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        cells = (
            replace(pipeline, overrides=candidate.settings)
            .run_from_nuclei(seeds, cell_image)
            .cells
        )
    except Exception as error:
        return {
            "cells": None,
            "status": "error",
            "reason": _failure(error),
            "seconds": time.perf_counter() - started,
            "rss": peak_rss_mb(),
        }
    seconds = time.perf_counter() - started
    empty = not cells.any()
    return {
        "cells": cells,
        "status": "no_objects" if empty else OK,
        "reason": "no cells were found" if empty else "",
        "seconds": seconds,
        "rss": peak_rss_mb(),
    }


def _score_field(
    pipeline: autosegment.ClassicalPipeline,
    images: dict[str, np.ndarray],
    diameter: float | None,
    candidates: list[Candidate],
    fixed: dict[str, np.ndarray] | None,
    image_id: str,
) -> dict[str, dict[str, Any]]:
    """Blind scores for one image. A comparison that cannot run leaves them empty."""
    try:
        comparison = _blind_scores(
            pipeline, {image_id: images}, {image_id: diameter}, candidates, fixed
        )
    except Exception as error:
        return {
            c.candidate_id: {f"{RUN}score_failure": _failure(error)} for c in candidates
        }
    out = {}
    for candidate, result in zip(candidates, comparison.candidates, strict=True):
        out[candidate.candidate_id] = {
            f"{FEATURE}current_score": float(result.current_score),
            f"{FEATURE}proposed_score": (
                None if result.proposed_score is None else float(result.proposed_score)
            ),
            f"{FEATURE}verdict": result.verdict,
        }
    return out


def parameters_table(
    candidates: list[Candidate], seed: int, count: int
) -> pd.DataFrame:
    rows = []
    for candidate in candidates:
        rows.append(
            {
                "task": "secondary",
                "candidate_id": candidate.candidate_id,
                "label": candidate.label,
                "origin": candidate.origin,
                "is_baseline": candidate.is_baseline,
                "method": candidate.settings.get("cells_method", ""),
                "seed": seed if candidate.origin == "random" else None,
                "random_count": count,
                "parameters_json": json.dumps(candidate.settings, sort_keys=True),
                **{f"param_{k}": v for k, v in candidate.settings.items()},
            }
        )
    return pd.DataFrame(rows)


def select(metrics: pd.DataFrame, candidates: list[Candidate]) -> pd.DataFrame:
    """Each rule's pick per image, and the best single candidate per dataset."""
    baseline = candidates[0].candidate_id
    picks: list[dict[str, Any]] = []
    keys = ["dataset", "nuclei_source", "reference_name"]
    ok = metrics[metrics[f"{RUN}status"] == OK]
    for group_key, group in ok.groupby(keys):
        best_fixed = group.groupby("candidate_id")[f"{REFERENCE}f1"].mean().idxmax()
        for image_id, image in group.groupby("image_id"):
            frame = image.set_index("candidate_id")
            rules = {
                "baseline": baseline,
                "current_score": _argmax(frame, f"{FEATURE}current_score", baseline),
                "proposed_score": _argmax(frame, f"{FEATURE}proposed_score", baseline),
                "proposed_score_guarded": _guarded(frame, baseline),
                "oracle": str(frame[f"{REFERENCE}f1"].idxmax()),
                "best_fixed": str(best_fixed),
            }
            for rule, candidate_id in rules.items():
                picks.append(
                    {
                        **dict(zip(keys, group_key, strict=True)),
                        "task": "secondary",
                        "image_id": image_id,
                        "scope": "image",
                        "rule": rule,
                        "candidate_id": candidate_id,
                    }
                )
    return pd.DataFrame(picks)


def _argmax(frame: pd.DataFrame, column: str, fallback: str) -> str:
    if column not in frame or frame[column].isna().all():
        return fallback
    return str(frame[column].astype(float).idxmax())


def _guarded(frame: pd.DataFrame, baseline: str) -> str:
    """Leave the baseline unless a candidate is marked better by the verdict logic."""
    if f"{FEATURE}verdict" not in frame:
        return baseline
    better = frame[frame[f"{FEATURE}verdict"] == "better"]
    if better.empty:
        return baseline
    return _argmax(better, f"{FEATURE}proposed_score", baseline)


def summarize(metrics: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of each rule, what was achievable, and the regret between them."""
    ok = metrics[metrics[f"{RUN}status"] == OK]
    keys = ["dataset", "nuclei_source", "reference_name"]
    rows: list[dict[str, Any]] = []
    for raw_key, group in picks.groupby(keys):
        group_key = tuple(raw_key) if isinstance(raw_key, tuple) else (raw_key,)
        scores = ok.set_index(keys + ["image_id", "candidate_id"])[f"{REFERENCE}f1"]
        for rule, chosen in group.groupby("rule"):
            values = [
                scores.get((*group_key, image_id, candidate_id), np.nan)
                for image_id, candidate_id in zip(
                    chosen["image_id"], chosen["candidate_id"], strict=True
                )
            ]
            oracle = [
                scores.get((*group_key, image_id, candidate_id), np.nan)
                for image_id, candidate_id in zip(
                    group.loc[group["rule"] == "oracle", "image_id"],
                    group.loc[group["rule"] == "oracle", "candidate_id"],
                    strict=True,
                )
            ]
            values, oracle = np.asarray(values), np.asarray(oracle)
            mean, low, high = interval(values[~np.isnan(values)].tolist())
            rows.append(
                {
                    **dict(zip(keys, group_key, strict=True)),
                    "task": "secondary",
                    "rule": rule,
                    "images": int(values.size),
                    "mean_f1": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "regret_vs_oracle": float(np.nanmean(oracle) - mean),
                }
            )
    return pd.DataFrame(rows)


def write_tables(out: Path, tables: dict[str, pd.DataFrame]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(out / f"{name}.parquet", index=False)


def run(
    name: str,
    folder: Path,
    out: Path,
    random_count: int,
    seed: int,
    limit: int | None,
    sources: tuple[str, ...],
) -> dict[str, pd.DataFrame]:
    manifest, fields = load_dataset(folder)
    candidates = secondary_candidates(random_count, seed)
    image_rows, metric_rows = [], []
    for item in fields[:limit]:
        with np.load(folder / f"{item['id']}.npz") as data:
            image_row, rows = run_field(name, item, data, manifest, candidates, sources)
        image_rows.append(image_row)
        metric_rows.extend(rows)
        print(f"{name} {item['id']}: {len(rows)} rows", flush=True)
    metrics = pd.DataFrame(metric_rows)
    if metrics.empty:
        print(f"{name}: no whole-cell reference, so no secondary-object rows")
    picks = select(metrics, candidates) if not metrics.empty else pd.DataFrame()
    tables = {
        "image_measurements": pd.DataFrame(image_rows),
        "candidate_parameters": parameters_table(candidates, seed, random_count),
        "candidate_metrics": metrics,
        "selected_candidates": picks,
        "dataset_summary": summarize(metrics, picks)
        if not metrics.empty
        else pd.DataFrame(),
    }
    write_tables(out, tables)
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, metavar="NAME=DIR")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--random", type=int, default=40)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--limit", type=int, default=None, help="first N images")
    parser.add_argument(
        "--nuclei-source", action="append", choices=NUCLEI_SOURCES, default=None
    )
    args = parser.parse_args()
    name, _, folder = args.dataset.partition("=")
    sources = tuple(args.nuclei_source or NUCLEI_SOURCES)
    tables = run(
        name,
        Path(folder).expanduser(),
        args.out,
        args.random,
        args.seed,
        args.limit,
        sources,
    )
    print(tables["dataset_summary"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
