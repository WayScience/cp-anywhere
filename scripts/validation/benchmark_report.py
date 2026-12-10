"""Write one Markdown report from the benchmark tables.

    uv run --no-sync python -m scripts.validation.benchmark_report \\
        --results results --manifests benchmarks/datasets/manifests \\
        --dataset helacytonuc=../celldata_repro/helacytonuc --out report

``--results`` holds one folder per dataset with the tables ``candidate_results`` and
``track_results`` wrote. ``--dataset`` points to each dataset's image folder, which
is only needed to draw the example pictures. The report lists every dataset it was
given, including those with failed candidates or unsupported tasks, and it does not
drop a poor result. Pictures are PNG files next to the report.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from cp_anywhere import autosegment
from cp_anywhere.preview import preview_segmentation
from scripts.validation import dataset_manifest
from scripts.validation.candidate_results import REFERENCE, RUN, _diameter, load_dataset
from scripts.validation.selection_analysis import where_gains_come_from
from scripts.validation.track_results import primary_metric

SELECTION_RULES = (
    "baseline",
    "best_fixed",
    "current_score",
    "proposed_score",
    "proposed_score_guarded",
    "oracle",
)
BINS = 3
TILE_PX = 256
EXAMPLES = 2


def markdown_table(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    formats = formats or {}
    lines = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    for _, row in frame.iterrows():
        cells = []
        for column, value in row.items():
            if isinstance(value, float | np.floating):
                cells.append(
                    "-"
                    if np.isnan(value)
                    else format(value, formats.get(str(column), ".3f"))
                )
            else:
                cells.append(str(value).replace("|", "/").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _read(root: Path, name: str) -> pd.DataFrame | None:
    path = root / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def _parameters(root: Path) -> pd.DataFrame | None:
    """Candidate settings. Cell-foreground candidates are the secondary ones."""
    params = _read(root, "candidate_parameters")
    if params is None:
        return None
    if (params["task"] == "cell_foreground").any():
        return params
    aliased = params[params["task"] == "secondary"].assign(task="cell_foreground")
    return pd.concat([params, aliased], ignore_index=True)


def compatibility(
    manifest_dir: Path, names: list[str], used: dict[str, int] | None = None
) -> list[str]:
    used = used or {}
    rows, unsupported = [], []
    for name in names:
        path = manifest_dir / f"{name}.json"
        if not path.exists():
            rows.append(
                {
                    "dataset": name,
                    "license": "no manifest",
                    "images": "",
                    "nuclei": "",
                    "cells": "",
                    "foreground": "",
                    "supported tasks": "",
                }
            )
            continue
        data = dataset_manifest.load(path)
        notes = data["annotations"]
        label = lambda key: (  # noqa: E731
            "-"
            if not notes[key]["present"]
            else f"{notes[key]['kind']}, {notes[key]['provenance']}"
        )
        tasks = data["supported_tasks"]
        images = data["images"]["count"]
        rows.append(
            {
                "dataset": name,
                "license": str(data["license"])[:40],
                "images in manifest": images,
                "images used": used.get(name, ""),
                "nuclei": label("nuclei"),
                "cells": label("cells"),
                "foreground": label("foreground"),
                "supported tasks": ", ".join(
                    t for t, v in tasks.items() if v["supported"]
                )
                or "none",
            }
        )
        for task, value in tasks.items():
            if not value["supported"]:
                unsupported.append(f"- {name}, {task}: {value['reason']}")
    return [
        "## Dataset compatibility",
        "",
        "Provenance: human, algorithm (another tool's output), synthetic, or derived (made by a rule from other annotations).",
        "",
        markdown_table(pd.DataFrame(rows)),
        "",
        "### Tasks a dataset cannot support",
        "",
        *unsupported,
        "",
    ]


def accuracy(summaries: dict[str, pd.DataFrame]) -> list[str]:
    lines = ["## Accuracy by dataset and task", ""]
    frames = []
    for name, frame in summaries.items():
        part = frame.copy()
        part["dataset"] = name
        frames.append(part)
    table = pd.concat(frames, ignore_index=True)
    shown = table[table["rule"].isin(["baseline", "best_fixed", "oracle"])].copy()
    shown["score"] = shown.apply(
        lambda r: (
            f"{r.get('mean_score', r['mean_f1']) if pd.notna(r.get('mean_score')) else r['mean_f1']:.3f} ({r['ci_low']:.3f}-{r['ci_high']:.3f})"
        ),
        axis=1,
    )
    metric_names = {"ref_f1": "F1", "ref_dice": "Dice"}
    if "metric" not in shown:
        shown["metric"] = "ref_f1"
    shown["metric"] = shown["metric"].fillna("ref_f1").map(metric_names)
    wide = shown.pivot_table(
        index=["dataset", "task", "metric", "nuclei_source", "reference_name"],
        columns="rule",
        values="score",
        aggfunc="first",
    ).reset_index()
    lines += [
        "Mean over images with a 95 percent bootstrap interval over images. F1 for instance references, Dice for binary foreground references. `oracle` is the best candidate for each image, so it measures what the candidates could achieve. `best_fixed` is the best single candidate over the whole dataset, chosen with the reference.",
        "",
        markdown_table(wide),
        "",
    ]
    return lines


def selection(summaries: dict[str, pd.DataFrame]) -> list[str]:
    lines = ["## Candidate selection: current and proposed scores", ""]
    rows = []
    for name, frame in summaries.items():
        part = frame[(frame["task"] == "secondary")]
        if part.empty:
            continue
        for keys, group in part.groupby(["nuclei_source", "reference_name"]):
            by_rule = group.set_index("rule")
            row: dict[str, Any] = {
                "dataset": name,
                "nuclei": keys[0],
                "reference": keys[1],
                "images": int(group["images"].max()),
            }
            for rule in SELECTION_RULES:
                row[rule] = (
                    float(by_rule.loc[rule, "mean_f1"])
                    if rule in by_rule.index
                    else float("nan")
                )
            oracle = row["oracle"]
            row["availability gap"] = oracle - row["baseline"]
            row["current regret"] = oracle - row["current_score"]
            row["proposed regret"] = oracle - row["proposed_score"]
            rows.append(row)
    if not rows:
        return lines + ["No dataset has whole-cell instance labels.", ""]
    lines += [
        "Mean F1 over images. `oracle` minus `baseline` is the gain available from any candidate. Regret is `oracle` minus the rule: how much a rule leaves on the table. A rule with a small regret picks well. A dataset with a small availability gap has no better candidate to pick.",
        "",
        markdown_table(pd.DataFrame(rows)),
        "",
    ]
    return lines


def gains(results: Path, names: list[str]) -> list[str]:
    """Defaults against selection, with the default chosen on other datasets."""
    metrics, labels = {}, {}
    for name in names:
        frame = _read(results / name, "candidate_metrics")
        params = _read(results / name, "candidate_parameters")
        if (
            frame is None
            or params is None
            or frame.empty
            or "secondary" not in set(frame["task"])
        ):
            continue
        metrics[name] = frame
        secondary = params[params["task"] == "secondary"]
        labels.update(
            dict(zip(secondary["candidate_id"], secondary["label"], strict=True))
        )
    out = ["## Where the gains come from: defaults or selection", ""]
    if len(metrics) < 2:  # noqa: PLR2004
        return [*out, "Needs at least two datasets with whole-cell labels.", ""]
    baseline = next(iter(labels))
    by_label = {label: cid for cid, label in labels.items()}
    named = (
        {"log_on": by_label["propagation, log"]}
        if "propagation, log" in by_label
        else {}
    )
    table = where_gains_come_from(metrics, labels, baseline, named=named)
    out += [
        "Mean F1 against the human reference, with AutoSegment's own nuclei. `fixed_elsewhere` is one setting chosen on the other datasets only (datasets that share images with this one are left out), so it is a fair stand-in for a better default. `selection_adds_over_fixed` is what the proposed blind score adds on top of that default. A negative number means the default is the better choice. `log_on` is the baseline with the log transform switched on (`propagation, log`). It was first noticed in the HeLaCytoNuc stage benchmark, so it is not held out on HeLaCytoNuc. On the other datasets it was not tuned.",
        "",
        markdown_table(table),
        "",
    ]
    return out


def by_condition(name: str, root: Path) -> list[str]:
    metrics, images = (
        _read(root, "candidate_metrics"),
        _read(root, "image_measurements"),
    )
    picks = _read(root, "selected_candidates")
    if metrics is None or images is None or picks is None or metrics.empty:
        return []
    out: list[str] = []
    for task, task_metrics in metrics.groupby("task"):
        kind = (
            str(task_metrics.get(f"{REFERENCE}kind", pd.Series(["instance"])).iloc[0])
            if f"{REFERENCE}kind" in task_metrics
            else "instance"
        )
        column = primary_metric(kind)
        task_picks = picks[picks["task"] == task] if "task" in picks.columns else picks
        scored = task_metrics.set_index(
            ["image_id", "candidate_id", "nuclei_source", "reference_name"]
        )[column]
        for measure, title in (
            (
                "feat_predicted_nuclei_per_megapixel",
                "crowding (predicted nuclei per megapixel)",
            ),
            (
                "feat_ImageQuality_PowerLogLogSlope_nuclei",
                "blur (PowerLogLogSlope, nuclei; lower is blurrier)",
            ),
        ):
            if measure not in images.columns or images[measure].nunique() < BINS:
                continue
            binned = pd.qcut(
                images[measure].rank(method="first"),
                BINS,
                labels=["low", "middle", "high"],
            )
            bins = dict(zip(images["image_id"], binned, strict=True))
            rows = []
            subset = task_picks[
                task_picks["rule"].isin(["baseline", "best_fixed", "oracle"])
                & (task_picks["nuclei_source"] == "predicted")
            ]
            for (rule, level), group in subset.assign(
                bin=subset["image_id"].map(bins)
            ).groupby(["rule", "bin"], observed=True):
                values = [
                    scored.get(
                        (r.image_id, r.candidate_id, r.nuclei_source, r.reference_name),
                        np.nan,
                    )
                    for r in group.itertuples()
                ]
                rows.append(
                    {
                        "rule": rule,
                        "bin": level,
                        "images": len(values),
                        "mean": float(np.nanmean(values)) if values else float("nan"),
                    }
                )
            if rows:
                table = (
                    pd.DataFrame(rows)
                    .pivot_table(
                        index="bin", columns="rule", values="mean", observed=True
                    )
                    .reset_index()
                )
                out += [
                    f"#### {name}, {task}: by {title}",
                    "",
                    markdown_table(table),
                    "",
                ]
    return out


def failures_and_cost(name: str, root: Path) -> list[str]:
    metrics = _read(root, "candidate_metrics")
    params = _parameters(root)
    if metrics is None or metrics.empty or params is None:
        return []
    status = (
        metrics.groupby(["task", f"{RUN}status"]).size().to_frame("rows").reset_index()
    )
    reasons = (
        metrics[metrics[f"{RUN}status"] != "ok"]
        .groupby(["task", "candidate_id", f"{RUN}status", f"{RUN}failure_reason"])
        .size()
        .rename("rows")
        .reset_index()
        .merge(
            params[["task", "candidate_id", "label"]],
            on=["task", "candidate_id"],
            how="left",
        )
    )
    cost = (
        metrics.merge(
            params[["task", "candidate_id", "label"]],
            on=["task", "candidate_id"],
            how="left",
        )
        .groupby(["task", "label"])[[f"{RUN}seconds"]]
        .mean()
        .reset_index()
    )
    peak = float(metrics[f"{RUN}peak_rss_mb"].max())
    out = [f"### {name}: candidate status", "", markdown_table(status), ""]
    if not reasons.empty:
        out += [
            "Candidates that did not produce a result (kept in the tables):",
            "",
            markdown_table(
                reasons[
                    ["task", "label", f"{RUN}status", "rows", f"{RUN}failure_reason"]
                ]
            ),
            "",
        ]
    slow = cost.sort_values(f"{RUN}seconds", ascending=False).head(5)
    out += [
        f"Slowest candidates, mean seconds per image (process peak memory {peak:.0f} MB; it is a high-water mark for the whole run, not per candidate):",
        "",
        markdown_table(slow, {f"{RUN}seconds": ".3f"}),
        "",
    ]
    return out


def _tile(
    image: np.ndarray, labels: np.ndarray | None, box: tuple[int, int, int]
) -> Image.Image:
    top, left, size = box
    gray = (255 * (image - image.min()) / max(float(np.ptp(image)), 1e-9)).astype(
        np.uint8
    )
    shown = (
        preview_segmentation(labels, gray)
        if labels is not None
        else np.repeat(gray[..., None], 3, axis=-1)
    )
    return Image.fromarray(shown[top : top + size, left : left + size]).resize(
        (TILE_PX, TILE_PX)
    )


def _window(labels: np.ndarray) -> tuple[int, int, int]:
    size = min(labels.shape[0], labels.shape[1], 256)
    ys, xs = np.nonzero(labels)
    cy = int(ys.mean()) if ys.size else labels.shape[0] // 2
    cx = int(xs.mean()) if xs.size else labels.shape[1] // 2
    return (
        int(np.clip(cy - size // 2, 0, labels.shape[0] - size)),
        int(np.clip(cx - size // 2, 0, labels.shape[1] - size)),
        size,
    )


def _predict(
    task: str,
    parameters: dict[str, Any],
    method: str,
    data: Any,
    manifest: dict[str, Any],
) -> np.ndarray | None:
    nuclei = data["nuclei_image"].astype(np.float32)
    diameter = _diameter(manifest, nuclei)
    try:
        if task == "nuclear":
            cls = (
                autosegment.StainingAwarePipeline
                if method == "classical_staining"
                else autosegment.ClassicalPipeline
            )
            return (
                cls(overrides=parameters, typical_diameter_px=diameter)
                .run_nuclei(nuclei)
                .labels
            )
        primary = autosegment.ClassicalPipeline(
            typical_diameter_px=diameter
        ).run_nuclei(nuclei)
        pipeline = replace(autosegment.ClassicalPipeline(), overrides=parameters)
        return pipeline.run_from_nuclei(
            primary, data["cell_image"].astype(np.float32)
        ).cells
    except Exception:
        return None


def examples(name: str, root: Path, folder: Path, figures: Path) -> list[str]:
    metrics, params = (
        _read(root, "candidate_metrics"),
        _parameters(root),
    )
    picks = _read(root, "selected_candidates")
    if metrics is None or params is None or picks is None or metrics.empty:
        return []
    manifest, _ = load_dataset(folder)
    out = [
        f"### {name}: examples",
        "",
        "Each picture shows the image, the reference outlines, and the best single candidate's outlines. The worst examples are shown with the best.",
        "",
    ]
    for task in sorted(metrics["task"].unique()):
        choice = (
            picks[(picks["task"] == task) & (picks["rule"] == "best_fixed")]
            if "task" in picks.columns
            else picks[picks["rule"] == "best_fixed"]
        )
        if choice.empty:
            continue
        if "nuclei_source" in choice.columns:
            choice = choice[choice["nuclei_source"] == "predicted"]
        if choice.empty:
            continue
        candidate_id = str(choice["candidate_id"].iloc[0])
        row = params[
            (params["task"] == task) & (params["candidate_id"] == candidate_id)
        ].iloc[0]
        parameters = json.loads(row["parameters_json"])
        column = primary_metric(
            str(metrics[f"{REFERENCE}kind"].iloc[0])
            if f"{REFERENCE}kind" in metrics
            else "instance"
        )
        scored = metrics[
            (metrics["task"] == task)
            & (metrics["candidate_id"] == candidate_id)
            & (metrics["nuclei_source"] == "predicted")
            & (metrics[f"{RUN}status"] == "ok")
        ]
        scored = scored.drop_duplicates("image_id").sort_values(column)
        picked = pd.concat(
            [
                scored.head(EXAMPLES).assign(kind="worst"),
                scored.tail(1).assign(kind="best"),
            ]
        )
        for item in picked.itertuples():
            with np.load(folder / f"{item.image_id}.npz") as data:
                prediction = _predict(
                    task, parameters, str(row["method"]), data, manifest
                )
                key = next(
                    (
                        k
                        for k in ("ref_cells", "ref_nuclei")
                        if k in data.files and (task != "nuclear" or k == "ref_nuclei")
                    ),
                    None,
                )
                reference = (
                    data[key]
                    if key
                    else next(
                        (
                            data[k]
                            for k in ("ref_cell_foreground", "ref_nuclei_foreground")
                            if k in data.files
                        ),
                        None,
                    )
                )
                shown = (
                    data["cell_image"]
                    if task != "nuclear" and "cell_image" in data.files
                    else data["nuclei_image"]
                )
                if prediction is None or reference is None:
                    continue
                box = _window(reference)
                canvas = Image.new("RGB", (3 * TILE_PX, TILE_PX + 14), (24, 24, 24))
                for index, (title, labels) in enumerate(
                    (
                        ("image", None),
                        ("reference", reference.astype(np.int64)),
                        (f"{row['label']}", prediction),
                    )
                ):
                    canvas.paste(
                        _tile(shown.astype(np.float32), labels, box),
                        (index * TILE_PX, 14),
                    )
                    ImageDraw.Draw(canvas).text(
                        (index * TILE_PX + 3, 1), title[:40], fill=(255, 255, 255)
                    )
            safe = "".join(c if c.isalnum() else "_" for c in str(item.image_id))[:40]
            figures.mkdir(parents=True, exist_ok=True)
            picture = figures / f"{name}_{task}_{item.kind}_{safe}.png"
            canvas.save(picture)
            out += [
                f"- {task}, {item.kind} ({column.removeprefix(REFERENCE)} {getattr(item, column):.3f}): `{item.image_id}`",
                f"  ![{item.kind} {safe}]({figures.name}/{picture.name})",
                "",
            ]
    return out


def quality_sections(name: str, root: Path) -> list[str]:
    out: list[str] = []
    validation = _read(root, "quality_validation")
    if validation is not None:
        top = validation.reindex(
            validation["pooled_spearman"].abs().sort_values(ascending=False).index
        ).head(12)
        out += [
            f"### {name}: image-quality measurements against a known condition",
            "",
            markdown_table(
                top[
                    [
                        "condition",
                        "measurement",
                        "pooled_spearman",
                        "within_stack_mean_spearman",
                        "stacks",
                        "share_of_stacks_tracking",
                    ]
                ]
            ),
            "",
        ]
    degradations = _read(root, "quality_degradations")
    if degradations is not None:
        wide = degradations.pivot_table(
            index="measurement", columns="degradation", values="mean_spearman"
        ).reset_index()
        out += [
            f"### {name}: controlled degradations",
            "",
            "Mean per-image Spearman between degradation strength and the measurement. Near +1 or -1 means the measurement follows the degradation.",
            "",
            markdown_table(wide),
            "",
        ]
    return out


def build(results: Path, manifests: Path, datasets: dict[str, Path], out: Path) -> Path:
    names = sorted(
        p.name
        for p in results.iterdir()
        if (p.is_dir() and (p / "image_measurements.parquet").exists())
        or (p / "quality_validation.parquet").exists()
    )
    summaries = {
        n: s
        for n in names
        if (s := _read(results / n, "dataset_summary")) is not None and not s.empty
    }
    lines = ["# CP Anywhere benchmark report", "", f"Datasets: {', '.join(names)}.", ""]
    used = {
        n: len(frame)
        for n in names
        if (frame := _read(results / n, "image_measurements")) is not None
    }
    lines += compatibility(manifests, names, used)
    if summaries:
        lines += accuracy(summaries) + selection(summaries) + gains(results, names)
    lines += ["## Performance by crowding and blur", ""]
    for name in names:
        lines += by_condition(name, results / name)
    lines += ["## Failed and unavailable candidates, and cost", ""]
    for name in names:
        lines += failures_and_cost(name, results / name)
    lines += ["## Image-quality measurements", ""]
    for name in names:
        lines += quality_sections(name, results / name)
    lines += ["## Examples", ""]
    for name, folder in datasets.items():
        if name in names:
            lines += examples(name, results / name, folder, out / "figures")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--manifests", type=Path, default=Path("benchmarks/datasets/manifests")
    )
    parser.add_argument("--dataset", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    datasets = {
        s.partition("=")[0]: Path(s.partition("=")[2]).expanduser()
        for s in args.dataset
    }
    print(build(args.results, args.manifests, datasets, args.out))


if __name__ == "__main__":
    main()
