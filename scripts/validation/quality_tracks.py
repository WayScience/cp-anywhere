"""Check image-quality measurements against known image conditions.

Two checks, both reported as rank correlations so a reader can see which
measurements follow a condition and which do not:

1. Known conditions in a dataset: BBBC006 records the focus offset of every image
   and BBBC005 records the blur filter size. A measurement that tracks focus should
   change in one direction as the condition grows, inside each stack of images of
   the same scene (``within_stack``) and over the whole dataset (``pooled``).
2. Controlled degradations of real images: blur, noise, saturation and an uneven
   illumination gradient are added to the original images at known strengths, so the
   expected direction is known and every original image is its own control.

A measurement is not a verdict: ``spearman`` near +1 or -1 means the measurement
tracks the condition. Near 0 means it does not, which is a fair finding for a
measurement that was never meant to track that condition.

    uv run --no-sync python -m scripts.validation.quality_tracks \\
        --dataset bbbc006=../celldata_adapters/bbbc006/bbbc006 --out results/bbbc006 \\
        --condition meta_z_offset_from_published_peak_um --stack meta_well meta_field
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cp_anywhere import quality
from scripts.validation.candidate_results import (
    _MEASURE_ONLY,
    FEATURE,
    SEED,
    illumination_cv,
    load_dataset,
    scalar_conditions,
)

DEGRADATIONS: dict[str, tuple[float, ...]] = {
    "blur": (0.0, 1.0, 2.0, 3.0, 4.0),
    "noise": (0.0, 0.02, 0.05, 0.1, 0.2),
    "saturation": (1.0, 0.999, 0.99, 0.95, 0.9),
    "illumination": (0.0, 0.1, 0.2, 0.4, 0.6),
}
MEASURE = (
    FEATURE + "ImageQuality_",
    FEATURE + "Intensity_",
    FEATURE + "Threshold_",
    FEATURE + "illumination_",
)
GOOD_RHO = 0.8


def measurements(images: dict[str, np.ndarray]) -> dict[str, float]:
    """The image's quality and illumination measurements, with no segmentation."""
    profile = quality.QcProfile.from_criteria(
        name="measure_only", version="1", criteria=[_MEASURE_ONLY]
    )
    report = quality.assess_image(images, profile)
    out = {f"{FEATURE}{key}": float(value) for key, value in report.metrics.items()}
    for channel, plane in images.items():
        out[f"{FEATURE}illumination_cv_{channel}"] = illumination_cv(plane)
    return out


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return image
    radius = max(int(np.ceil(3 * sigma)), 1)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    padded = np.pad(image, radius, mode="reflect")
    height, width = image.shape
    rows = sum(kernel[i] * padded[i : i + height, :] for i in range(kernel.size))
    return sum(kernel[i] * rows[:, i : i + width] for i in range(kernel.size))


def degrade(image: np.ndarray, kind: str, level: float, seed: int) -> np.ndarray:
    """One controlled degradation of an image in [0, 1]. Level zero changes nothing."""
    if kind == "blur":
        out = gaussian_blur(image.astype(np.float64), level)
    elif kind == "noise":
        rng = np.random.default_rng(seed)
        scale = float(np.percentile(image, 99))
        out = image + rng.normal(0.0, level * scale, image.shape)
    elif kind == "saturation":
        out = np.minimum(image, np.quantile(image, level))
    elif kind == "illumination":
        ramp = np.linspace(-1.0, 1.0, image.shape[1])[None, :]
        out = image * (1.0 + level * ramp)
    else:
        raise ValueError(f"unknown degradation {kind!r}")
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() and rb.std() else float("nan")


def measurement_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c.startswith(MEASURE)]


def validate_conditions(
    images: pd.DataFrame, condition: str, stack: list[str], *, absolute: bool = True
) -> pd.DataFrame:
    """Rank correlation of each measurement with a known condition."""
    level = images[condition].astype(float)
    level = level.abs() if absolute else level
    rows = []
    for column in measurement_columns(images):
        values = images[column].astype(float)
        pooled = _rho(level.to_numpy(), values.to_numpy())
        inside = []
        for _, part in images.assign(_level=level).groupby(stack):
            if len(part) >= 4:  # noqa: PLR2004
                inside.append(
                    _rho(
                        part["_level"].to_numpy(), part[column].astype(float).to_numpy()
                    )
                )
        inside_array = np.array([v for v in inside if not np.isnan(v)])
        rows.append(
            {
                "condition": condition,
                "measurement": column.removeprefix(FEATURE),
                "pooled_spearman": pooled,
                "within_stack_mean_spearman": float(inside_array.mean())
                if inside_array.size
                else float("nan"),
                "stacks": int(inside_array.size),
                "share_of_stacks_tracking": float(
                    (np.abs(inside_array) >= GOOD_RHO).mean()
                )
                if inside_array.size
                else float("nan"),
                "share_of_stacks_same_direction": float(
                    (np.sign(inside_array) == np.sign(pooled)).mean()
                )
                if inside_array.size
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def degradation_table(
    name: str, folder: Path, limit: int | None, seed: int
) -> pd.DataFrame:
    """Measurements of every image at every degradation level."""
    _, fields = load_dataset(folder)
    rows: list[dict[str, Any]] = []
    for item in fields[:limit]:
        with np.load(folder / f"{item['id']}.npz") as data:
            original = {
                channel: data[key].astype(np.float32)
                for channel, key in (
                    ("nuclei", "nuclei_image"),
                    ("cells", "cell_image"),
                )
                if key in data.files
            }
        for kind, levels in DEGRADATIONS.items():
            for level in levels:
                degraded = {
                    c: degrade(p, kind, level, seed) for c, p in original.items()
                }
                rows.append(
                    {
                        "dataset": name,
                        "image_id": item["id"],
                        "degradation": kind,
                        "level_index": levels.index(level),
                        "level": level,
                        **measurements(degraded),
                    }
                )
    return pd.DataFrame(rows)


def degradation_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per image, rank correlation of each measurement with the degradation level."""
    rows = []
    for raw_key, group in table.groupby(["dataset", "degradation"]):
        dataset, kind = raw_key if isinstance(raw_key, tuple) else (raw_key, "")
        for column in measurement_columns(group):
            per_image = [
                _rho(part["level_index"].to_numpy(), part[column].to_numpy())
                for _, part in group.groupby("image_id")
            ]
            values = np.array([v for v in per_image if not np.isnan(v)])
            rows.append(
                {
                    "dataset": dataset,
                    "degradation": kind,
                    "measurement": column.removeprefix(FEATURE),
                    "images": int(values.size),
                    "mean_spearman": float(values.mean())
                    if values.size
                    else float("nan"),
                    "share_tracking": float((np.abs(values) >= GOOD_RHO).mean())
                    if values.size
                    else float("nan"),
                    "share_same_direction": float(
                        (np.sign(values) == np.sign(values.mean())).mean()
                    )
                    if values.size
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def _measured_images(name: str, folder: Path, limit: int | None) -> pd.DataFrame:
    _, fields = load_dataset(folder)
    rows = []
    for item in fields[:limit]:
        with np.load(folder / f"{item['id']}.npz") as data:
            images = {
                channel: data[key].astype(np.float32)
                for channel, key in (
                    ("nuclei", "nuclei_image"),
                    ("cells", "cell_image"),
                )
                if key in data.files
            }
        rows.append(
            {
                "dataset": name,
                "image_id": item["id"],
                "group_id": item.get("group", item["id"]),
                **scalar_conditions(item),
                **measurements(images),
            }
        )
    return pd.DataFrame(rows)


def run(
    name: str,
    folder: Path,
    out: Path,
    condition: str | None,
    stack: list[str] | None,
    limit: int | None,
    *,
    degradations: bool = False,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Write the tables that apply: a known condition and/or controlled degradations."""
    out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}
    if condition:
        images = _measured_images(name, folder, limit)
        tables["quality_validation"] = validate_conditions(
            images, condition, stack or ["group_id"]
        ).assign(dataset=name)
    if degradations:
        table = degradation_table(name, folder, limit, seed)
        tables["quality_degradations"] = degradation_summary(table)
    for key, frame in tables.items():
        frame.to_parquet(out / f"{key}.parquet", index=False)
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, metavar="NAME=DIR")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--condition", default=None, help="a meta_ column with a known condition"
    )
    parser.add_argument(
        "--stack",
        nargs="+",
        default=None,
        help="columns that identify one stack of images of a scene",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--degradations", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    name, _, folder = args.dataset.partition("=")
    tables = run(
        name,
        Path(folder).expanduser(),
        args.out,
        args.condition,
        args.stack,
        args.limit,
        degradations=args.degradations,
        seed=args.seed,
    )
    if "quality_validation" in tables:
        result = tables["quality_validation"]
        print(
            result.sort_values("pooled_spearman", key=abs, ascending=False)
            .round(3)
            .head(15)
            .to_string(index=False)
        )
    if "quality_degradations" in tables:
        print(tables["quality_degradations"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
