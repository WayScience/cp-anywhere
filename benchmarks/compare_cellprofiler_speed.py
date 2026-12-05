"""Time cp-anywhere against original CellProfiler 4.2.8 on real BBBC007 fields.

Both engines run the same `.cppipe` files on the same pixels, one image set at
a time, on one machine, one after the other. CellProfiler runs in the pinned
reference environment (`reference/install.sh`). The script also checks that
the two engines return identical object labels, so a speedup is never reported
for different results.

    bash reference/install.sh
    uv run --frozen maturin develop --release --uv
    uv run --no-sync python -m benchmarks.compare_cellprofiler_speed

BBBC007 (CC0) is downloaded once and checked against pinned hashes.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import cp_anywhere as cp
from scripts.validation.bbbc007_data import prepare_fields, sha256, source_archives

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "benchmarks/cellprofiler_worker.py"
REPORT = ROOT / "benchmarks/reports/cellprofiler-speed.json"
SOURCE_COMMIT = "2df090ff281cff80943fe679a1c3192fbda9cd6d"
# Each pipeline starts with primary, secondary and tertiary objects on DNA and
# a second stain, then adds one family of measurements.
PIPELINES = {
    "identify_and_intensity": "fixtures/cppipe/tertiary/no_shrink.cppipe",
    "size_shape": "fixtures/cppipe/size_shape/no_shrink.cppipe",
    "texture": "fixtures/cppipe/texture/no_shrink.cppipe",
    "granularity": "fixtures/cppipe/granularity/no_shrink.cppipe",
    "colocalization": "fixtures/cppipe/colocalization/no_shrink.cppipe",
    "intensity_distribution": "fixtures/cppipe/intensity_distribution/no_shrink.cppipe",
}
MOSAIC_SIDE = 2


def _fields(data_dir: Path, work: Path) -> tuple[dict[str, dict[str, str]], list[dict]]:
    """Save each image channel and 2x2 mosaic as .npy; return paths and sources."""
    cohorts, excluded = prepare_fields(source_archives(data_dir), work)
    fields = [field for cohort in cohorts.values() for field in cohort]
    saved: dict[str, dict[str, str]] = {}
    for field in fields:
        saved[field["id"]] = {"DNA": field["DNA"], "Stain": field["Actin"]}
    needed = MOSAIC_SIDE**2
    by_shape: dict[tuple[int, ...], list[dict]] = {}
    for field in fields:
        by_shape.setdefault(tuple(field["shape"]), []).append(field)
    mosaics = [
        (f"mosaic-{shape[0]}px-{index // needed + 1}", same[index : index + needed])
        for shape, same in sorted(by_shape.items())
        for index in range(0, len(same) - needed + 1, needed)
    ]
    for name, group in mosaics:
        paths = {}
        for channel, key in (("DNA", "DNA"), ("Stain", "Actin")):
            rows = [
                np.hstack([np.load(work / f[key]) for f in group[r::MOSAIC_SIDE]])
                for r in range(MOSAIC_SIDE)
            ]
            paths[channel] = f"arrays/{name}-{channel}.npy"
            np.save(work / paths[channel], np.vstack(rows))
        saved[name] = paths
    sources = [
        {"id": f["id"], "shape": f["shape"], "sources": f["sources"]} for f in fields
    ]
    return saved, [*sources, {"excluded_non_grayscale": len(excluded)}]


def _time_cp_anywhere(
    cases: list[dict], work: Path, warmups: int, repeats: int
) -> tuple[list[dict], dict, dict]:
    runs, labels, measurements = [], {}, {}
    for case in cases:
        pipeline = cp.load_pipeline(ROOT / case["pipeline"])
        images = {
            name: {k: np.load(work / v) for k, v in channels.items()}
            for name, channels in case["fields"].items()
        }
        seconds: dict[str, list[float]] = {name: [] for name in images}
        case["unsupported"] = {}
        for turn in range(warmups + repeats):
            for name, field in images.items():
                if name in case["unsupported"]:
                    continue
                start = time.perf_counter()
                try:
                    primary, derived, measured = pipeline.run(field)
                except ValueError as error:
                    # cp-anywhere refuses some inputs. Keep the reason, not a time.
                    case["unsupported"][name] = f"{type(error).__name__}: {error}"
                    seconds.pop(name)
                    continue
                elapsed = time.perf_counter() - start
                if turn >= warmups:
                    seconds[name].append(elapsed)
                if turn == 0:
                    labels[(case["id"], name)] = {
                        key: result.labels
                        for key, result in {**primary, **derived}.items()
                    }
                    if measured is None:
                        raise ValueError(f"{case['id']} returned no measurements")
                    measurements[(case["id"], name)] = measured
        runs.append(
            {
                "id": case["id"],
                "unsupported": case["unsupported"],
                "seconds": seconds,
                "median_seconds": {k: statistics.median(v) for k, v in seconds.items()},
            }
        )
        total = sum(statistics.median(v) for v in seconds.values())
        print(
            f"cp-anywhere {case['id']}: {total:.3f} s total, "
            f"{len(case['unsupported'])} unsupported",
            flush=True,
        )
    return runs, labels, measurements


# The project's own column tolerance, from spec/features.yaml.
RTOL, ATOL = 1e-9, 1e-10


def _by_present_object(
    name: str, values: np.ndarray, present: np.ndarray, *, positional: bool
) -> np.ndarray:
    """One value per present object, in ID order, from a size and shape column.

    With gaps in the object IDs, CellProfiler's size and shape columns do not
    line up. Zernike and Feret columns have a slot for every ID up to the
    largest (gaps are NaN or 0). Every other column holds one value per
    present object, and three of them are padded with zeros up to the largest
    ID. cp-anywhere puts every value in the slot of its own ID and leaves gap
    IDs NaN (`positional`). Other measurement families are returned as they
    are, because both engines already lay them out the same way.
    """
    if not name.startswith("AreaShape_") or len(values) == len(present):
        return values
    slots = int(present.max(initial=0))
    if len(values) != slots:
        return values
    if positional:
        return values[present - 1]
    gaps = np.setdiff1d(np.arange(1, slots + 1), present) - 1
    # A positional column is empty (NaN or 0) at the gap IDs; a padded one has
    # its zeros at the end instead.
    if np.all(np.isnan(values[gaps]) | (values[gaps] == 0)):
        return values[present - 1]
    return values[: len(present)]


def _compare_measurements(  # noqa: C901
    cases: list[dict],
    work: Path,
    measured: dict,
    results: str = "cellprofiler",
    only_fields: dict[str, list[str]] | None = None,
) -> dict:
    """Compare every cp-anywhere column with the CellProfiler column of that name.

    CellProfiler also writes bookkeeping columns (counts, locations, parents)
    that cp-anywhere does not claim, so those are counted but not compared.
    A column that differs is kept with how many image sets it differs in and
    its largest absolute difference. Gaps in object IDs are handled by
    `_by_present_object`, so every object is compared with itself.
    """
    per_pipeline = {}
    for case in cases:
        compared = matched = as_emitted = cp_only = 0
        extra: set[str] = set()
        differing: dict[str, dict] = {}
        for field in case["fields"]:
            if field in case["unsupported"]:
                continue
            if only_fields is not None and field not in only_fields.get(case["id"], ()):
                continue
            theirs = np.load(work / results / f"{case['id']}-{field}-measurements.npz")
            objects = np.load(work / results / f"{case['id']}-{field}.npz")
            mine = measured[(case["id"], field)]
            seen = set()
            for scope, columns in mine.features.items():
                present = (
                    np.unique(objects[scope][objects[scope] > 0])
                    if scope in objects.files
                    else np.zeros(0, dtype=np.int64)
                )
                for feature, values in columns.items():
                    key = f"{scope}|{feature}"
                    seen.add(key)
                    if key not in theirs.files:
                        extra.add(key)
                        continue
                    compared += 1
                    a = np.atleast_1d(np.asarray(values, dtype=np.float64))
                    b = np.atleast_1d(theirs[key])
                    # Strict: both columns exactly as each engine wrote them.
                    as_emitted += int(
                        a.shape == b.shape
                        and np.allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
                    )
                    if scope != "Image":
                        a = _by_present_object(feature, a, present, positional=True)
                        b = _by_present_object(feature, b, present, positional=False)
                    if a.shape == b.shape and np.allclose(
                        a, b, rtol=RTOL, atol=ATOL, equal_nan=True
                    ):
                        matched += 1
                        continue
                    gap = (
                        float(np.nanmax(np.abs(a - b)))
                        if a.shape == b.shape and a.size
                        else None
                    )
                    entry = differing.setdefault(
                        key, {"image_sets": 0, "max_abs_difference": 0.0}
                    )
                    entry["image_sets"] += 1
                    if gap is None:
                        entry["max_abs_difference"] = None
                    elif entry["max_abs_difference"] is not None:
                        entry["max_abs_difference"] = max(
                            entry["max_abs_difference"], gap
                        )
            cp_only += len(set(theirs.files) - seen)
        per_pipeline[case["id"]] = {
            "tolerance": {"rtol": RTOL, "atol": ATOL},
            "columns_compared": compared,
            "columns_matching": matched,
            "columns_matching_as_emitted": as_emitted,
            "columns_only_in_cp_anywhere": sorted(extra),
            "columns_that_differ": dict(sorted(differing.items())),
            "cellprofiler_only_columns_not_compared": cp_only,
        }
    return per_pipeline


def _explain_slope(
    cases: list[dict], work: Path, measured: dict, agreement: dict
) -> dict | None:
    """Show that a Slope difference is CellProfiler's float32 solve, not ours.

    CellProfiler hands float32 pixels to a float32 LAPACK least-squares solver,
    so its Slope carries single-precision rounding error. The exact float64
    solution of the same pixels is the reference here.
    """
    case = next((c for c in cases if c["id"] == "colocalization"), None)
    columns = [
        key
        for key in agreement.get("colocalization", {}).get("columns_that_differ", {})
        if key.startswith("Image|Correlation_Slope_")
    ]
    if case is None or not columns:
        return None
    mine_error, theirs_error = [], []
    for key in columns:
        first, second = key.removeprefix("Image|Correlation_Slope_").split("_")
        for field, channels in case["fields"].items():
            x = np.load(work / channels[first]).astype(np.float64).ravel()
            y = np.load(work / channels[second]).astype(np.float64).ravel()
            exact = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), y, rcond=None)[
                0
            ][0]
            theirs = float(
                np.ravel(
                    np.load(
                        work
                        / "cellprofiler"
                        / f"colocalization-{field}-measurements.npz"
                    )[key]
                )[0]
            )
            ours = float(
                np.ravel(
                    measured[("colocalization", field)].features["Image"][
                        key.removeprefix("Image|")
                    ]
                )[0]
            )
            mine_error.append(abs(ours - exact) / abs(exact))
            theirs_error.append(abs(theirs - exact) / abs(exact))
    return {
        "columns": columns,
        "reason": "cellprofiler_float32_slope",
        "cp_anywhere_equals_float64_solution": bool(max(mine_error) <= RTOL),
        "cp_anywhere_max_relative_error": max(mine_error),
        "cellprofiler_max_relative_error": max(theirs_error),
        "cellprofiler_min_relative_error": min(theirs_error),
    }


def _explain_zernike(  # noqa: PLR0913
    cases: list[dict],
    work: Path,
    measured: dict,
    agreement: dict,
    *,
    reference_python: Path,
    source: Path,
) -> dict | None:
    """Rerun CellProfiler with SLEEF's arccos on the image sets with Zernike gaps.

    The minimum enclosing circle behind the Zernike columns takes its vertices
    from `numpy.arccos`, and ties between nearly equal angles decide the
    circle. The host's libm and SLEEF round differently, so a rare object
    gets another circle. If CellProfiler agrees with cp-anywhere once only
    that function changes, the difference is the host's math library.
    """
    case = next((c for c in cases if c["id"] == "size_shape"), None)
    keys = [
        key
        for key in agreement.get("size_shape", {}).get("columns_that_differ", {})
        if "AreaShape_Zernike_" in key
    ]
    if case is None or not keys:
        return None
    fields = sorted(
        field
        for field in case["fields"]
        if field not in case["unsupported"]
        and _differs(case, field, work, measured, keys)
    )
    job = {
        "work_dir": str(work),
        "repeats": 1,
        "warmups": 0,
        "arccos": "sleef",
        "results_dir": "cellprofiler-sleef",
        "out": str(work / "cellprofiler-sleef.json"),
        "cases": [
            {
                "id": "size_shape",
                "pipeline": case["pipeline"],
                "fields": {f: case["fields"][f] for f in fields},
            }
        ],
    }
    (work / "job-sleef.json").write_text(json.dumps(job))
    subprocess.run(
        [str(reference_python), str(WORKER), str(work / "job-sleef.json")],
        check=True,
        env={**os.environ, "PYTHONPATH": str(source)},
        timeout=3600,
    )
    rerun = _compare_measurements(
        [case],
        work,
        measured,
        results="cellprofiler-sleef",
        only_fields={"size_shape": fields},
    )["size_shape"]
    host = json.loads((work / "cellprofiler.json").read_text())
    return {
        "columns": keys,
        "reason": "cellprofiler_host_arccos",
        "image_sets": fields,
        "host_arccos_differs_from_sleef": host["host_arccos_differs_from_sleef"],
        "columns_still_different_with_sleef_arccos": sorted(
            rerun["columns_that_differ"]
        ),
    }


def _differs(
    case: dict, field: str, work: Path, measured: dict, keys: list[str]
) -> bool:
    """Whether any of `keys` differs from CellProfiler in this image set."""
    theirs = np.load(work / "cellprofiler" / f"{case['id']}-{field}-measurements.npz")
    objects = np.load(work / "cellprofiler" / f"{case['id']}-{field}.npz")
    mine = measured[(case["id"], field)]
    for key in keys:
        scope, feature = key.split("|")
        present = np.unique(objects[scope][objects[scope] > 0])
        a = _by_present_object(
            feature,
            np.asarray(mine.features[scope][feature], float),
            present,
            positional=True,
        )
        b = _by_present_object(feature, theirs[key], present, positional=False)
        if not np.allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True):
            return True
    return False


def _cold_start(command: list[str], env: dict[str, str], samples: int) -> list[float]:
    """Wall time of a fresh process that imports, loads, and runs one field."""
    out = []
    for _ in range(samples):
        start = time.perf_counter()
        subprocess.run(command, check=True, env=env, capture_output=True, timeout=600)
        out.append(time.perf_counter() - start)
    return out


def _cpu_model() -> str:
    """The CPU name, from the OS, or `unknown`."""
    for command in (
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        ["sh", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"],
    ):
        try:
            found = subprocess.run(
                command, capture_output=True, text=True, check=True, timeout=10
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        if found:
            return found
    return "unknown"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30
    ).stdout.strip()


def _provenance(cases: list[dict]) -> dict:
    """What code and pipeline files produced the report.

    `dirty` is true when tracked files differ from `commit`. Such a report
    cannot be rebuilt from that commit alone.
    """
    return {
        "cp_anywhere_commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "pipelines": {
            case["id"]: {
                "path": PIPELINES[case["id"]],
                "sha256": sha256(ROOT / PIPELINES[case["id"]]),
            }
            for case in cases
        },
        "command": "uv run --no-sync python -m benchmarks.compare_cellprofiler_speed",
    }


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    """Run both engines, check outputs, and write the report."""
    parser = argparse.ArgumentParser(
        description="Time cp-anywhere against CellProfiler 4.2.8."
    )
    home = Path.home() / ".cache/cp-anywhere"
    parser.add_argument("--data-dir", type=Path, default=home / "bbbc007")
    parser.add_argument("--reference-root", type=Path, default=home / "reference")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--cold-samples", type=int, default=3)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=None)
    parser.add_argument("--quick", action="store_true", help="one pipeline, two fields")
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="refuse to run when tracked files differ from HEAD",
    )
    args = parser.parse_args()
    if args.require_clean and _provenance([])["dirty"]:
        parser.error("tracked files differ from HEAD; commit first")
    if args.require_clean and _provenance([])["dirty"]:
        parser.error("tracked files differ from HEAD; commit first (--require-clean)")

    reference_python = args.reference_root / "venv/bin/python"
    source = args.reference_root / "cellprofiler"
    head = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if head != SOURCE_COMMIT:
        raise SystemExit(f"CellProfiler source is {head}, expected {SOURCE_COMMIT}")
    names = args.pipelines or (
        ["identify_and_intensity"] if args.quick else list(PIPELINES)
    )

    with tempfile.TemporaryDirectory(prefix="cp-speed-") as temporary:
        work = Path(temporary)
        (work / "cellprofiler").mkdir()
        fields, sources = _fields(args.data_dir, work)
        if args.quick:
            fields = dict(list(fields.items())[:2])
        cases: list[dict[str, Any]] = [
            {
                "id": name,
                "pipeline": str(ROOT / PIPELINES[name]),
                "fields": fields,
            }
            for name in names
        ]
        job = {
            "work_dir": str(work),
            "repeats": args.repeats,
            "warmups": args.warmups,
            "out": str(work / "cellprofiler.json"),
            "cases": [dict(case) for case in cases],
        }
        (work / "job.json").write_text(json.dumps(job))
        env = {**os.environ, "PYTHONPATH": str(source)}
        subprocess.run(
            [str(reference_python), str(WORKER), str(work / "job.json")],
            check=True,
            env=env,
            timeout=6 * 3600,
        )
        theirs = json.loads((work / "cellprofiler.json").read_text())
        ours, labels, measured = _time_cp_anywhere(
            cases, work, args.warmups, args.repeats
        )

        checks: list[dict[str, Any]] = []
        for case in cases:
            for field in case["fields"]:
                if field in case["unsupported"]:
                    continue
                expected = np.load(work / "cellprofiler" / f"{case['id']}-{field}.npz")
                got = labels[(case["id"], field)]
                same = {
                    name: bool(
                        name in got and np.array_equal(got[name], expected[name])
                    )
                    for name in expected.files
                }
                checks.append(
                    {
                        "pipeline": case["id"],
                        "field": field,
                        "objects": {
                            name: int(expected[name].max()) for name in expected.files
                        },
                        "labels_identical": same,
                    }
                )
        agreement = _compare_measurements(cases, work, measured)
        explanations = [
            found
            for found in (
                _explain_slope(cases, work, measured, agreement),
                _explain_zernike(
                    cases,
                    work,
                    measured,
                    agreement,
                    reference_python=reference_python,
                    source=source,
                ),
            )
            if found is not None
        ]
        for explanation in explanations:
            holds = (
                explanation["cp_anywhere_equals_float64_solution"]
                if explanation["reason"] == "cellprofiler_float32_slope"
                else not explanation["columns_still_different_with_sleef_arccos"]
            )
            for key in explanation["columns"]:
                for item in agreement.values():
                    if key in item["columns_that_differ"]:
                        item["columns_that_differ"][key]["explained_by"] = (
                            explanation["reason"] if holds else None
                        )
        mismatched = [
            check for check in checks if not all(check["labels_identical"].values())
        ]
        if mismatched:
            print(json.dumps(mismatched, indent=2), file=sys.stderr)
            raise SystemExit("object labels differ; refusing to report timings")

        pipelines = []
        for mine, other in zip(ours, theirs["runs"], strict=True):
            per_field = {
                field: {
                    "cellprofiler_median_s": other["median_seconds"][field],
                    "cp_anywhere_median_s": mine["median_seconds"][field],
                    "speedup": other["median_seconds"][field]
                    / mine["median_seconds"][field],
                    "cellprofiler_samples_s": other["seconds"][field],
                    "cp_anywhere_samples_s": mine["seconds"][field],
                }
                for field in mine["median_seconds"]
            }
            pipelines.append(
                {
                    "id": mine["id"],
                    "source": PIPELINES[mine["id"]],
                    "fields": per_field,
                    "unsupported_by_cp_anywhere": mine["unsupported"],
                }
            )

        first = Path(cases[0]["pipeline"])
        one = next(iter(fields))
        np.save(work / "one-DNA.npy", np.load(work / fields[one]["DNA"]))
        np.save(work / "one-Stain.npy", np.load(work / fields[one]["Stain"]))
        mine_cmd = [
            sys.executable,
            "-c",
            "import numpy as np, cp_anywhere as cp;"
            f"p=cp.load_pipeline({str(first)!r});"
            f"p.run({{'DNA': np.load({str(work / 'one-DNA.npy')!r}),"
            f"'Stain': np.load({str(work / 'one-Stain.npy')!r})}})",
        ]
        theirs_cmd = [
            str(reference_python),
            "-c",
            "import sys, numpy as np;"
            f"sys.path.insert(0, {str(ROOT / 'benchmarks')!r});"
            "import cellprofiler_worker as w;"
            "w.install_selem_adapter();"
            f"p=w.load(__import__('pathlib').Path({str(first)!r}));"
            f"w.run_field(p, {{'DNA': np.load({str(work / 'one-DNA.npy')!r}),"
            f"'Stain': np.load({str(work / 'one-Stain.npy')!r})}})",
        ]
        cold: dict[str, Any] = {
            "pipeline": names[0],
            "cp_anywhere_s": _cold_start(
                mine_cmd, os.environ.copy(), args.cold_samples
            ),
            "cellprofiler_s": _cold_start(theirs_cmd, env, args.cold_samples),
        }
        for key in ("cp_anywhere", "cellprofiler"):
            cold[f"{key}_median_s"] = statistics.median(cold[f"{key}_s"])

        report = {
            "what": "Median seconds to run one image set through a whole .cppipe",
            "cellprofiler": {
                key: theirs[key]
                for key in ("engine", "cellprofiler_version", "python", "platform")
            }
            | {"source_commit": head},
            "cp_anywhere": {
                "version": importlib.metadata.version("cp-anywhere"),
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            "machine": {
                "machine": platform.machine(),
                "logical_cpus": os.cpu_count(),
                "cpu": _cpu_model(),
            },
            "provenance": _provenance(cases),
            "method": {
                "warmups": args.warmups,
                "repeats": args.repeats,
                "timer": "time.perf_counter around one image set (all modules)",
                "order": "CellProfiler first, then cp-anywhere; never concurrent",
                "mosaic": f"{MOSAIC_SIDE}x{MOSAIC_SIDE} tiles of distinct fields",
                "data": {
                    "dataset": "BBBC007 v1 (CC0)",
                    "archives": {
                        kind: sha256(path)
                        for kind, path in source_archives(args.data_dir).items()
                    },
                },
            },
            "pipelines": pipelines,
            "cold_start": cold,
            "output_checks": checks,
            "measurement_agreement": agreement,
            "explanations": explanations,
            "fields": sources,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
