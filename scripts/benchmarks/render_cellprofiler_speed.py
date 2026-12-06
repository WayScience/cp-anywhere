"""Write the CellProfiler speed tables in docs/cellprofiler-speed.md from the report.

The tables come only from benchmarks/reports/cellprofiler-speed.json, so the
page cannot drift from the measurements.

    uv run --no-sync python scripts/benchmarks/render_cellprofiler_speed.py
    uv run --no-sync python scripts/benchmarks/render_cellprofiler_speed.py --check
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "benchmarks/reports/cellprofiler-speed.json"
DOC = ROOT / "docs/cellprofiler-speed.md"
BEGIN = "<!-- cellprofiler-speed:begin -->"
END = "<!-- cellprofiler-speed:end -->"
TITLES = {
    "identify_and_intensity": "Identify objects + object intensity",
    "size_shape": "+ size and shape (nuclei, cells)",
    "texture": "+ texture",
    "granularity": "+ granularity",
    "colocalization": "+ colocalization",
    "intensity_distribution": "+ intensity distribution",
}


def _table(
    header: Sequence[str], rows: Sequence[Sequence[str]], right: set[int]
) -> str:
    """A GitHub table padded the way mdformat writes it, so hooks leave it alone."""
    widths = [
        max(len(header[i]), *(len(row[i]) for row in rows)) for i in range(len(header))
    ]

    def line(cells: Sequence[str]) -> str:
        padded = [
            cell.rjust(widths[i]) if i in right else cell.ljust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return "| " + " | ".join(padded) + " |"

    rule = [
        "-" * (widths[i] - 1) + ":" if i in right else "-" * widths[i]
        for i in range(len(header))
    ]
    return "\n".join([line(header), line(rule), *(line(row) for row in rows)])


FINE_SECONDS = 10.0


def _seconds(value: float) -> str:
    """Three decimals below ten seconds, two above."""
    return f"{value:.3f}" if value < FINE_SECONDS else f"{value:.2f}"


def _sizes(report: dict, names: list[str]) -> str:
    """Image sides, from the field table for fields and from the name for mosaics."""
    shapes = {e["id"]: e["shape"][0] for e in report["fields"] if "id" in e}
    sides = {
        2 * int(name.split("-")[1].removesuffix("px"))
        if name.startswith("mosaic-")
        else shapes[name]
        for name in names
    }
    return " / ".join(f"{side}x{side}" for side in sorted(sides))


CAUSES = {
    "cellprofiler_float32_slope": "CellProfiler's float32 solve",
    "cellprofiler_host_arccos": "CellProfiler's host `arccos`",
    None: "not explained",
}


def _differing_rows(title: str, differing: dict[str, dict]) -> list[list[str]]:
    """One row per object, feature family and cause, e.g. all Zernike columns."""
    groups: dict[tuple[str, str | None], dict] = {}
    for name, detail in differing.items():
        family = re.sub(r"(_\d+)+$", "_*", name.replace("|", "."))
        cause = detail.get("explained_by")
        group = groups.setdefault(
            (family, cause), {"columns": 0, "image_sets": 0, "gap": 0.0}
        )
        group["columns"] += 1
        group["image_sets"] = max(group["image_sets"], detail["image_sets"])
        gap = detail["max_abs_difference"]
        group["gap"] = (
            None if gap is None or group["gap"] is None else max(group["gap"], gap)
        )
    ordered = sorted(groups.items(), key=lambda pair: -(pair[1]["gap"] or float("inf")))
    return [
        [
            title,
            f"`{family}`",
            str(group["columns"]),
            str(group["image_sets"]),
            "different shape" if group["gap"] is None else f"{group['gap']:.3g}",
            CAUSES[cause],
        ]
        for (family, cause), group in ordered
    ]


def _explanation_text(report: dict) -> list[str]:
    """One paragraph per explained cause, with the numbers from the report."""
    paragraphs = []
    for item in report.get("explanations", []):
        if item["reason"] == "cellprofiler_float32_slope":
            paragraphs.append(
                "**Slope.** CellProfiler solves the whole-image slope with a "
                "float32 least-squares routine. Against the exact float64 "
                "solution of the same pixels, CellProfiler is off by "
                f"{item['cellprofiler_min_relative_error']:.1e} to "
                f"{item['cellprofiler_max_relative_error']:.1e} (relative), and "
                "cp-anywhere is "
                + (
                    "equal to it "
                    if item["cp_anywhere_equals_float64_solution"]
                    else "not equal to it "
                )
                + "(largest relative gap "
                + f"{item['cp_anywhere_max_relative_error']:.1e}). "
                "That error comes from single-precision arithmetic, and "
                "cp-anywhere does not copy it."
            )
        elif item["reason"] == "cellprofiler_host_arccos":
            left = item["columns_still_different_with_sleef_arccos"]
            paragraphs.append(
                "**Zernike.** The circle around each object comes from "
                "`numpy.arccos`. On this machine NumPy uses the system math "
                f"library, which differs from SLEEF's `arccos` for "
                f"{item['host_arccos_differs_from_sleef']:.0%} of random inputs; "
                "cp-anywhere uses the SLEEF routine on every platform so Python, "
                "Rust and the browser agree. The image sets that differ "
                f"({', '.join(f'`{f}`' for f in item['image_sets'])}) were run "
                "through CellProfiler again with only `arccos` swapped for the "
                "SLEEF routine. "
                + (
                    "Every Zernike column then equals cp-anywhere."
                    if not left
                    else f"{len(left)} columns still differed."
                )
            )
    return paragraphs


def render(report: dict) -> str:
    """The generated part of the page."""
    rows = []
    for pipeline in report["pipelines"]:
        for mosaic in (False, True):
            names = [
                name
                for name in pipeline["fields"]
                if name.startswith("mosaic-") == mosaic
            ]
            if not names:
                continue
            data = [pipeline["fields"][name] for name in names]
            speedups = [item["speedup"] for item in data]
            rows.append(
                [
                    TITLES[pipeline["id"]] if not mosaic else "",
                    _sizes(report, names),
                    str(len(names)),
                    _seconds(
                        statistics.median(i["cellprofiler_median_s"] for i in data)
                    ),
                    _seconds(
                        statistics.median(i["cp_anywhere_median_s"] for i in data)
                    ),
                    f"{statistics.median(speedups):.1f}x",
                    f"{min(speedups):.1f}x to {max(speedups):.1f}x",
                ]
            )
    timing = _table(
        [
            "Pipeline",
            "Image size (px)",
            "Image sets",
            "CellProfiler (s)",
            "cp-anywhere (s)",
            "Speedup (median)",
            "Speedup (range)",
        ],
        rows,
        {2, 3, 4, 5, 6},
    )
    cold = report["cold_start"]
    cold_rows = [
        [
            "CellProfiler 4.2.8",
            _seconds(cold["cellprofiler_median_s"]),
            ", ".join(_seconds(v) for v in cold["cellprofiler_s"]),
        ],
        [
            "cp-anywhere",
            _seconds(cold["cp_anywhere_median_s"]),
            ", ".join(_seconds(v) for v in cold["cp_anywhere_s"]),
        ],
    ]
    cold_table = _table(["Engine", "Median (s)", "Samples (s)"], cold_rows, {1, 2})
    checks = report["output_checks"]
    identical = sum(all(c["labels_identical"].values()) for c in checks)
    agreement = report["measurement_agreement"]
    agree_rows = []
    differ_rows = []
    for pipeline in report["pipelines"]:
        item = agreement[pipeline["id"]]
        differing = item["columns_that_differ"]
        agree_rows.append(
            [
                TITLES[pipeline["id"]],
                str(item["columns_compared"]),
                str(item["columns_matching_as_emitted"]),
                str(item["columns_matching"]),
                str(len(item["columns_only_in_cp_anywhere"])),
            ]
        )
        differ_rows.extend(_differing_rows(TITLES[pipeline["id"]], differing))
    agree_table = _table(
        [
            "Pipeline",
            "Columns compared",
            "Equal as written",
            "Equal after lining up IDs",
            "Extra columns in cp-anywhere",
        ],
        agree_rows,
        {1, 2, 3, 4},
    )
    differ_table = (
        _table(
            [
                "Pipeline",
                "Column (object.feature)",
                "Columns",
                "Most image sets",
                "Largest absolute difference",
                "Cause",
            ],
            differ_rows,
            {2, 3, 4},
        )
        if differ_rows
        else "Every compared column was equal."
    )
    skipped = [
        f"`{p['id']}` on {len(p['unsupported_by_cp_anywhere'])} image sets"
        for p in report["pipelines"]
        if p["unsupported_by_cp_anywhere"]
    ]
    skipped_note = (
        "cp-anywhere refused " + ", ".join(skipped) + "; those are not timed."
        if skipped
        else "cp-anywhere ran every image set in every pipeline."
    )
    tolerance = next(iter(agreement.values()))["tolerance"]
    slower = [
        f"{TITLES[p['id']]} ({_sizes(report, names)})"
        for p in report["pipelines"]
        for names in (
            [n for n in p["fields"] if n.startswith("mosaic-")],
            [n for n in p["fields"] if not n.startswith("mosaic-")],
        )
        if names and statistics.median(p["fields"][n]["speedup"] for n in names) < 1
    ]
    slower_note = (
        "cp-anywhere was slower than CellProfiler on: " + "; ".join(slower) + "."
        if slower
        else "cp-anywhere was faster in every row."
    )
    method = report["method"]
    machine = report["machine"]
    cp = report["cellprofiler"]
    mine = report["cp_anywhere"]
    return "\n\n".join(
        [
            "## Results",
            f"Machine: {mine['platform']}, {machine['logical_cpus']} logical CPUs. "
            f"CellProfiler {cp['cellprofiler_version']} "
            f"(commit `{cp['source_commit'][:12]}`, Python {cp['python']}). "
            f"cp-anywhere {mine['version']} (Python {mine['python']}, release build). "
            f"Each time is the median of {method['repeats']} timed runs after "
            f"{method['warmups']} warmup run, per image set, then the median over "
            "image sets.",
            timing,
            skipped_note,
            slower_note,
            "A mosaic joins four different fields from the same cohort into one "
            "larger image. It tests larger images with real texture. It is not a "
            "new microscope field.",
            "## Output check",
            f"Before any time was kept, the object labels of every run were "
            f"compared. {identical} of {len(checks)} image sets gave identical "
            "labels for every object set from both engines.",
            "Every measurement column that cp-anywhere writes was also compared "
            "with the CellProfiler column of the same name, with the project "
            f"tolerance (`rtol` {tolerance['rtol']:g}, `atol` {tolerance['atol']:g}). "
            "A column counts as equal only if every object in every image set "
            "is within it:",
            agree_table,
            "Columns that were not equal on these real fields:",
            differ_table,
            *_explanation_text(report),
            "## Fresh process",
            f"One image set through `{report['cold_start']['pipeline']}`, in a "
            "new process that imports the package, loads the `.cppipe`, and runs "
            "it once:",
            cold_table,
            "## Data",
            f"{method['data']['dataset']}, archives checked by SHA-256: "
            + ", ".join(
                f"`{kind}` `{digest[:12]}`"
                for kind, digest in method["data"]["archives"].items()
            )
            + ". Six non-grayscale fields are left out, as in the batch benchmark.",
        ]
    )


def main() -> None:
    """Rewrite or check the generated block of the page."""
    parser = argparse.ArgumentParser(description="Render the CellProfiler speed page.")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = DOC.read_text()
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    body = render(json.loads(REPORT.read_text()))
    new = f"{head}{BEGIN}\n\n{body}\n\n{END}{tail}"
    if args.check:
        if new != text:
            raise SystemExit(f"{DOC} is out of date; rerun without --check")
        return
    DOC.write_text(new)


if __name__ == "__main__":
    main()
