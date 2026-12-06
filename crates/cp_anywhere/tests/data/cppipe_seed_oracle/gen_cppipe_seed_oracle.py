"""Regenerate ``cppipe_seed_oracle.json`` from the Python AutoSegment oracle.

Run from the repository root with the project environment:

    uv run --frozen python crates/cp_anywhere/tests/data/cppipe_seed_oracle/gen_cppipe_seed_oracle.py

Every case holds the exact input pipeline text, the settings that were applied,
and what ``cp_anywhere._autosegment_cppipe`` returned: the loaded seed (or the
error message), and the exact exported pipeline text (or the error message).
Line endings are preserved byte-for-byte (files are read with ``newline=""``).
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from typing import Any

from cp_anywhere._autosegment_cppipe import load_seed, write_cppipe
from cp_anywhere.autosegment import ClassicalPipeline
from cp_anywhere.cppipe import CppipeError

ROOT = Path(__file__).resolve().parents[5]
FIXTURES = ROOT / "fixtures" / "cppipe"
OUT = Path(__file__).with_name("cppipe_seed_oracle.json")

PAIR = (
    (FIXTURES / "secondary" / "identify_secondary_objects_propagation.cppipe")
    .read_bytes()
    .decode()
)
SHRINK = (FIXTURES / "tertiary" / "shrink.cppipe").read_bytes().decode()
NO_SHRINK = (FIXTURES / "tertiary" / "no_shrink.cppipe").read_bytes().decode()


def nth_replace(text: str, old: str, new: str, nth: int = 1) -> str:
    """Replace the ``nth`` (1-based) occurrence of ``old``."""
    start = -1
    for _ in range(nth):
        start = text.index(old, start + 1)
    return text[:start] + new + text[start + len(old) :]


def tuples(value: Any) -> Any:
    """JSON lists become the tuples Python callers pass for ranges."""
    if isinstance(value, dict):
        return {k: tuples(v) for k, v in value.items()}
    if isinstance(value, list):
        return tuple(tuples(v) for v in value)
    return value


def build_inputs() -> dict[str, str]:
    inputs: dict[str, str] = {
        "propagation": PAIR,
        "shrink": SHRINK,
        "no_shrink": NO_SHRINK,
    }
    custom = (
        PAIR.replace("Nuclei", "Seeds")
        .replace("Cells", "Regions")
        .replace("image:DNA", "image:DAPI")
        .replace("image:Stain", "image:Membrane")
    )
    inputs["custom_names"] = custom.replace(
        "Lower and upper bounds on threshold:0.0,1.0",
        "Lower and upper bounds on threshold:0.03,0.85",
        1,
    )
    text = PAIR.replace("ModuleCount:2", "ModuleCount:3")
    text = text.replace("Threshold strategy:Global", "Threshold strategy:Adaptive", 1)
    text = text.replace(
        "Thresholding method:Minimum Cross-Entropy", "Thresholding method:Otsu", 1
    )
    other = (
        "\n\nAPlugin:[module_num:3|variable_revision_number:72|enabled:True]\n"
        "    Setting with punctuation:keep:everything|here\n"
    )
    inputs["crlf_other"] = (text.rstrip("\n") + other).replace("\n", "\r\n")
    inputs["cr_only"] = PAIR.replace("\n", "\r")
    mixed = PAIR.split("\n")
    inputs["mixed_endings"] = "\n".join(
        line + ("\r" if i % 3 == 0 else "") for i, line in enumerate(mixed)
    )
    inputs["no_trailing_newline"] = PAIR.rstrip("\n")
    inputs["disabled_extra"] = (
        PAIR.replace("ModuleCount:2", "ModuleCount:3").rstrip("\n")
        + "\n\nIdentifyPrimaryObjects:"
        "[module_num:3|variable_revision_number:14|enabled:False]\n"
        "    Unrelated setting:untouched\n"
    )
    inputs["disabled_extra_enabled"] = inputs["disabled_extra"].replace(
        "enabled:False", "enabled:True"
    )
    inputs["distance_n"] = PAIR.replace("objects:Propagation", "objects:Distance - N")
    primary, secondary = PAIR.split("\nIdentifySecondaryObjects:")
    secondary = secondary.replace("objects:Propagation", "objects:Distance - N")
    secondary = secondary.replace(
        "Thresholding method:Minimum Cross-Entropy",
        "Thresholding method:Measurement",
        1,
    )
    inputs["dormant_measurement"] = primary + "\nIdentifySecondaryObjects:" + secondary
    inputs["measurement_in_propagation"] = PAIR.replace(
        "Thresholding method:Minimum Cross-Entropy",
        "Thresholding method:Measurement",
        3,
    )
    adaptive = nth_replace(
        PAIR, "Threshold strategy:Global", "Threshold strategy:Adaptive", 1
    )
    inputs["adaptive_sauvola"] = nth_replace(
        adaptive,
        "Thresholding method:Minimum Cross-Entropy",
        "Thresholding method:Sauvola",
        2,
    )
    manual = nth_replace(
        PAIR,
        "Thresholding method:Minimum Cross-Entropy",
        "Thresholding method:Manual",
        1,
    )
    inputs["manual"] = nth_replace(
        manual, "Manual threshold:0.0", "Manual threshold:0.35", 1
    )
    inputs["otsu_three"] = nth_replace(
        nth_replace(
            PAIR,
            "Thresholding method:Minimum Cross-Entropy",
            "Thresholding method:Otsu",
            1,
        ),
        "Two classes",
        "Three classes",
        1,
    )
    erase = PAIR.replace(
        "Handling of objects if excessive number of objects identified:Continue",
        "Handling of objects if excessive number of objects identified:Erase",
    )
    erase = erase.replace(
        "Automatically calculate size of smoothing filter for declumping?:Yes",
        "Automatically calculate size of smoothing filter for declumping?:No",
    )
    inputs["erase_manual_smoothing"] = erase
    spaced = PAIR.replace("correction factor:1.0", "correction factor: 1.0 ", 1)
    spaced = spaced.replace(
        "Size of adaptive window:50", "Size of adaptive window:5_0", 1
    )
    spaced = spaced.replace(
        "Threshold smoothing scale:1.3488", "Threshold smoothing scale:1_0.50", 1
    )
    inputs["odd_numbers"] = spaced
    inputs["robust_background"] = nth_replace(
        PAIR,
        "Thresholding method:Minimum Cross-Entropy",
        "Thresholding method:Robust Background",
        1,
    )
    return inputs


def build_more_inputs(inputs: dict[str, str]) -> None:
    head, tail = PAIR.split("\nIdentifySecondaryObjects:", 1)
    lines = tail.split("\n")
    discard_edge = next(i for i, l in enumerate(lines) if "touching the border" in l)
    discard_primary = next(i for i, l in enumerate(lines) if "associated primary" in l)
    both = list(lines)
    both[discard_edge] = both[discard_edge].rsplit(":", 1)[0] + ":Yes"
    both[discard_primary] = both[discard_primary].rsplit(":", 1)[0] + ":Yes"
    inputs["discard_both"] = head + "\nIdentifySecondaryObjects:" + "\n".join(both)
    primary_only = list(lines)
    primary_only[discard_primary] = (
        primary_only[discard_primary].rsplit(":", 1)[0] + ":Yes"
    )
    inputs["discard_primary_only"] = (
        head + "\nIdentifySecondaryObjects:" + "\n".join(primary_only)
    )

    inputs["two_primary"] = PAIR.replace("ModuleCount:2", "ModuleCount:3").rstrip(
        "\n"
    ) + (
        "\n\n" + PAIR.split("\n\n", 2)[1].replace("module_num:1", "module_num:3") + "\n"
    )
    inputs["no_secondary"] = head.rstrip("\n") + "\n"
    inputs["secondary_first"] = (
        "\n\n".join(
            [
                PAIR.split("\n\n")[0],
                "IdentifySecondaryObjects:" + tail.rstrip("\n"),
                PAIR.split("\n\n")[1],
            ]
        )
        + "\n"
    )
    inputs["empty"] = ""
    inputs["no_header"] = PAIR.split("\n", 1)[1]
    inputs["malformed_line"] = PAIR.replace(
        "    Size of adaptive window:50", "Size of adaptive window:50", 1
    )
    inputs["no_colon_line"] = PAIR.replace(
        "    Size of adaptive window:50", "    Size of adaptive window", 1
    )
    inputs["short_module"] = PAIR.replace("    Size of adaptive window:50\n", "", 1)
    inputs["trailing_ws_header"] = PAIR.replace(
        "enabled:True|wants_pause:False]\n", "enabled:True|wants_pause:False]  \t\n", 1
    )
    inputs["weird_labels"] = PAIR.replace(
        "    Size of adaptive window:50", "\tSize of adaptive window:50", 1
    )
    inputs["bad_float"] = PAIR.replace(
        "Threshold correction factor:1.0", "Threshold correction factor:abc", 1
    )
    inputs["bad_int"] = PAIR.replace(
        "Size of adaptive window:50", "Size of adaptive window:5.5", 1
    )
    inputs["bad_range_count"] = PAIR.replace(
        "bounds on threshold:0.0,1.0", "bounds on threshold:0.0", 1
    )
    inputs["bad_range_order"] = PAIR.replace(
        "bounds on threshold:0.0,1.0", "bounds on threshold:0.9,0.1", 1
    )
    inputs["nan_float"] = PAIR.replace(
        "Threshold correction factor:1.0", "Threshold correction factor:nan", 1
    )
    inputs["robust_sum"] = nth_replace(
        nth_replace(
            PAIR,
            "Thresholding method:Minimum Cross-Entropy",
            "Thresholding method:Robust Background",
            1,
        ),
        "Lower outlier fraction:0.05",
        "Lower outlier fraction:0.6",
        1,
    ).replace("Upper outlier fraction:0.05", "Upper outlier fraction:0.5", 1)
    inputs["bad_yes_no"] = PAIR.replace(
        "Use advanced settings?:Yes", "Use advanced settings?:Maybe", 1
    )
    inputs["bad_limit"] = PAIR.replace(
        "excessive number of objects identified:Continue",
        "excessive number of objects identified:Halt",
        1,
    )
    inputs["count_one"] = erase_count(1)
    inputs["revision_iso"] = PAIR.replace(
        "variable_revision_number:10", "variable_revision_number:9", 1
    )
    inputs["revision_1x"] = PAIR.replace(
        "variable_revision_number:10", "variable_revision_number:100", 1
    )
    inputs["two_ito"] = (
        SHRINK.replace("ModuleCount:3", "ModuleCount:4").rstrip("\n")
        + "\n\n"
        + "\n\n".join(SHRINK.split("\n\n")[-1:]).replace("module_num:3", "module_num:4")
        + "\n"
    )
    ito_names = SHRINK.split("\n\n")[-1]
    inputs["ito_unlinked"] = SHRINK.replace(
        ito_names, ito_names.replace("Cells", "Other", 1)
    )
    inputs["ito_bad_shrink"] = SHRINK.replace(
        ito_names,
        "\n".join(
            line.rsplit(":", 1)[0] + ":Perhaps"
            if line.strip().startswith("Shrink")
            else line
            for line in ito_names.split("\n")
        ),
    )
    inputs["ito_short"] = (
        SHRINK.split("\n\n")[0]
        + "\n\n"
        + "\n\n".join(SHRINK.split("\n\n")[1:3])
        + "\n\n"
        + ito_names.split("\n")[0]
        + "\n    Select the larger identified objects:Cells\n"
    )
    inputs["ito_before_iso"] = (
        "\n\n".join(
            [
                SHRINK.split("\n\n")[0],
                SHRINK.split("\n\n")[1],
                ito_names,
                SHRINK.split("\n\n")[2],
            ]
        )
        + "\n"
    )
    inputs["ito_disabled"] = SHRINK.replace(
        ito_names, ito_names.replace("enabled:True", "enabled:False", 1)
    )
    inputs["ito_crlf"] = SHRINK.replace("\n", "\r\n")


def erase_count(count: int) -> str:
    text = PAIR.replace(
        "Handling of objects if excessive number of objects identified:Continue",
        "Handling of objects if excessive number of objects identified:Erase",
    )
    return text.replace(
        "Maximum number of objects:500", f"Maximum number of objects:{count}"
    )


def seed_dump(seed: Any) -> dict[str, Any]:
    return {
        "nuclei_image": seed.nuclei_image,
        "cells_image": seed.cells_image,
        "primary": {
            k: list(v) if isinstance(v, tuple) else v for k, v in seed.primary.items()
        },
        "secondary": {
            k: list(v) if isinstance(v, tuple) else v for k, v in seed.secondary.items()
        },
        "shrink_primary": seed.shrink_primary,
    }


def split_lines(text: str) -> list[str]:
    """Python file iteration with ``newline=""``: split after LF, CRLF or CR."""
    return list(io.StringIO(text, newline=""))


def exported(seed: Any, source: str, primary: dict, secondary: dict) -> dict[str, Any]:
    """Result as an error message, or as line edits against ``source``.

    The exporter only rewrites whole lines, so ``edits`` (index, new line text,
    each with its original line ending) rebuild the exact output bytes.
    """
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "out.cppipe"
        try:
            write_cppipe(path, seed, tuples(primary), tuples(secondary))
        except CppipeError as exc:
            assert not path.exists()
            return {"error": str(exc)}
        output = path.read_bytes().decode()
    before, after = split_lines(source), split_lines(output)
    assert len(before) == len(after)
    edits = [
        [i, new]
        for i, (old, new) in enumerate(zip(before, after, strict=True))
        if old != new
    ]
    rebuilt = list(before)
    for index, line in edits:
        rebuilt[index] = line
    assert "".join(rebuilt) == output
    return {"edits": edits}


def main() -> None:
    inputs = build_inputs()
    build_more_inputs(inputs)

    loads: list[dict[str, Any]] = []
    seeds: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as directory:
        for name, text in inputs.items():
            path = Path(directory) / f"{name}.cppipe"
            path.write_bytes(text.encode())
            try:
                seed = load_seed(path)
            except CppipeError as exc:
                loads.append({"input": name, "error": str(exc)})
            else:
                seeds[name] = seed
                loads.append({"input": name, "seed": seed_dump(seed)})

    writes: list[dict[str, Any]] = []

    def add(base: str, primary: dict, secondary: dict, label: str = "") -> None:
        record = {
            "input": base,
            "label": label,
            "primary": primary,
            "secondary": secondary,
        }
        record["result"] = exported(seeds[base], inputs[base], primary, secondary)
        writes.append(record)

    for name, seed in seeds.items():
        dump = seed_dump(seed)
        add(name, dump["primary"], dump["secondary"], "seed settings are a no-op")
        add(name, {}, {}, "empty settings are a no-op")

    p = "propagation"
    for primary in (
        {"threshold": 0.4},
        {"threshold": 0.35},
        {"threshold": 1},
        {"threshold": 0},
        {"threshold": 1.5},
        {"threshold": True},
        {"threshold": None},
        {"threshold": "otsu"},
        {"threshold": "otsu_three_class"},
        {"threshold": "li"},
        {"threshold": "manual"},
        {"threshold": "measurement"},
        {"threshold": "sauvola"},
        {"threshold": "otsu_integer"},
        {"threshold": "robust_background"},
        {
            "threshold": "robust_background",
            "robust_background_lower_outlier_fraction": 0.3,
            "robust_background_upper_outlier_fraction": 0.2,
            "robust_background_averaging_method": "median",
            "robust_background_variance_method": "mad",
            "robust_background_number_of_deviations": 3,
        },
        {
            "threshold": "robust_background",
            "robust_background_lower_outlier_fraction": 0.6,
            "robust_background_upper_outlier_fraction": 0.5,
        },
        {"robust_background_lower_outlier_fraction": 1.5},
        {"robust_background_averaging_method": "mode"},
        {"robust_background_averaging_method": "average"},
        {"robust_background_variance_method": "range"},
        {"threshold_scope": "adaptive", "threshold": "sauvola"},
        {"threshold_scope": "adaptive", "threshold": "li", "adaptive_window_size": 30},
        {"threshold_scope": "adaptive", "threshold": 0.4},
        {"threshold_scope": "adaptive", "threshold": "otsu_three_class"},
        {"threshold_scope": "local"},
        {"adaptive_window_size": 0},
        {"adaptive_window_size": 31.0},
        {"adaptive_window_size": 31.5},
        {"adaptive_window_size": 4e18},
        {"adaptive_window_size": 9007199254740993},
        {"min_diameter": 8, "max_diameter": 60.0},
        {"min_diameter": 50, "max_diameter": 40},
        {"max_diameter": 40.5},
        {"min_diameter": 10.4},
        {"min_diameter": 0},
        {"min_diameter": True},
        {"min_diameter": None},
        {"min_diameter": "10"},
        {"smoothing_filter_size": 12},
        {"smoothing_filter_size": 12.0},
        {"smoothing_filter_size": 12.5},
        {"smoothing_filter_size": -3},
        {"smoothing_filter_size": None},
        {"maxima_suppression_size": 5.5},
        {"maxima_suppression_size": 3},
        {"maxima_suppression_size": -1},
        {"maximum_object_count": 800},
        {"maximum_object_count": 1},
        {"maximum_object_count": 2},
        {"maximum_object_count": None},
        {"maximum_object_count": 800.5},
        {
            "unclump_method": "shape",
            "watershed_method": "propagate",
            "fill_holes": "never",
        },
        {"fill_holes": "after_declump_only", "low_resolution_maxima": False},
        {"exclude_size": True, "exclude_border_objects": False},
        {"unclump_method": "bogus"},
        {"exclude_size": 1},
        {"exclude_size": "Yes"},
        {"log_transform": None},
        {"log_transform": True, "assign_middle_to_foreground": False},
        {"threshold_range": [0.1, 0.9]},
        {"threshold_range": [0.9, 0.1]},
        {"threshold_range": [0, 1]},
        {"threshold_range": [0.0, 1.5]},
        {"threshold_range": [0.1]},
        {"threshold_range": 5},
        {"threshold_range": "wide"},
        {"threshold_correction_factor": 1.28},
        {"threshold_correction_factor": 1},
        {"threshold_correction_factor": -2},
        {"threshold_correction_factor": 1e-05},
        {"threshold_correction_factor": 1e16},
        {"threshold_correction_factor": 1.2345e-07},
        {"threshold_correction_factor": 123456.789},
        {"threshold_correction_factor": 0.0001},
        {"threshold_correction_factor": 1.0000000000000002},
        {"threshold_correction_factor": 5e-324},
        {"threshold_correction_factor": 1.7976931348623157e308},
        {"threshold_correction_factor": 123456789012345678.0},
        {"threshold_correction_factor": 0.1},
        {"threshold_smoothing_scale": 0},
        {"threshold_smoothing_scale": -1},
        {"bogus": 1},
        {"intensity_scale": "percentile"},
        {"nuclei_threshold": "otsu"},
    ):
        add(p, primary, {})

    for secondary in (
        {"method": "watershed_gradient", "fill_holes": False, "discard_edge": True},
        {"method": "watershed_image"},
        {"method": "distance_n"},
        {"method": "bogus"},
        {"method": True},
        {"discard_edge": True},
        {"discard_edge": None},
        {"regularization_factor": 0.2},
        {"regularization_factor": 0},
        {"regularization_factor": -0.2},
        {"distance_to_dilate": 12},
        {"distance_to_dilate": 12.0},
        {"distance_to_dilate": 5.4},
        {"distance_to_dilate": 0},
        {"distance_to_dilate": 100000},
        {"threshold": "otsu_three_class", "assign_middle_to_foreground": False},
        {"threshold": "manual"},
        {"threshold": 0.25},
        {
            "threshold_scope": "adaptive",
            "threshold": "sauvola",
            "adaptive_window_size": 25,
        },
        {"threshold_correction_factor": 1.28},
        {"cells_method": "x"},
    ):
        add(p, {}, secondary)

    add(
        p,
        {"threshold": "otsu", "min_diameter": 12},
        {"threshold": "li", "distance_to_dilate": 3},
    )
    add(p, {"threshold": "bogus"}, {"method": "bogus"}, "primary error comes first")
    add(
        p,
        {},
        {"method": "bogus", "threshold": "otsu_integer"},
        "secondary method error first",
    )

    add("distance_n", {}, {"method": "propagation"})
    add("distance_n", {}, {"threshold": "otsu"})
    add("distance_n", {}, {"distance_to_dilate": 4, "threshold_scope": "adaptive"})
    add("dormant_measurement", {}, {"method": "propagation"})
    add("dormant_measurement", {}, {"method": "distance_n"})
    add("dormant_measurement", {}, {"threshold": "li"})
    add("dormant_measurement", {}, {"distance_to_dilate": 12})
    add("dormant_measurement", {"threshold": 0.5}, {})
    add(
        "custom_names",
        {
            "threshold": "robust_background",
            "log_transform": True,
            "threshold_correction_factor": 1.28,
        },
        {"method": "watershed_gradient"},
    )
    add(
        "crlf_other",
        {
            "threshold": "robust_background",
            "log_transform": True,
            "threshold_correction_factor": 1.28,
        },
        {
            "method": "watershed_gradient",
            "threshold": "otsu_three_class",
            "assign_middle_to_foreground": False,
        },
    )
    add("cr_only", {"threshold": 0.4, "min_diameter": 12}, {"distance_to_dilate": 7})
    add(
        "mixed_endings",
        {"threshold": 0.4, "min_diameter": 12},
        {"distance_to_dilate": 7, "regularization_factor": 0.5},
    )
    add(
        "no_trailing_newline",
        {"threshold": 0.4},
        {
            "method": "watershed_image",
            "regularization_factor": 0.3,
            "distance_to_dilate": 3,
        },
    )
    add("disabled_extra", {"threshold": 0.4}, {})
    add("shrink", {"threshold": "otsu"}, {"method": "watershed_image"})
    add("ito_crlf", {"threshold": "otsu"}, {"method": "watershed_image"})
    add("manual", {"threshold": 0.5}, {})
    add("manual", {"threshold": 0.35}, {})
    add("manual", {"threshold": "li"}, {})
    add("manual", {"threshold": "otsu"}, {})
    add("manual", {"threshold": "sauvola"}, {})
    add("manual", {"threshold_scope": "adaptive", "threshold": "sauvola"}, {})
    add("otsu_three", {"threshold": "otsu"}, {})
    add("otsu_three", {"threshold": "otsu_three_class"}, {})
    add("otsu_three", {"threshold": "li"}, {})
    add("otsu_three", {"threshold": 0.2}, {})
    add("adaptive_sauvola", {"threshold": "li"}, {})
    add("adaptive_sauvola", {"threshold_scope": "global", "threshold": "li"}, {})
    add("adaptive_sauvola", {"threshold_scope": "global", "threshold": "sauvola"}, {})
    add("adaptive_sauvola", {"threshold_scope": "global", "threshold": 0.6}, {})
    add("erase_manual_smoothing", {"maximum_object_count": 600}, {})
    add("erase_manual_smoothing", {"maximum_object_count": None}, {})
    add("erase_manual_smoothing", {"smoothing_filter_size": None}, {})
    add("erase_manual_smoothing", {"smoothing_filter_size": 7}, {})
    add("odd_numbers", {"threshold_correction_factor": 1.0}, {})
    add(
        "odd_numbers",
        {"threshold_correction_factor": 1.5, "adaptive_window_size": 50},
        {},
    )
    add(
        "odd_numbers",
        {"adaptive_window_size": 51, "threshold_smoothing_scale": 10.5},
        {},
    )
    add("robust_background", {"threshold": "robust_background"}, {})
    add("robust_background", {"robust_background_upper_outlier_fraction": 0.96}, {})
    add("robust_background", {"robust_background_upper_outlier_fraction": 0.94}, {})
    add(
        "robust_background",
        {"threshold": "li", "robust_background_upper_outlier_fraction": 0.99},
        {},
    )
    add("discard_primary_only", {}, {"discard_edge": True})
    add("discard_primary_only", {}, {"discard_edge": False})

    # Policy-level path: ClassicalPipeline.seeded_settings -> write_cppipe.
    pipelines: list[dict[str, Any]] = []

    def add_parameters(base: str, parameters: dict[str, Any]) -> None:
        seed = seeds[base]
        record: dict[str, Any] = {"input": base, "parameters": parameters}
        try:
            primary, secondary = ClassicalPipeline(
                overrides=parameters, cppipe=seed
            ).seeded_settings()
        except Exception as exc:
            record["result"] = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            record["primary"] = {
                k: list(v) if isinstance(v, tuple) else v for k, v in primary.items()
            }
            record["secondary"] = {
                k: list(v) if isinstance(v, tuple) else v for k, v in secondary.items()
            }
            record["result"] = exported(
                seed, inputs[base], record["primary"], record["secondary"]
            )
        pipelines.append(record)

    selected = {
        "nuclei_threshold": "otsu",
        "nuclei_unclump_method": "shape",
        "nuclei_watershed_method": "shape",
        "cells_method": "watershed_gradient",
        "cells_log_transform": True,
        "nuclei_threshold_correction_factor": 1.28,
        "nuclei_threshold_range_min": 0.05,
        "cells_threshold_correction_factor": 1.1,
        "cells_regularization_factor": 0.2,
        "cells_distance_to_dilate": 7.4,
    }
    add_parameters("propagation", selected)
    add_parameters("crlf_other", selected)
    add_parameters("distance_n", selected)
    add_parameters("shrink", selected)
    add_parameters("propagation", {})
    add_parameters("propagation", {"cells_distance_to_dilate": 7.5})
    add_parameters("propagation", {"cells_distance_to_dilate": 6.5})
    add_parameters("propagation", {"cells_distance_to_dilate": 0.4})
    add_parameters("propagation", {"cells_distance_to_dilate": -2.0})
    add_parameters("propagation", {"cells_distance_to_dilate": 12})
    add_parameters("propagation", {"nuclei_diameter_scale": 1.0})
    add_parameters("propagation", {"nuclei_min_diameter": 10.5})
    add_parameters("propagation", {"nuclei_min_diameter": 12.0})
    add_parameters(
        "propagation", {"nuclei_threshold": 0.4, "nuclei_threshold_range_min": 0.0}
    )
    add_parameters("propagation", {"nuclei_threshold_range_min": 1.5})
    add_parameters("propagation", {"nuclei_threshold_range_min": 0.0})
    add_parameters("dormant_measurement", {"cells_method": "propagation"})
    add_parameters("dormant_measurement", {"cells_regularization_factor": 0.3})

    OUT.write_text(
        json.dumps(
            {
                "inputs": inputs,
                "loads": loads,
                "writes": writes,
                "pipelines": pipelines,
            },
            indent=None,
            ensure_ascii=True,
        )
        + "\n"
    )
    print(
        f"{len(inputs)} inputs, {len(loads)} loads, {len(writes)} writes, {len(pipelines)} pipelines"
    )


if __name__ == "__main__":
    main()
