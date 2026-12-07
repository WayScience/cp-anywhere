# ty: ignore[import-not-found]
"""Capture FlagImage object, rules, and last-cycle behavior from CellProfiler 4.2.8.

Run with the pinned reference interpreter, not the repo environment:

    PYTHONPATH=~/.cache/cp-anywhere/reference/cellprofiler \
        ~/.cache/cp-anywhere/reference/venv/bin/python \
        scripts/cppipe/generate_flag_image_sources.py

It drives the REAL ``FlagImage`` module, the real ``Rules`` class, and the
real ``MeasureObjectSizeShape``/``MeasureImageIntensity`` modules on seeded
inputs, and writes ``fixtures/cppipe/flag_image``.
"""

# ruff: noqa: E402
from __future__ import annotations

import io
import json
import math
import random
import warnings
from collections.abc import Mapping
from pathlib import Path

import cellprofiler_core.preferences
import numpy as np

cellprofiler_core.preferences.set_headless()

from cellprofiler.modules.flagimage import S_ALL_OBJECTS as S_ALL_OBJ
from cellprofiler.modules.flagimage import (
    S_AVERAGE_OBJECT,
    S_IMAGE,
    S_RULES,
    FlagImage,
)
from cellprofiler.modules.measureimageintensity import MeasureImageIntensity
from cellprofiler.modules.measureobjectsizeshape import MeasureObjectSizeShape
from cellprofiler.utilities.rules import Rules
from cellprofiler_core.image import Image, ImageSetList
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.object import Objects, ObjectSet
from cellprofiler_core.pipeline import Pipeline
from cellprofiler_core.workspace import Workspace

OUT = Path(__file__).resolve().parents[2] / "fixtures/cppipe/flag_image"
ORACLE = "CellProfiler 4.2.8: FlagImage.run, Rules.parse/score, return_fuzzy_measurement_name"
SEED = 20261207
SOURCES = {
    "image": S_IMAGE,
    "average_objects": S_AVERAGE_OBJECT,
    "all_objects": S_ALL_OBJ,
    "rules": S_RULES,
}

# Rule files (plain text, as written by CellProfiler Analyst).
RULE_FILES = {
    "slope.txt": (
        "IF (Image_ImageQuality_PowerLogLogSlope_DNA < -2.5, "
        "[0.79, -0.79], [-0.94, 0.94])\n"
    ),
    "multi.txt": (
        "# comment lines and blank lines are ignored\n\n"
        "IF (Image_ImageQuality_PowerLogLogSlope_DNA < -2.5, "
        "[0.79, -0.79], [-0.94, 0.94])\n"
        "IF (Image_ImageQuality_PercentMaximal_DNA >= 5, "
        "[0.5, -0.5], [-0.25, 0.25])\n"
        "IF (Image_ImageQuality_Correlation_DNA_20 > 0.4, "
        "[-0.1, 0.1], [0.3, -0.3])\n"
    ),
    "three_class.txt": (
        "IF (Image_Intensity_MeanIntensity_DNA <= 0.2, "
        "[1.0, 0.0, -1.0], [-1.0, 0.5, 0.5])\n"
        "IF (Image_Intensity_MaxIntensity_DNA > 0.9, "
        "[0.0, 2.0, 0.0], [0.5, -0.5, 0.0])\n"
    ),
    "ties.txt": (
        "IF (Image_Intensity_MeanIntensity_DNA < 0.5, [1, -1], [-1, 1])\n"
        "IF (Image_Intensity_MaxIntensity_DNA < 0.5, [-1, 1], [1, -1])\n"
    ),
    "fuzzy.txt": (
        "IF (Image_ImageQuality_PowerLogLogSlope_DN < -2.5, "
        "[0.79, -0.79], [-0.94, 0.94])\n"
        "IF (Image_ImageQuality_PercentMaximal_DNAA >= 5, "
        "[0.5, -0.5], [-0.25, 0.25])\n"
    ),
    "objects.txt": ("IF (Nuclei_AreaShape_Area > 50, [1, -1], [-1, 1])\n"),
}


def finite(value: float | int | None) -> float | int | str | None:
    """Encode non-finite floats the way the Rust and Python tests decode them."""
    if value is None or isinstance(value, (int, bool)):
        return value
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def encode(value: object) -> object:
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    if isinstance(value, np.ndarray):
        return [encode(item) for item in value.tolist()]
    if isinstance(value, (float, np.floating)):
        return finite(float(value))
    if isinstance(value, np.integer):
        return int(value)
    return value


def build_flag(spec: dict) -> FlagImage:
    """Construct a real FlagImage module from a plain description."""
    module = FlagImage()
    for index, flag_spec in enumerate(spec["flags"]):
        if index:
            module.add_flag()
        flag = module.flags[index]
        flag.category.value = flag_spec.get("category", "QC")
        flag.feature_name.value = flag_spec["name"]
        flag.combination_choice.value = (
            "Flag if all fail" if flag_spec.get("all") else "Flag if any fail"
        )
        flag.wants_skip.value = flag_spec.get("skip", True)
        for c_index, crit in enumerate(flag_spec["criteria"]):
            if c_index:
                module.add_measurement(flag)
            group = flag.measurement_settings[c_index]
            group.source_choice.value = SOURCES[crit["source"]]
            if crit["source"] == "rules":
                group.rules_directory.value = "Default Input Folder|"
                group.rules_file_name.value = crit["rules_file"]
                group.rules_class.value = ",".join(crit["classes"])
                group.allow_fuzzy.value = crit.get("fuzzy", False)
                continue
            group.object_name.value = crit.get("object", "None")
            group.measurement.value = crit["measurement"]
            group.wants_minimum.value = crit.get("minimum") is not None
            group.minimum_value.value = crit.get("minimum") or 0.0
            group.wants_maximum.value = crit.get("maximum") is not None
            group.maximum_value.value = crit.get("maximum") or 0.0
    module.ignore_flag_on_last.value = spec.get("ignore_last", False)
    return module


def dump(modules: list) -> str:
    pipeline = Pipeline()
    for number, module in enumerate(modules, 1):
        module.set_module_num(number)
        pipeline.add_module(module)
    buffer = io.StringIO()
    pipeline.dump(buffer)
    return buffer.getvalue()


def module_body(text: str, name: str) -> str:
    """The setting lines of one module, for compact per-case storage."""
    blocks = text.split("\n\n")
    (block,) = [b for b in blocks if b.startswith(name + ":[")]
    return block


def run_flag(
    module: FlagImage,
    table: Mapping[str, Mapping[str, object]] | None = None,
    group: tuple[int, int] | None = None,
    measurements: Measurements | None = None,
    objects: ObjectSet | None = None,
    image_set: object | None = None,
) -> tuple[dict[str, int], bool, Measurements]:
    """Run the real module; return its flag columns and whether it skipped."""
    pipeline = Pipeline()
    module.set_module_num(1)
    pipeline.add_module(module)
    meas = measurements if measurements is not None else Measurements()
    for scope, columns in (table or {}).items():
        for feature, value in columns.items():
            meas.add_measurement(scope, feature, value)
    if group is not None:
        meas.group_index, meas.group_length = group
    image_sets = ImageSetList()
    workspace = Workspace(
        pipeline,
        module,
        image_set or image_sets.get_image_set(0),
        objects or ObjectSet(),
        meas,
        image_sets,
    )
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module.run(workspace)
    flags = {
        f"{flag.category.value}_{flag.feature_name.value}": int(
            meas.get_current_image_measurement(
                f"{flag.category.value}_{flag.feature_name.value}"
            )
        )
        for flag in module.flags
    }
    return flags, workspace.disposition == "Skip", meas


def data_bounds(rng: random.Random, values: np.ndarray, statistic: float) -> list:
    """Bounds on, and one ulp either side of, the exact value that is tested."""
    options = [
        statistic,
        float(np.nextafter(statistic, np.inf)),
        float(np.nextafter(statistic, -np.inf)),
    ]
    options.append(statistic + rng.uniform(-3, 3))
    return options


def random_values(rng: random.Random, count: int, kind: str) -> np.ndarray:
    gen = np.random.default_rng(rng.randrange(2**32))
    if kind == "int":
        values = gen.integers(1, 400, count).astype(float)
    elif kind == "wide":
        values = gen.normal(0.3, 40.0, count) * (10.0 ** gen.integers(-4, 4, count))
    else:
        values = gen.normal(0.0, 1.0, count)
    if kind == "wide" and count > 3 and rng.random() < 0.25:
        values[rng.randrange(count)] = np.nan
    return values


def object_table_cases(rng: random.Random) -> list[dict]:
    cases = []
    counts = [0, 1, 2, 3, 7, 8, 9, 127, 128, 129, 255, 300]
    for index in range(180):
        count = 1000 if index % 60 == 0 else rng.choice(counts)
        kind = rng.choice(["int", "wide", "unit"])
        values = random_values(rng, count, kind)
        source = rng.choice(["average_objects", "all_objects"])
        finite_values = values[~np.isnan(values)] if count else values
        stats = {
            "mean": float(np.mean(values)) if count else 0.0,
            "min": float(np.min(values)) if count else 0.0,
            "max": float(np.max(values)) if count else 0.0,
        }
        lows = data_bounds(rng, values, stats[rng.choice(["mean", "min"])])
        highs = data_bounds(rng, values, stats[rng.choice(["mean", "max"])])
        if math.isnan(lows[0]):
            lows = highs = [0.0, 1.0, -1.0, 0.5]
        minimum = rng.choice([None, *lows])
        maximum = rng.choice([None, *highs])
        crit = {
            "source": source,
            "object": "Nuclei",
            "measurement": "AreaShape_Area",
            "minimum": minimum,
            "maximum": maximum,
        }
        spec = {
            "flags": [{"name": "Case", "criteria": [crit], "skip": rng.random() < 0.7}]
        }
        if index % 5 == 0:
            # Two criteria on two different columns, both combination modes.
            other = random_values(rng, count, "unit")
            crit2 = {
                "source": rng.choice(["average_objects", "all_objects", "image"]),
                "object": "Nuclei",
                "measurement": "Other",
                "minimum": rng.choice([None, 0.0, -0.5]),
                "maximum": rng.choice([None, 0.5, 1.5]),
            }
            if crit2["source"] == "image":
                crit2["object"] = "None"
                crit2["measurement"] = "Wholeimage"
            spec["flags"][0]["criteria"].append(crit2)
            spec["flags"][0]["all"] = rng.random() < 0.5
        else:
            other = None
        module = build_flag(spec)
        table = {"Nuclei": {"AreaShape_Area": values}}
        if other is not None:
            table["Nuclei"]["Other"] = other
            table["Image"] = {"Wholeimage": rng.choice([0.25, 1.0, 2.0])}
        flags, skip, _ = run_flag(module, table)
        cases.append(
            {
                "body": module_body(dump([module]), "FlagImage"),
                "table": encode(table),
                "stats": encode(stats),
                "expected": {"flags": flags, "skip": skip},
            }
        )
        del finite_values
    return cases


def last_cycle_cases(rng: random.Random) -> list[dict]:
    cases = []
    for ignore in (False, True):
        for skip_flag in (False, True):
            for length in (1, 2, 5):
                for position in range(1, length + 1):
                    spec = {
                        "ignore_last": ignore,
                        "flags": [
                            {
                                "name": "Bad",
                                "skip": skip_flag,
                                "criteria": [
                                    {
                                        "source": "image",
                                        "measurement": "Slope",
                                        "minimum": -3.0,
                                        "maximum": None,
                                    }
                                ],
                            },
                            {
                                "name": "Worse",
                                "skip": skip_flag,
                                "all": True,
                                "criteria": [
                                    {
                                        "source": "image",
                                        "measurement": "Slope",
                                        "minimum": None,
                                        "maximum": -100.0,
                                    }
                                ],
                            },
                        ],
                    }
                    for slope in (-5.0, 0.0):
                        module = build_flag(spec)
                        table = {"Image": {"Slope": slope}}
                        flags, skip, _ = run_flag(module, table, (position, length))
                        cases.append(
                            {
                                "body": module_body(dump([module]), "FlagImage"),
                                "table": table,
                                "group": [position, length],
                                "expected": {"flags": flags, "skip": skip},
                            }
                        )
    return cases


NAMES = [
    "ImageQuality_PowerLogLogSlope_DNA",
    "ImageQuality_PercentMaximal_DNA",
    "ImageQuality_Correlation_DNA_20",
    "ImageQuality_FocusScore_DNA",
    "Intensity_MeanIntensity_DNA",
    "Intensity_MaxIntensity_DNA",
    "Count_Nuclei",
    "Metadata_Well",
    "AreaShape_Area",
    "AreaShape_Perimeter",
    "Texture_Contrast_DNA_3_00_256",
    "Texture_Contrast_DNA_3_01_256",
    "Texture_Contrast_DNA_3_02_256",
]
OBJECTS = ["Image", "Nuclei", "Cells", "Cytoplasm"]


def mutate(rng: random.Random, name: str) -> str:
    chars = list(name)
    for _ in range(rng.randint(0, 4)):
        move = rng.choice(["drop", "swap", "replace", "case", "trunc", "insert"])
        if not chars:
            break
        at = rng.randrange(len(chars))
        if move == "drop":
            del chars[at]
        elif move == "swap" and at + 1 < len(chars):
            chars[at], chars[at + 1] = chars[at + 1], chars[at]
        elif move == "replace":
            chars[at] = rng.choice("abcXYZ_0123")
        elif move == "case":
            chars[at] = chars[at].swapcase()
        elif move == "trunc":
            chars = chars[: max(1, at)]
        else:
            chars.insert(at, rng.choice("abcXYZ_0123"))
    return "".join(chars)


def fuzzy_cases(rng: random.Random) -> list[dict]:
    cases = []
    for index in range(500):
        columns = {
            (rng.choice(OBJECTS), rng.choice(NAMES)) for _ in range(rng.randint(1, 12))
        }
        columns |= {
            (rng.choice(OBJECTS), mutate(rng, rng.choice(NAMES)))
            for _ in range(rng.randint(0, 4))
        }
        columns = sorted(columns)
        object_name = rng.choice(["Image", "Image", "Nuclei"])
        feature = mutate(rng, rng.choice(NAMES))
        if index % 17 == 0:
            # Equally good candidates exercise difflib's tie-break order.
            feature = "Intensity_MeanIntensity_DN"
            columns = sorted(
                {
                    ("Image", "Intensity_MeanIntensity_DNA"),
                    ("Image", "Intensity_MeanIntensity_DNB"),
                    ("Image", "Intensity_MeanIntensity_DNC"),
                }
            )
        if index % 41 == 0:
            # Long repetitive names reach difflib's autojunk heuristic (>= 200).
            feature = "A" * rng.randint(150, 260) + rng.choice(["B", "AB", "BA"])
            columns = sorted(
                {
                    ("Image", feature[: rng.randint(100, len(feature))] + "C"),
                    ("Image", "A" * rng.randint(100, 260)),
                    ("Image", "B" * 120 + "A" * 120),
                }
            )
        allow = rng.random() < 0.8
        full = rng.random() < 0.5
        expected = Rules.Rule.return_fuzzy_measurement_name(
            [(obj, feat, "float") for obj, feat in columns],
            object_name,
            feature,
            full,
            allow,
        )
        cases.append(
            {
                "columns": [list(c) for c in columns],
                "object": object_name,
                "feature": feature,
                "full": full,
                "fuzzy": allow,
                "expected": expected,
            }
        )
    return cases


def rule_line(rng: random.Random) -> str:
    feat = rng.choice(NAMES)
    object_name = rng.choice(["Image", "Nuclei", "Image"])
    cmp = rng.choice(["<", ">", "<=", ">=", "<", ">"])
    threshold = rng.choice(
        [
            "0.5",
            "-2.5",
            "1e3",
            " 7 ",
            "1_0",
            "nan",
            "inf",
            "-inf",
            ".5",
            "5.",
            "+3",
            "abc",
            "1,5",
        ]
    )
    n = rng.choice([1, 2, 3])
    true = ", ".join(str(round(rng.uniform(-2, 2), 2)) for _ in range(n))
    false = ", ".join(
        str(round(rng.uniform(-2, 2), 2)) for _ in range(rng.choice([n, n, n, 1, 2]))
    )
    gap = rng.choice(["", " ", "  "])
    return rng.choice(
        [
            f"IF ({object_name}_{feat} {cmp} {threshold}, [{true}], [{false}])",
            f"IF ({object_name}_{feat}{gap}{cmp}{gap}{threshold}, [ {true} ], [ {false} ])",
            f"  IF  ({object_name}_{feat} {cmp} {threshold} , [{true}],[{false}] )  ",
            f"IF ({object_name}_{feat} {cmp}, [{true}], [{false}])",
            f"IF ({object_name}_{feat} {cmp}= {threshold}, [{true}], [{false}])",
            f"if ({object_name}_{feat} {cmp} {threshold}, [{true}], [{false}])",
            f"IF ({object_name}{feat} {cmp} {threshold}, [{true}], [{false}])",
            f"IF ({object_name}_{feat} {cmp} {threshold}, [{true}], [{false}]) extra",
            f"IF ({object_name}_{feat} {cmp} {threshold}, [], [{false}])",
            "random noise",
            "",
        ]
    )


def parse_cases(rng: random.Random) -> list[dict]:
    cases = []
    texts = list(RULE_FILES.values())
    texts += [
        "\n".join(rule_line(rng) for _ in range(rng.randint(0, 4))) + "\n"
        for _ in range(500)
    ]
    for text in texts:
        rules = Rules()
        try:
            rules.parse(io.StringIO(text))
            expected = {
                "rules": [
                    {
                        "object": r.object_name,
                        "feature": r.feature,
                        "comparitor": r.comparitor,
                        "threshold": finite(r.threshold),
                        "weights": encode(r.weights),
                    }
                    for r in rules.rules
                ]
            }
        except Exception as error:
            expected = {"error": type(error).__name__}
        cases.append({"text": text, "expected": expected})
    return cases


def score_cases(rng: random.Random) -> list[dict]:
    cases = []
    specials = [None, float("nan"), float("inf"), float("-inf")]
    for text_id, text in RULE_FILES.items():
        if text_id == "objects.txt":
            continue
        for _ in range(60):
            image = {}
            for name in NAMES:
                value = rng.choice(
                    [
                        rng.uniform(-6, 6),
                        rng.uniform(0, 1),
                        0.5,
                        -2.5,
                        5.0,
                        0.4,
                        0.2,
                        0.9,
                    ]
                )
                image[name] = rng.choice([value] * 9 + [float("nan"), float("inf")])
            if rng.random() < 0.15:
                # Drop a column the rules need, or only a near-miss name.
                del image[rng.choice(NAMES)]
            if rng.random() < 0.15:
                renamed = rng.choice(list(image))
                image[renamed[:-1]] = image.pop(renamed)
            fuzzy = rng.random() < 0.5
            measurements = Measurements()
            for name, value in image.items():
                measurements.add_measurement("Image", name, value)
            rules = Rules(allow_fuzzy=fuzzy)
            rules.parse(io.StringIO(text))
            try:
                with np.errstate(invalid="ignore"):
                    scores = rules.score(measurements)
                expected = {"scores": encode(scores)}
            except Exception as error:
                expected = {"error": type(error).__name__}
            cases.append(
                {
                    "rules": text_id,
                    "fuzzy": fuzzy,
                    "table": encode({"Image": image}),
                    "expected": expected,
                }
            )
        del specials
        specials = []
    return cases


def rules_pipelines() -> dict[str, dict]:
    pipelines = {}
    for rules_file in (
        "slope.txt",
        "multi.txt",
        "three_class.txt",
        "ties.txt",
        "fuzzy.txt",
        "objects.txt",
    ):
        classes_options = [["1"], ["2"], ["1", "2"]]
        if rules_file == "three_class.txt":
            classes_options += [["3"], ["2", "3"], ["1", "1"]]
        for classes in classes_options:
            for fuzzy in (False, True):
                spec = {
                    "flags": [
                        {
                            "name": "Rule",
                            "criteria": [
                                {
                                    "source": "rules",
                                    "rules_file": rules_file,
                                    "classes": classes,
                                    "fuzzy": fuzzy,
                                }
                            ],
                        }
                    ]
                }
                key = f"{rules_file[:-4]}_c{''.join(classes)}_{'fuzzy' if fuzzy else 'exact'}"
                pipelines[key] = {
                    "spec": spec,
                    "classes": classes,
                    "fuzzy": fuzzy,
                    "file": rules_file,
                }
    return pipelines


def rules_flag_cases(rng: random.Random) -> tuple[dict, list]:
    pipelines = {}
    cases = []
    for key, entry in rules_pipelines().items():
        module = build_flag(entry["spec"])
        pipelines[key] = {
            "body": module_body(dump([module]), "FlagImage"),
            "rules_file": entry["file"],
        }
        for _ in range(12):
            image = {}
            for name in NAMES:
                value = rng.choice(
                    [
                        rng.uniform(-6, 6),
                        rng.uniform(0, 1),
                        0.5,
                        -2.5,
                        5.0,
                        0.4,
                        0.2,
                        0.9,
                        0.5,
                    ]
                )
                image[name] = value
            if rng.random() < 0.1:
                image[rng.choice(NAMES)] = rng.choice([float("nan"), float("inf")])
            if rng.random() < 0.2:
                renamed = rng.choice(list(image))
                image[renamed + "x"] = image.pop(renamed)
            module = build_flag(entry["spec"])
            try:
                flags, skip, _ = run_flag(module, {"Image": image})
                expected = {"flags": flags, "skip": skip}
            except Exception as error:
                expected = {"error": type(error).__name__}
            cases.append(
                {
                    "pipeline": key,
                    "table": encode({"Image": image}),
                    "expected": expected,
                }
            )
    return pipelines, cases


def labels_for(rng: random.Random, kind: str) -> np.ndarray:
    labels = np.zeros((24, 30), dtype=np.int32)
    if kind == "empty":
        return labels
    count = {"one": 1, "few": rng.randint(2, 5), "many": rng.randint(8, 16)}[kind]
    for label in range(1, count + 1):
        top, left = rng.randrange(0, 18), rng.randrange(0, 24)
        height, width = rng.randint(1, 7), rng.randint(1, 7)
        patch = labels[top : top + height, left : left + width]
        patch[patch == 0] = label
    # Renumber so every label is present, as an identification module would.
    present = [v for v in np.unique(labels) if v]
    out = np.zeros_like(labels)
    for new, old in enumerate(present, 1):
        out[labels == old] = new
    return out


def end_to_end_cases(rng: random.Random) -> tuple[dict, list]:
    pipelines: dict[str, str] = {}
    cases = []
    size_shape = MeasureObjectSizeShape()
    size_shape.objects_list.value = "Nuclei"
    size_shape.calculate_zernikes.value = False
    for index in range(60):
        kind = rng.choice(["empty", "one", "few", "few", "many", "many"])
        labels = labels_for(rng, kind)
        pixels = (
            np.random.default_rng(rng.randrange(2**32))
            .integers(13, 243, labels.shape)
            .astype(np.uint8)
        )
        # Measure with the real modules first to choose exact boundary values.
        meas = Measurements()
        image_sets = ImageSetList()
        image_set = image_sets.get_image_set(0)
        image_set.add("DNA", Image(pixels))
        object_set = ObjectSet()
        objs = Objects()
        objs.segmented = labels
        object_set.add_objects(objs, "Nuclei")
        intensity = MeasureImageIntensity()
        intensity.images_list.value = "DNA"
        pipe = Pipeline()
        for number, module in enumerate((intensity, size_shape), 1):
            module.set_module_num(number)
            pipe.add_module(module)
            module.run(Workspace(pipe, module, image_set, object_set, meas, image_sets))
        areas = np.asarray(meas.get_current_measurement("Nuclei", "AreaShape_Area"))
        mean_intensity = float(
            meas.get_current_image_measurement("Intensity_MeanIntensity_DNA")
        )
        stat = {
            "avg": float(np.mean(areas)) if len(areas) else 0.0,
            "min": float(np.min(areas)) if len(areas) else 0.0,
            "max": float(np.max(areas)) if len(areas) else 0.0,
        }
        flag_specs = []
        for _ in range(rng.randint(1, 2)):
            criteria = []
            for _ in range(rng.randint(1, 2)):
                source = rng.choice(
                    ["average_objects", "all_objects", "all_objects", "image"]
                )
                if source == "image":
                    criteria.append(
                        {
                            "source": "image",
                            "measurement": "Intensity_MeanIntensity_DNA",
                            "minimum": rng.choice([None, mean_intensity - 0.05]),
                            "maximum": rng.choice(
                                [None, mean_intensity + 0.05, mean_intensity - 0.05]
                            ),
                        }
                    )
                    continue
                pick = rng.choice(list(stat))
                base = (
                    stat[pick]
                    if source == "average_objects"
                    else stat[rng.choice(["min", "max"])]
                )
                criteria.append(
                    {
                        "source": source,
                        "object": "Nuclei",
                        "measurement": rng.choice(
                            [
                                "AreaShape_Area",
                                "AreaShape_Area",
                                "AreaShape_BoundingBoxArea",
                            ]
                        ),
                        "minimum": rng.choice(
                            [None, base, base - 0.5, base + 0.5, base - 1]
                        ),
                        "maximum": rng.choice(
                            [None, base, base - 0.5, base + 0.5, base + 1]
                        ),
                    }
                )
            if rng.random() < 0.3:
                rules_file = rng.choice(["three_class.txt", "ties.txt"])
                criteria = [
                    {
                        "source": "rules",
                        "rules_file": rules_file,
                        "classes": rng.choice(
                            [["1"], ["2"], ["1", "2"]]
                            + ([["3"]] if rules_file == "three_class.txt" else [])
                        ),
                        "fuzzy": False,
                    }
                ]
            flag_specs.append(
                {
                    "name": f"F{len(flag_specs)}",
                    "all": rng.random() < 0.4,
                    "skip": rng.random() < 0.5,
                    "criteria": criteria,
                }
            )
        spec = {"flags": flag_specs, "ignore_last": rng.random() < 0.3}
        flag = build_flag(spec)
        text = dump([intensity, size_shape, flag])
        key = f"p{index}"
        pipelines[key] = text
        group = None
        if spec["ignore_last"]:
            group = (rng.randint(1, 3), 3)
        flags, skip, _ = run_flag(
            flag,
            measurements=meas,
            objects=object_set,
            image_set=image_set,
            group=group,
        )
        cases.append(
            {
                "pipeline": key,
                "labels": labels.tolist(),
                "pixels": pixels.tolist(),
                "group": list(group) if group else None,
                "expected": {"flags": flags, "skip": skip},
            }
        )
    return pipelines, cases


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    for name, text in RULE_FILES.items():
        (OUT / name).write_text(text, encoding="utf-8")
    # Rules files and Default Input Folder both resolve to the fixture folder.
    cellprofiler_core.preferences.set_default_image_directory(str(OUT))
    header = module_body(
        dump(
            [
                build_flag(
                    {
                        "flags": [
                            {
                                "name": "x",
                                "criteria": [{"source": "image", "measurement": "m"}],
                            }
                        ]
                    }
                )
            ]
        ),
        "FlagImage",
    )
    del header
    outputs = {
        "fuzzy.json": {"cases": fuzzy_cases(rng)},
        "rules_parse.json": {"cases": parse_cases(rng)},
        "rules_score.json": {"cases": score_cases(rng)},
        "object_tables.json": {"cases": object_table_cases(rng)},
        "last_cycle.json": {"cases": last_cycle_cases(rng)},
    }
    pipelines, cases = rules_flag_cases(rng)
    outputs["rules_flags.json"] = {"pipelines": pipelines, "cases": cases}
    pipelines, cases = end_to_end_cases(rng)
    outputs["end_to_end.json"] = {"pipelines": pipelines, "cases": cases}
    for name, payload in outputs.items():
        record = {"oracle": ORACLE, "seed": SEED, **payload}
        (OUT / name).write_text(
            json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(name, len(payload["cases"]), "cases")


if __name__ == "__main__":
    main()
