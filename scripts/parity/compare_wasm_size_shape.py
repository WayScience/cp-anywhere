"""Compare real Chromium WASM size/shape output with the saved CP oracle.

First build the WASM package with wasm-pack. This script needs the browser
example's existing Node dependencies and Playwright Chromium installation.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def family(name: str) -> str:
    """Distinguish the real module's optional column groups."""
    if name.startswith("AreaShape_Zernike_"):
        return "zernike"
    if "Moment" in name or "InertiaTensor" in name:
        return "advanced"
    return "standard"


def fixture_inputs() -> tuple[list[dict], list[dict]]:
    """Prepare strict JSON inputs and matching reference columns."""
    inputs = []
    expected = []
    for path in sorted((ROOT / "fixtures/size_shape").glob("*.json")):
        fixture = json.loads(path.read_text())
        labels = np.asarray(fixture["labels"], dtype=np.uint32)
        for zernikes, advanced in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            enabled = {"standard"}
            if zernikes:
                enabled.add("zernike")
            if advanced:
                enabled.add("advanced")
            inputs.append(
                {
                    "shape": list(labels.shape),
                    "images": {"DNA": [0.0] * labels.size},
                    "objects": {"Cells": labels.ravel().tolist()},
                    "image_id": path.stem,
                    "families": ["object_size_shape"],
                    "size_shape_calculate_zernikes": zernikes,
                    "size_shape_calculate_advanced": advanced,
                }
            )
            expected.append(
                {
                    name: values
                    for name, values in fixture["features"].items()
                    if family(name) in enabled
                }
            )
    if not inputs:
        raise ValueError("no real size/shape fixtures found")
    return inputs, expected


def context_inputs() -> tuple[list[dict], dict]:
    """Load both unchanged full-label planes and their CellProfiler scores."""
    context = ROOT / "fixtures/size_shape/zernike_context"
    scopes = json.loads((context / "oracle.json").read_text())["scopes"]
    inputs = []
    with np.load(context / "labels.npz", allow_pickle=False) as archive:
        for scope, reference in scopes.items():
            labels = archive[f"{scope}_labels"].astype("<u4", copy=False)
            if (
                list(labels.shape) != reference["shape"]
                or hashlib.sha256(labels.tobytes()).hexdigest()
                != reference["labels_sha256"]
            ):
                raise AssertionError(f"{scope}: full-label fixture changed")
            inputs.append(
                {
                    "shape": list(labels.shape),
                    "images": {"DNA": [0.0] * labels.size},
                    "objects": {scope: labels.ravel().tolist()},
                    "image_id": scope,
                    "families": ["object_size_shape"],
                    "size_shape_calculate_zernikes": True,
                    "size_shape_calculate_advanced": False,
                }
            )
    return inputs, scopes


def compare_context(outputs: list[dict], scopes: dict) -> int:
    """Check exact IDs and Zernike values from both browser entry points."""
    checked = 0
    for output, (scope, reference) in zip(outputs, scopes.items(), strict=True):
        ids = list(range(1, reference["label_count"] + 1))
        for entrypoint in ("json", "typed"):
            result = output[entrypoint]
            if result["object_ids"] != {scope: ids}:
                raise AssertionError(f"{entrypoint}.{scope}: object IDs differ")
            features = result["features"][scope]
            names = {name for name in features if family(name) == "zernike"}
            for oid, obj in reference["objects"].items():
                expected = obj["full_field"]
                if names != set(expected):
                    raise AssertionError(
                        f"{entrypoint}.{scope}: Zernike columns differ"
                    )
                for name, value in expected.items():
                    if len(features[name]) != len(ids):
                        raise AssertionError(
                            f"{entrypoint}.{scope}.{name}: length differs"
                        )
                    np.testing.assert_allclose(
                        features[name][int(oid) - 1],
                        value,
                        rtol=1e-10,
                        atol=1e-10,
                        err_msg=f"{entrypoint}.{scope}[{oid}].{name}",
                    )
                    checked += 1
    return checked


def volume_inputs() -> tuple[list[dict], dict]:
    """Load direct 3D measurement cases without changing packed oracle rows."""
    oracle = ROOT / "fixtures/size_shape_volume/oracle.json"
    cases = json.loads(oracle.read_text())["cases"]
    inputs = [
        {
            "shape": case["shape"],
            "images": {"DNA": [0.0] * len(case["labels"])},
            "objects": {"Cells": case["labels"]},
            "image_id": name,
            "families": ["object_size_shape"],
            "size_shape_calculate_zernikes": True,
            "size_shape_calculate_advanced": False,
        }
        for name, case in cases.items()
    ]
    advanced_cases = {
        f"advanced/{name}": {
            **case,
            "columns": {**case["columns"], "AreaShape_Solidity": case["solidity"]},
        }
        for name, case in cases.items()
        if "solidity" in case
    }
    inputs += [
        {
            **item,
            "image_id": f"advanced/{item['image_id']}",
            "size_shape_calculate_advanced": True,
        }
        for item in inputs
        if f"advanced/{item['image_id']}" in advanced_cases
    ]
    cases.update(advanced_cases)
    return inputs, cases


def compare_volume_columns(result: dict, case: dict, context: str) -> tuple[int, int]:
    """Check measurements and count the known LAPACK difference separately."""
    if "error" in result:
        raise AssertionError(f"{context}: {result['error']}")
    present = sorted(set(case["labels"]) - {0})
    ids = list(range(1, max(present, default=0) + 1))
    gaps = set(ids) - set(present)
    if result["object_ids"] != {"Cells": ids}:
        raise AssertionError(f"{context}: object IDs differ")
    actual = result["features"]["Cells"]
    if actual.keys() != case["columns"].keys():
        raise AssertionError(f"{context}: column names differ")
    checked = 0
    known = 0
    for feature, oracle_values in case["columns"].items():
        column = actual[feature]
        if len(column) != len(ids) or any(
            column[id_ - 1] != {"nonfinite": "NaN"} for id_ in gaps
        ):
            raise AssertionError(f"{context}.{feature}: ID slots differ")
        values = [column[id_ - 1] for id_ in present]
        reference = oracle_values
        if (
            context.rsplit(".", 1)[-1].removeprefix("advanced/") == "tunnel_and_gap"
            and feature == "AreaShape_MinorAxisLength"
        ):
            # CP's rank-one inertia matrix leaves a tiny roundoff residue.
            if values.pop() != 0.0:
                raise AssertionError(f"{context}.{feature}: expected a zero minor axis")
            reference = reference[:-1]
            known += 1
        if feature == "AreaShape_Solidity":
            expected = [
                {"nonfinite": "+Infinity"} if v == "Infinity" else v for v in reference
            ]
            if values != expected:
                raise AssertionError(f"{context}.{feature}: {values!r} != {expected!r}")
        else:
            np.testing.assert_allclose(
                values,
                reference,
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"{context}.{feature}",
            )
        checked += len(values)
    return checked, known


def compare_volume(outputs: list[dict], cases: dict) -> tuple[int, int]:
    """Check standard 3D columns, missing ID slots, and named errors."""
    checked = known = 0
    for output, (case_name, case) in zip(outputs, cases.items(), strict=True):
        for entrypoint in ("json", "typed"):
            result = output[entrypoint]
            context = f"{entrypoint}.{case_name}"
            if "error" in case:
                expected = (
                    case["error"].rstrip(".")
                    if case_name != "singleton_axis"
                    else "nonempty 3D labels require"
                )
                if expected not in result.get("error", ""):
                    raise AssertionError(
                        f"{context}: expected {expected!r}, got {result}"
                    )
                continue
            count, differences = compare_volume_columns(result, case, context)
            checked += count
            known += differences
    return checked, known


def compare() -> dict[str, int | str]:
    """Execute both WASM entry points and compare every selected column."""
    inputs, expected = fixture_inputs()
    full_fields, scopes = context_inputs()
    volumes, volume_cases = volume_inputs()
    completed = subprocess.run(
        ["node", str(ROOT / "examples/browser-vite/run-size-shape-check.mjs")],
        input=json.dumps(inputs + full_fields + volumes, allow_nan=False),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    outputs = json.loads(completed.stdout)
    first_volume = len(inputs) + len(full_fields)
    if len(outputs) != first_volume + len(volumes):
        raise AssertionError("browser output case count does not match inputs")
    column_count = 0
    scalar_count = 0
    markers = {"NaN": np.nan, "+Infinity": np.inf, "-Infinity": -np.inf}
    for output, columns in zip(outputs[: len(inputs)], expected, strict=True):
        for entrypoint in ("json", "typed"):
            actual = output[entrypoint]["features"]["Cells"]
            if set(actual) != set(columns):
                raise AssertionError(f"{entrypoint}: selected column names differ")
            for name, values in columns.items():
                decoded = [
                    markers[v["nonfinite"]] if isinstance(v, dict) else v
                    for v in actual[name]
                ]
                np.testing.assert_allclose(
                    decoded,
                    values,
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                    err_msg=f"{entrypoint}.{name}",
                )
                column_count += 1
                scalar_count += len(values)
    volume_checked, volume_known = compare_volume(outputs[first_volume:], volume_cases)
    return {
        "runtime": "real Playwright Chromium, wasm32-unknown-unknown",
        "cases": len(inputs),
        "entrypoints": 2,
        "column_comparisons": column_count,
        "scalar_comparisons": scalar_count,
        "full_label_cases": len(full_fields),
        "full_label_zernike_comparisons": compare_context(
            outputs[len(inputs) : first_volume], scopes
        ),
        "volume_cases": len(volume_cases),
        "volume_scalar_comparisons": volume_checked,
        "volume_known_axis_differences": volume_known,
        "mismatches": 0,
    }


def main() -> None:
    """Run the comparison and optionally save a replay report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare()
    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
