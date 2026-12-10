"""Pure NumPy reference for the whole-cell boundary checks.

The Rust core (and so Python and WASM) must match these functions. Every step
uses plain float64 arithmetic in a fixed order so the Rust port can repeat it.
This file is the specification and the fixture generator's source; the package
does not import it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

HISTOGRAM_BINS = 256
LOG_FLOOR = 1e-4
MATCH_IOU = 0.5
MAJORITY = 0.5
MIN_PIECE = 0.1
_FOUR = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _shift(array: np.ndarray, dy: int, dx: int, fill: float) -> np.ndarray:
    """``out[y, x] = array[y - dy, x - dx]``; pixels from outside become ``fill``."""
    out = np.full_like(array, fill)
    h, w = array.shape
    out[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = array[
        max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)
    ]
    return out


def border_ids(labels: np.ndarray) -> np.ndarray:
    edge = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    return np.unique(edge[edge > 0])


def touching_ids(labels: np.ndarray) -> np.ndarray:
    """IDs that have a 4-neighbor with a different nonzero label."""
    found = np.zeros(labels.shape, dtype=bool)
    for dy, dx in _FOUR:
        other = _shift(labels, dy, dx, 0)
        found |= (labels > 0) & (other > 0) & (other != labels)
    return np.unique(labels[found])


def cell_classes(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IDs that do not touch the image border, and whether each touches a cell."""
    ids = np.setdiff1d(np.unique(labels[labels > 0]), border_ids(labels))
    return ids, np.isin(ids, touching_ids(labels))


def otsu_cut(image: np.ndarray) -> float:
    """Otsu cut of ln(max(image, floor)), returned as an intensity.

    Bins are ``floor((v - lo) * 256 / (hi - lo))`` capped at 255. The cut is the
    upper edge of the bin that maximizes the between-class variance; ties keep
    the lowest bin. A flat or empty image returns infinity.
    """
    values = np.log(np.maximum(image[np.isfinite(image)], LOG_FLOOR))
    if values.size == 0:
        return float("inf")
    lo, hi = float(values.min()), float(values.max())
    if lo == hi:
        return float("inf")
    index = np.minimum(
        np.floor((values - lo) * HISTOGRAM_BINS / (hi - lo)).astype(np.int64),
        HISTOGRAM_BINS - 1,
    )
    hist = np.bincount(index, minlength=HISTOGRAM_BINS).astype(np.float64)
    weight = hist / hist.sum()
    centers = lo + (np.arange(HISTOGRAM_BINS) + 0.5) * (hi - lo) / HISTOGRAM_BINS
    omega = np.cumsum(weight)
    mean = np.cumsum(weight * centers)
    best, best_bin = -1.0, 0
    for k in range(HISTOGRAM_BINS - 1):
        w0 = omega[k]
        if w0 <= 0.0 or w0 >= 1.0:
            continue
        between = (mean[-1] * w0 - mean[k]) ** 2 / (w0 * (1.0 - w0))
        if between > best:
            best, best_bin = float(between), k
    return float(np.exp(lo + (best_bin + 1) * (hi - lo) / HISTOGRAM_BINS))


def grow(labels: np.ndarray, steps: int) -> np.ndarray:
    """Each empty pixel takes the largest neighbor label, ``steps`` times."""
    grown = labels.copy()
    for _ in range(steps):
        neighbor = np.maximum.reduce([_shift(grown, dy, dx, 0) for dy, dx in _FOUR])
        fill = (grown == 0) & (neighbor > 0)
        if not fill.any():
            break
        grown = np.where(fill, neighbor, grown)
    return grown


def log_gradient(image: np.ndarray) -> np.ndarray:
    """Magnitude of the central-difference gradient of the 3x3-smoothed ln image.

    Out-of-image neighbors repeat the nearest edge pixel.
    """
    logged = np.log(np.maximum(image, LOG_FLOOR))
    pad = np.pad(logged, 1, mode="edge")
    h, w = logged.shape
    smooth = np.zeros_like(logged)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            smooth += pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
    smooth /= 9.0
    pad = np.pad(smooth, 1, mode="edge")
    gy = (pad[0:h, 1 : 1 + w] - pad[2 : 2 + h, 1 : 1 + w]) / 2.0
    gx = (pad[1 : 1 + h, 0:w] - pad[1 : 1 + h, 2 : 2 + w]) / 2.0
    return np.hypot(gx, gy)


def median(values: np.ndarray) -> float:
    ordered = np.sort(values.ravel())
    n = ordered.size
    return float((ordered[(n - 1) // 2] + ordered[n // 2]) / 2.0)


def crowded_ids(nuclei: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Nucleus IDs and whether another nucleus center is within ``spacing`` diameters.

    The diameter is the median ``2 * sqrt(area / pi)``. Fewer than three nuclei
    are never crowded.
    """
    flat = nuclei.ravel()
    size = int(nuclei.max()) + 1
    area = np.bincount(flat, minlength=size).astype(np.float64)
    ids = np.nonzero(area[1:])[0] + 1
    if ids.size < 3:
        return ids, np.zeros(ids.size, dtype=bool)
    rows, cols = np.divmod(np.arange(flat.size), nuclei.shape[1])
    cy = np.bincount(flat, weights=rows, minlength=size)[ids] / area[ids]
    cx = np.bincount(flat, weights=cols, minlength=size)[ids] / area[ids]
    diameter = median(2.0 * np.sqrt(area[ids] / np.pi))
    gap = np.hypot(cy[:, None] - cy[None, :], cx[:, None] - cx[None, :])
    np.fill_diagonal(gap, np.inf)
    return ids, gap.min(axis=1) <= spacing * diameter


def field_checks(
    cells: np.ndarray,
    nuclei: np.ndarray,
    image: np.ndarray,
    reach_px: int,
    spacing: float,
) -> dict[str, np.ndarray]:
    """Per-cell checks for one field. Arrays are indexed like ``ids``.

    ``missed``: signal within ``reach_px`` outside the cell over all nearby
    signal. ``spill``: cell pixels that are not signal. ``inner``: mean gradient
    of cell pixels that touch no other label, over the image's mean gradient.
    ``edge_hi``: share of the cell's outer-edge pixels whose gradient exceeds the
    image median (NaN if the cell has no outer edge). ``crowded``: the cell's
    nucleus has a neighbor within ``spacing`` diameters.
    """
    labels = cells.astype(np.int64)
    pixels = np.asarray(image, dtype=np.float64)
    flat = labels.ravel()
    size = int(labels.max()) + 1
    signal = pixels > otsu_cut(pixels)
    area = np.bincount(flat, minlength=size).astype(np.float64)
    inside = np.bincount(flat, weights=signal.ravel(), minlength=size)
    ring = np.where(labels == 0, grow(labels, reach_px), 0)
    near = np.bincount(ring.ravel(), weights=signal.ravel(), minlength=size)
    with np.errstate(divide="ignore", invalid="ignore"):
        missed = np.where(near + inside > 0, near / (near + inside), 0.0)
        spill = np.where(area > 0, 1.0 - inside / area, 0.0)
    gradient = log_gradient(pixels)
    owned = labels > 0
    background_edge = np.zeros(labels.shape, dtype=bool)
    other_edge = np.zeros(labels.shape, dtype=bool)
    for dy, dx in _FOUR:
        inside_image = _shift(np.ones(labels.shape, dtype=bool), dy, dx, False)
        other = _shift(labels, dy, dx, 0)
        background_edge |= owned & inside_image & (other == 0)
        other_edge |= owned & (other > 0) & (other != labels)
    interior = owned & ~background_edge & ~other_edge
    count = np.bincount(flat, weights=interior.ravel(), minlength=size)
    total = np.bincount(flat, weights=(gradient * interior).ravel(), minlength=size)
    mean_gradient = float(gradient.mean())
    cut = median(gradient)
    edge_n = np.bincount(flat, weights=background_edge.ravel(), minlength=size)
    edge_hi = np.bincount(
        flat, weights=((gradient > cut) & background_edge).ravel(), minlength=size
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = np.where(count > 0, total / count / mean_gradient, np.nan)
        edge = np.where(edge_n > 0, edge_hi / edge_n, np.nan)
    ids, _ = cell_classes(labels)
    seeds, crowded = crowded_ids(nuclei.astype(np.int64), spacing)
    return {
        "ids": ids,
        "crowded": np.isin(ids, seeds[crowded]),
        "missed": missed[ids],
        "spill": spill[ids],
        "inner": inner[ids],
        "edge_hi": edge[ids],
    }


def reference_matches(
    predicted: np.ndarray, reference: np.ndarray
) -> dict[str, np.ndarray]:
    """Match each reference cell (not touching the border) to predicted cells."""
    pred, ref = predicted.astype(np.int64), reference.astype(np.int64)
    ids, touching = cell_classes(ref)
    both = (pred > 0) & (ref > 0)
    stride = int(ref.max()) + 1
    codes, shared = np.unique(pred[both] * stride + ref[both], return_counts=True)
    p_of, r_of = codes // stride, codes % stride
    area_p = np.bincount(pred.ravel()).astype(np.float64)
    area_r = np.bincount(ref.ravel(), minlength=stride).astype(np.float64)
    union = area_p[p_of] + area_r[r_of] - shared
    matched = np.isin(ids, r_of[shared / union > MATCH_IOU])
    piece = (shared / area_p[p_of] > MAJORITY) & (shared / area_r[r_of] >= MIN_PIECE)
    pieces = np.bincount(r_of[piece], minlength=stride)
    covers = shared / area_r[r_of] > MAJORITY
    covered = np.bincount(p_of[covers], minlength=area_p.size)
    merged = np.isin(ids, r_of[covers & (covered[p_of] >= 2)])
    return {
        "ids": ids,
        "touching": touching,
        "matched": matched,
        "split": pieces[ids] >= 2,
        "merged": merged,
    }


MIN_CELLS = 20
MARGIN = 0.02
INNER_CAP = 2.0
CLASSES = ("isolated", "touching")


def _mean(values: list[float]) -> float | None:
    kept = [v for v in values if v is not None and np.isfinite(v)]
    return float(sum(kept) / len(kept)) if kept else None


def _class_score(stats: dict) -> float | None:
    if stats["spill"] is None:
        return None
    parts = [1.0 - stats["spill"]]
    if stats["edge_hi"] is not None:
        parts.append(stats["edge_hi"])
    if stats["inner"] is not None:
        parts.append(min(max(stats["inner"], 0.0), INNER_CAP) / INNER_CAP)
    return _mean(parts)


def _pool(fields: list[dict]) -> dict[str, dict]:
    out = {}
    for name, flag in zip(CLASSES, (False, True), strict=True):
        rows = [
            {key: field[key][i] for key in ("missed", "spill", "inner", "edge_hi")}
            for field in fields
            for i in range(len(field["crowded"]))
            if field["crowded"][i] == flag
        ]
        stats = {
            "cells": len(rows),
            **{
                key: _mean([row[key] for row in rows])
                for key in ("missed", "spill", "inner", "edge_hi")
            },
            "reference": None,
        }
        stats["score"] = _class_score(stats)
        out[name] = stats
    return out


def _pool_reference(fields: list[dict]) -> dict | None:
    if any(field.get("reference") is None for field in fields):
        return None
    classes = {
        name: {"reference_cells": 0, "matched": 0, "split_cells": 0, "merged_cells": 0}
        for name in CLASSES
    }
    for field in fields:
        ref = field["reference"]
        for i, touching in enumerate(ref["touching"]):
            target = classes["touching" if touching else "isolated"]
            target["reference_cells"] += 1
            target["matched"] += int(ref["matched"][i])
            target["split_cells"] += int(ref["split"][i])
            target["merged_cells"] += int(ref["merged"][i])
    return {
        "dice": _mean([f["reference"]["dice"] for f in fields]),
        "f1": _mean([f["reference"]["f1"] for f in fields]),
        "classes": classes,
    }


def _percent(value: float) -> str:
    return f"{round(value * 100.0):.0f}%"


def _judge(base: dict, other: dict) -> tuple[str, list[str]]:
    gains, losses, problems, notes = [], [], [], []
    for name in CLASSES:
        first, second = base["classes"][name], other["classes"][name]
        if (
            first["score"] is None
            or second["score"] is None
            or first["cells"] < MIN_CELLS
            or second["cells"] < MIN_CELLS
        ):
            notes.append(
                f"{name}: fewer than {MIN_CELLS} cells, so not judged "
                f"({first['cells']} baseline, {second['cells']} here)"
            )
            continue
        change = second["score"] - first["score"]
        if change >= MARGIN:
            gains.append(name)
        elif change <= -MARGIN:
            losses.append(name)
        before, after = first["reference"], second["reference"]
        if before and after and before["reference_cells"] >= MIN_CELLS:
            if after["split_cells"] > before["split_cells"]:
                problems.append(
                    f"{name}: split reference cells {before['split_cells']} -> "
                    f"{after['split_cells']}"
                )
            if after["merged_cells"] > before["merged_cells"]:
                problems.append(
                    f"{name}: merged reference cells {before['merged_cells']} -> "
                    f"{after['merged_cells']}"
                )
            if after["reference_cells"]:
                was = before["matched"] / before["reference_cells"]
                now = after["matched"] / after["reference_cells"]
                if was - now >= MARGIN:
                    problems.append(
                        f"{name}: matched reference cells {_percent(was)} -> "
                        f"{_percent(now)}"
                    )
    if len(notes) == len(CLASSES):
        return "weak evidence", notes
    if gains:
        notes.append("helps " + " and ".join(gains))
    if losses:
        notes.append("hurts " + " and ".join(losses))
    notes += problems
    if gains and (losses or problems):
        return "review", notes
    if gains:
        return "better", notes
    if losses:
        return "worse", notes
    return ("review" if problems else "no clear difference"), notes


def _recommendation(candidates: list[dict]) -> str:
    better = ", ".join(c["label"] for c in candidates if c["verdict"] == "better")
    review = ", ".join(c["label"] for c in candidates if c["verdict"] == "review")
    if better:
        return (
            f"Review {better}. Each helped without hurting a class, but the score "
            "cannot order candidates this close. Keep the baseline until you "
            "confirm one on the overlay pictures."
        )
    if review:
        return (
            f"Keep the baseline. {review} helped some cells and hurt others, so "
            "check them on the overlay pictures first."
        )
    if all(c["verdict"] == "weak evidence" for c in candidates if not c["is_baseline"]):
        return (
            "Keep the baseline. There are too few cells in each class to tell the "
            "methods apart."
        )
    return "Keep the baseline. No candidate was clearly better."


def spearman(first: list[float], second: list[float]) -> float | None:
    if len(first) != len(second) or len(first) < 2:
        return None

    def ranks(values: list[float]) -> np.ndarray:
        order = np.argsort(values, kind="stable")
        out = np.zeros(len(values))
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            out[order[i : j + 1]] = ((i + 1) + (j + 1)) / 2.0
            i = j + 1
        return out

    a, b = ranks(first), ranks(second)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def assemble(request: dict) -> dict:
    """Independent pure-Python version of the Rust comparison assembly."""
    results: list[dict[str, Any]] = []
    for candidate in request["candidates"]:
        classes = _pool(candidate["fields"])
        reference = _pool_reference(candidate["fields"])
        if reference:
            for name in CLASSES:
                classes[name]["reference"] = reference["classes"][name]
        results.append(
            {
                "label": candidate["label"],
                "parameters": candidate.get("parameters"),
                "is_baseline": candidate["is_baseline"],
                "current_score": candidate["current_score"],
                "proposed_score": _mean([classes[n]["score"] for n in CLASSES]),
                "classes": classes,
                "reference": reference,
            }
        )
    base = next(r for r in results if r["is_baseline"])
    for row in results:
        if row["is_baseline"]:
            row["verdict"], row["notes"] = "baseline", []
        else:
            row["verdict"], row["notes"] = _judge(base, row)
    agreement = None
    if all(r["reference"] for r in results):
        truth: list[float] = [float(r["reference"]["f1"]) for r in results]
        current: list[float] = [float(r["current_score"]) for r in results]
        proposed: list[float] = [
            np.nan if r["proposed_score"] is None else float(r["proposed_score"])
            for r in results
        ]
        agreement = {
            "current": spearman(current, truth),
            "proposed": spearman(proposed, truth),
        }
    return {
        "candidates": results,
        "fields": len(request["candidates"][0]["fields"]),
        "cells_discard_edge": request["cells_discard_edge"],
        "crowded_spacing": request["crowded_spacing"],
        "rank_agreement": agreement,
        "recommendation": _recommendation(results),
    }
