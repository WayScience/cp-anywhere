"""CellProfiler Analyst rules for ``FlagImage``.

This is a port of ``cellprofiler.utilities.rules.Rules`` (CellProfiler 4.2.8)
for whole-image rules, checked against the real class by
``scripts/cppipe/generate_flag_image_sources.py``. It has three parts: the
rules-file line parser, Python's ``difflib`` fuzzy name matching, and the
scorer.

The browser and native Rust executor have the same code in
``crates/cp_anywhere/src/pipeline/flag_rules.rs``. This module takes rules
*text*; reading the file from disk is done by ``load_pipeline`` and is the one
part that exists only in Python, because a browser has no filesystem.

Rules text is ASCII. Numbers follow Python's ``float`` (so ``1_0`` and
``inf`` work); non-ASCII digits are rejected on purpose so Python and Rust
agree.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from difflib import get_close_matches
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

FUZZY_CUTOFF = 0.7

# The same pattern CellProfiler's ``Rules.parse`` uses.
_LINE = re.compile(
    r"^IF\s+\((?P<object_name>[^_]+)"
    r"_(?P<feature>\S+)"
    r"\s*(?P<comparitor>[><]=?)"
    r"\s*(?P<threshold>[^,]+)"
    r",\s*\[\s*(?P<true>[^\]]+)\s*\]"
    r",\s*\[\s*(?P<false>[^\]]+)\s*\]\s*\)$"
)


@dataclass(frozen=True)
class Rule:
    """One ``IF (Object_Feature <op> threshold, [true], [false])`` line.

    ``weights[0]`` scores a true comparison and ``weights[1]`` a false one.
    Like CellProfiler's parser, rows of different lengths are kept here and
    rejected when the rule is scored.
    """

    object_name: str
    feature: str
    comparitor: str
    threshold: float
    weights: tuple[tuple[float, ...], ...]


def python_float(text: str) -> float:
    """``float(text)`` for ASCII text; raises ``ValueError`` otherwise."""
    if not text.isascii():
        msg = f"could not convert string to float: {text!r}"
        raise ValueError(msg)
    return float(text)


def parse_rules(text: str) -> tuple[Rule, ...]:
    """Parse rules-file text. Lines that are not rules are ignored.

    Raises:
        ValueError: If a rule has a bad number, or the text has no rules.
    """
    rules = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        match = _LINE.match(line.strip())
        if match is None:
            continue
        groups = match.groupdict()
        weights = tuple(
            tuple(python_float(w.strip()) for w in groups[key].split(","))
            for key in ("true", "false")
        )
        rules.append(
            Rule(
                groups["object_name"],
                groups["feature"],
                groups["comparitor"],
                python_float(groups["threshold"]),
                weights,
            )
        )
    if not rules:
        msg = "No rules found"
        raise ValueError(msg)
    return tuple(rules)


def closest_measurement_name(
    columns: Iterable[tuple[str, str]],
    object_name: str,
    feature: str,
    *,
    full: bool,
    allow_fuzzy: bool,
) -> str:
    """Return the matching column name, or ``""``.

    Same as ``Rules.Rule.return_fuzzy_measurement_name``. Without ``full`` the
    leading ``object_name_`` is cut off by length, even when the match belongs
    to another scope, exactly as CellProfiler does.
    """
    names = [f"{scope}_{name}" for scope, name in columns]
    cutoff = FUZZY_CUTOFF if allow_fuzzy else 1
    found = get_close_matches(f"{object_name}_{feature}", names, 1, cutoff)
    if not found:
        return ""
    return found[0] if full else found[0][len(object_name) + 1 :]


def score_rules(
    rules: Sequence[Rule],
    table: Mapping[str, Mapping[str, object]],
    *,
    allow_fuzzy: bool,
) -> tuple[float, ...]:
    """Score one image: one total per class, like ``Rules.score`` on one row.

    ``table`` maps a scope (``"Image"`` or an object name) to its columns. Only
    ``Image`` rules are scored. A non-finite value takes the false weights. A
    measurement that is not in the table raises ``ValueError``, like the
    failed lookup in CellProfiler.
    """
    columns = [(scope, name) for scope, scoped in table.items() for name in scoped]
    image = table.get("Image", {})
    total: list[float] | None = None
    for rule in rules:
        if rule.object_name != "Image":
            msg = f"the rules describe objects ({rule.object_name}) instead of images"
            raise ValueError(msg)
        on_true, on_false = rule.weights
        if len(on_true) != len(on_false):
            msg = "rule weights must list the same number of classes"
            raise ValueError(msg)
        name = closest_measurement_name(
            columns, "Image", rule.feature, full=False, allow_fuzzy=allow_fuzzy
        )
        if name not in image:
            msg = f"Image measurement {rule.feature!r} was not found"
            raise ValueError(msg)
        value = float(image[name])  # ty: ignore[invalid-argument-type]
        hit = (
            math.isfinite(value)
            and {
                "<": value < rule.threshold,
                "<=": value <= rule.threshold,
                ">": value > rule.threshold,
                ">=": value >= rule.threshold,
            }[rule.comparitor]
        )
        row = on_true if hit else on_false
        if total is None:
            total = list(row)
        elif len(total) == len(row):
            total = [a + b for a, b in zip(total, row, strict=True)]
        else:
            msg = "rules must list the same number of classes"
            raise ValueError(msg)
    if total is None:
        msg = "No rules to apply"
        raise ValueError(msg)
    return tuple(total)


def classes_hit(scores: Sequence[float], classes: Sequence[int]) -> bool:
    """Whether the best-scoring class is one of the selected classes (1-based).

    ``numpy.argmax`` rules: the first NaN wins, otherwise the first maximum.
    An image whose scores are all NaN hits nothing.
    """
    if all(math.isnan(score) for score in scores):
        return False
    nans = [i for i, score in enumerate(scores) if math.isnan(score)]
    best = nans[0] if nans else max(range(len(scores)), key=lambda i: scores[i])
    return any(selected - 1 == best for selected in classes)
