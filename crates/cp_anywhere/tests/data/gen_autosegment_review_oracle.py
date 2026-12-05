"""Regenerate ``autosegment_review_oracle.json`` from the Python oracle.

Run from the repository root with the project environment:

    .venv/bin/python crates/cp_anywhere/tests/data/gen_autosegment_review_oracle.py

Each case holds report evidence (the shape the Rust review module reads), a
list of review operations with caller-supplied timestamps, and the exact HTML
and ``review.json`` text that ``cp_anywhere.autosegment`` produces for them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cp_anywhere import autosegment as seg
from cp_anywhere.autosegment import (
    AutoSegmentResult,
    ReviewState,
    SizeEvidence,
    _render_report,
    _Trial,
)
from cp_anywhere.quality import ImageQualityReport, QualityGateResult, Status

OUT = Path(__file__).with_name("autosegment_review_oracle.json")


class _FixedNow:
    """Stands in for ``datetime`` so decisions carry caller-supplied stamps."""

    stamps: list[str] = []

    def __init__(self, text: str) -> None:
        self.text = text

    def isoformat(self) -> str:
        return self.text

    @classmethod
    def now(cls, _tz: object = None) -> _FixedNow:
        return cls(cls.stamps.pop(0))


def evidence(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "selected",
        "selected_pipeline_name": "classical",
        "selected_parameters": {"nuclei_threshold": 0.5},
        "stage0_profile": {"name": "fluorescence", "version": "1.0"},
        "stage0": {},
        "size": {"source": "off"},
        "candidates": [],
        "evaluations": [],
        "reference_scores": {},
        "channels": {"nuclei": "DNA", "cells": "AGP"},
        "seed": 42,
        "cp_anywhere_version": "0.1.0",
    }
    base.update(kw)
    return base


def build(ev: dict[str, Any], review: dict[str, Any]) -> AutoSegmentResult:
    reports = tuple(
        ImageQualityReport(
            image_id=image_id,
            status=Status[row["status"].upper()],
            metrics={},
            criteria_failed=dict(row["criteria_failed"]),
        )
        for image_id, row in ev["stage0"].items()
    )
    size = ev["size"]
    candidates = {
        c["pipeline_name"]: _Trial(c["parameters"], c["score"], {}, {})
        for c in ev["candidates"]
    }
    return AutoSegmentResult(
        status=ev["status"],
        stage0=QualityGateResult(
            reports, ev["stage0_profile"]["name"], ev["stage0_profile"]["version"]
        ),
        selected_pipeline_name=ev["selected_pipeline_name"],
        selected_parameters=ev["selected_parameters"],
        candidates=candidates,
        channels=ev["channels"],
        seed=ev["seed"],
        review=ReviewState(review_mode=review["mode"], status=review["initial_status"]),
        cp_anywhere_version=ev["cp_anywhere_version"],
        reference_scores=ev["reference_scores"],
        size=SizeEvidence(
            size["source"],
            size.get("typical_diameter_um"),
            size.get("pooled_diameter_px"),
        ),
    )


def wire(ev: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe evidence: integers beyond 64 bits become the words form."""
    seed = ev["seed"]
    if -(2**63) <= seed < 2**64:
        return ev
    magnitude, words = abs(seed), []
    while magnitude:
        words.append(magnitude & 0xFFFFFFFF)
        magnitude >>= 32
    return {**ev, "seed": {"negative": seed < 0, "words": words}}


def run(name: str, ev: dict[str, Any], review: dict[str, Any]) -> dict[str, Any]:
    result = build(ev, review)
    _FixedNow.stamps = [op["timestamp"] for op in review["ops"]]
    seg.datetime = _FixedNow  # type: ignore[assignment]
    outcomes = []
    for op in review["ops"]:
        try:
            if op["action"] == "accept":
                result.review.accept(reviewer=op["reviewer"], reason=op["reason"])
            elif op["action"] == "reject":
                result.review.reject(reviewer=op["reviewer"], reason=op["reason"])
            else:
                result.review.override(
                    selected=op["selected"],
                    reviewer=op["reviewer"],
                    reason=op["reason"],
                )
            outcomes.append({"ok": True, "status": result.review.status})
        except ValueError as err:
            outcomes.append({"ok": False, "error": str(err)})
    return {
        "name": name,
        "evidence": wire(ev),
        "review": review,
        "expected_outcomes": outcomes,
        "expected_review_json": json.dumps(result.review.to_dict(), indent=2),
        "expected_html": _render_report(result),
    }


def op(action: str, ts: str, reviewer=None, reason="", selected=None) -> dict[str, Any]:
    out = {"action": action, "timestamp": ts, "reviewer": reviewer, "reason": reason}
    if action == "override":
        out["selected"] = selected
    return out


def review(mode="optional", status="not_reviewed", ops=()) -> dict[str, Any]:
    return {"mode": mode, "initial_status": status, "ops": list(ops)}


STAGE0 = {
    "field-0": {"status": "pass", "criteria_failed": {}},
    "field-1": {"status": "review", "criteria_failed": {"blur": True, "sat": False}},
    "field-2": {"status": "fail", "criteria_failed": {"empty": True}},
}

HOSTILE = "<script>alert(\"x\")</script> & 'q' \u00e9 \U0001f600 \u2028 \x07\x7f\t\n\\"

cases = []
cases.append(run("empty", evidence(), review()))
cases.append(
    run(
        "basic",
        evidence(
            stage0=STAGE0,
            size={
                "source": "estimated",
                "typical_diameter_um": 18.25,
                "pooled_diameter_px": None,
            },
            candidates=[
                {
                    "pipeline_name": "classical",
                    "parameters": {
                        "nuclei_threshold": 0.5,
                        "cells_method": "watershed",
                        "log": True,
                        "n": 3,
                        "tiny": 1e-05,
                        "big": 1e16,
                        "huge": 1e22,
                        "third": 0.30000000000000004,
                        "whole": 5.0,
                        "neg": -0.0,
                    },
                    "score": 0.8123456789,
                }
            ],
            seed=5,
        ),
        review(ops=[op("accept", "2026-01-02T03:04:05+00:00", "dave")]),
    )
)
cases.append(
    run(
        "models_and_reference",
        evidence(
            stage0=STAGE0,
            size={"source": "estimated", "pooled_diameter_px": 12.34},
            candidates=[
                {"pipeline_name": "classical", "parameters": {}, "score": 12.0},
                {
                    "pipeline_name": "stardist",
                    "parameters": {"a": "b"},
                    "score": 0.03125,
                },
                {
                    "pipeline_name": "instanseg",
                    "parameters": {"z": 1, "a": 2},
                    "score": 0.00005,
                },
                {"pipeline_name": "splinedist", "parameters": {}, "score": 1e-07},
            ],
            reference_scores={
                "tuning": {"nuclei_f1": 0.123456789, "cells_dice": 0.5},
                "held_out": {"nuclei_f1": 0.00005, "cells_dice": 1.0},
            },
        ),
        review(
            mode="required",
            status="awaiting_approval",
            ops=[
                op(
                    "override", "2026-01-02T03:04:05+00:00", "ann", "better", "stardist"
                ),
                op("reject", "2026-01-02T03:05:00.123456+00:00", None, "no"),
                op("accept", "2026-01-03T00:00:00Z"),
            ],
        ),
    )
)
cases.append(
    run(
        "reference_partial",
        evidence(
            reference_scores={"tuning": {"nuclei_f1": 0.75, "cells_dice": 0.25}},
        ),
        review(ops=[op("reject", "t1", "r", "bad")]),
    )
)
cases.append(
    run(
        "reference_other_key_only",
        evidence(reference_scores={"other": {"nuclei_f1": 0.75, "cells_dice": 0.25}}),
        review(),
    )
)
cases.append(
    run(
        "hostile",
        evidence(
            status=HOSTILE,
            selected_pipeline_name=HOSTILE,
            stage0={
                HOSTILE: {"status": "pass", "criteria_failed": {HOSTILE: True}},
                "</td><td>": {"status": "fail", "criteria_failed": {}},
            },
            stage0_profile={"name": HOSTILE, "version": HOSTILE},
            size={"source": HOSTILE, "typical_diameter_um": 1.25},
            candidates=[
                {
                    "pipeline_name": HOSTILE,
                    "parameters": {HOSTILE: HOSTILE, "k": "</td>"},
                    "score": 1.0,
                }
            ],
            channels={"nuclei": HOSTILE, "cells": "<b>"},
            cp_anywhere_version=HOSTILE,
        ),
        review(
            mode="optional",
            status="not_reviewed",
            ops=[
                op("override", HOSTILE, HOSTILE, HOSTILE, HOSTILE),
                op("accept", "ts", HOSTILE, ""),
            ],
        ),
    )
)
cases.append(
    run(
        "no_selection_big_seed",
        evidence(
            status="review_required",
            selected_pipeline_name=None,
            selected_parameters=None,
            size={"source": "none"},
            seed=-(2**70) - 12345,
        ),
        review(mode="required", status="not_reviewed"),
    )
)
cases.append(
    run(
        "px_only_size",
        evidence(size={"source": "estimated", "pooled_diameter_px": 0.05}, seed=2**63),
        review(),
    )
)
cases.append(
    run(
        "disabled",
        evidence(),
        review(
            mode="disabled",
            status="not_reviewed",
            ops=[
                op("accept", "t", "a"),
                op("override", "t", "a", "r", "x"),
                op("reject", "t"),
            ],
        ),
    )
)
cases.append(
    run(
        "transitions",
        evidence(),
        review(
            ops=[
                op("reject", "t1", "a", "r1"),
                op("override", "t2", None, "", "classical"),
                op("reject", "t3", "b", "r3"),
                op("accept", "t4", "c", "r4"),
            ]
        ),
    )
)


def _sweep() -> dict[str, Any]:
    """Many awkward floats: exponent edges, ties at 4 places, long digits."""
    import random

    rng = random.Random(20260104)
    values = [
        0.0,
        -0.0,
        1e-4,
        9.999e-5,
        1e-5,
        1e15,
        9.99e15,
        1e16,
        1.5e16,
        123456789.125,
        0.00015,
        0.00025,
        0.5,
        2.5e-5,
        1 / 3,
        2 / 3,
        1e300,
        5e-324,
        1.7976931348623157e308,
    ]
    for _ in range(400):
        values.append(rng.uniform(-1, 1) * 10.0 ** rng.randint(-12, 22))
    for _ in range(200):
        values.append(rng.randrange(-50000, 50000) / 32768)  # exact binary ties
    candidates = [
        {
            "pipeline_name": f"p{i}",
            "parameters": {"x": v, "i": i, "t": i % 2 == 0},
            "score": v,
        }
        for i, v in enumerate(values)
    ]
    size = {"source": "estimated", "typical_diameter_um": rng.uniform(0, 100)}
    ref = {
        "tuning": {"nuclei_f1": rng.uniform(0, 1), "cells_dice": 0.12345},
        "held_out": {"nuclei_f1": 0.00005, "cells_dice": 0.99995},
    }
    return run(
        "float_sweep",
        evidence(candidates=candidates, size=size, reference_scores=ref),
        review(),
    )


cases.append(_sweep())
OUT.write_text(json.dumps(cases, indent=1, ensure_ascii=True) + "\n")
print(f"wrote {len(cases)} cases to {OUT}")
