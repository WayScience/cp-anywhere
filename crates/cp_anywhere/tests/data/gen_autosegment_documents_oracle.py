"""Regenerate ``autosegment_documents_oracle.json`` from the Python oracle.

Run from the repository root with the project environment:

    .venv/bin/python crates/cp_anywhere/tests/data/gen_autosegment_documents_oracle.py

Two kinds of case, both made by calling the real ``AutoSegmentResult.save``,
``save_review`` and ``report``:

``config`` cases hold ``payload_json`` (the ``segmentation-config.json`` fields
the caller supplies: everything Python writes except the ``model`` block) and
the exact ``expected_text`` Python wrote.

``document`` cases hold the report evidence JSON, an initial review record, a
list of review operations with caller-supplied timestamps, the review text
Python wrote after each operation (or its error), and the final report HTML.
"""

# One-off data generator: payloads and settings are arbitrary JSON, so its
# helpers take loosely typed values on purpose.
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

from cp_anywhere import autosegment as seg
from cp_anywhere.autosegment import (
    AutoSegmentResult,
    ObjectPolicy,
    ReviewState,
    SizeEvidence,
    _Trial,
)
from cp_anywhere.quality import ImageQualityReport, QualityGateResult, Status

OUT = Path(__file__).with_name("autosegment_documents_oracle.json")


class _FixedNow:
    """Stands in for ``datetime`` so decisions carry caller-supplied stamps."""

    stamps: ClassVar[list[str]] = []

    def __init__(self, text: str) -> None:
        self.text = text

    def isoformat(self) -> str:
        return self.text

    @classmethod
    def now(cls, _tz: object = None) -> _FixedNow:
        return cls(cls.stamps.pop(0))


seg.datetime = _FixedNow  # type: ignore[assignment]


class _StubPipeline:
    """Returns fixed Identify settings so ``save`` can embed ``cppipe_settings``."""

    settings: tuple[dict[str, Any], dict[str, Any]] = ({}, {})

    def __init__(self, *, overrides: Any, cppipe: Any) -> None:
        pass

    def seeded_settings(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return self.settings


def words(seed: int) -> Any:
    """JSON-safe seed: integers beyond 64 bits become the words form."""
    if -(2**63) <= seed < 2**64:
        return seed
    magnitude, out = abs(seed), []
    while magnitude:
        out.append(magnitude & 0xFFFFFFFF)
        magnitude >>= 32
    return {"negative": seed < 0, "words": out}


def result_for(**kw: Any) -> AutoSegmentResult:
    base: dict[str, Any] = {
        "status": "selected",
        "stage0": QualityGateResult(
            (
                ImageQualityReport("a", Status.PASS, {}, {}),
                ImageQualityReport("b", Status.REVIEW, {}, {"blur": True}),
                ImageQualityReport("c", Status.FAIL, {}, {"empty": True}),
            ),
            "fluorescence",
            "1.0",
        ),
        "selected_pipeline_name": "classical",
        "selected_parameters": {"nuclei_threshold": "otsu", "nuclei_min_diameter": 6.5},
        "candidates": {},
        "channels": {"nuclei": "DNA", "cells": "AGP"},
        "seed": 42,
        "review": ReviewState("optional", "not_reviewed"),
        "cp_anywhere_version": "0.1.0",
    }
    base.update(kw)
    return AutoSegmentResult(**base)


def saved(result: AutoSegmentResult) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "segmentation-config.json"
        result.save(path)
        return path.read_text()


def config_case(name: str, cppipe: tuple[dict, dict] | None = None, **kw: Any) -> dict:
    result = result_for(**kw)
    if cppipe is not None:
        result.cppipe = SimpleNamespace(shrink_primary=True)  # type: ignore[assignment]
        _StubPipeline.settings = cppipe
        seg.ClassicalPipeline = _StubPipeline  # type: ignore[assignment,misc]
    text = saved(result)
    payload = json.loads(text)
    payload.pop("model", None)
    payload["seed"] = words(result.seed)
    return {
        "name": name,
        "payload_json": json.dumps(payload),
        "expected_text": text,
    }


config_cases: list[dict] = []
for pipeline in (
    "classical",
    "stardist",
    "instanseg",
    "splinedist",
    "cellpose",
    "other",
):
    config_cases.append(
        config_case(f"pipeline_{pipeline}", selected_pipeline_name=pipeline)
    )

config_cases.append(
    config_case(
        "no_selection",
        status="review_required",
        selected_pipeline_name=None,
        selected_parameters=None,
    )
)
config_cases.append(
    config_case(
        "size_and_policy",
        size=SizeEvidence(
            "estimated",
            18.25,
            None,
            {"a": 12.0, "b": 11.5},
            {"a": 12.25, "b": 1e-05},
            {"a": 0.5, "b": 0.6},
        ),
        policy=ObjectPolicy(True, False, (0.6, 1.5)),
        reference_scores={
            "tuning": {"nuclei_f1": 0.123456789, "cells_dice": 0.5},
            "held_out": {"nuclei_f1": 0.00005, "cells_dice": 1.0},
        },
    )
)
config_cases.append(
    config_case(
        "int_size_range",
        policy=ObjectPolicy(False, True, (1, 40)),
        size=SizeEvidence("estimated", None, 12.34),
    )
)
config_cases.append(
    config_case(
        "cppipe_passthrough",
        cppipe=(
            {
                "threshold_range": (0.0, 1.0),
                "min_diameter": 8,
                "max_diameter": 80.5,
                "name": "Nuclei",
                "exclude_border": True,
                "empty": {},
                "none": None,
                "nested": [[1, 2.0], [], {"k": [True, False]}],
            },
            {"distance_to_dilate": 10, "method": "distance_n"},
        ),
        selected_pipeline_name="stardist",
    )
)
HOSTILE = "<script>alert(\"x\")</script> & 'q' \u00e9 \U0001f600 \u2028 \x07\x7f\t\n\\"
config_cases.append(
    config_case(
        "hostile_text",
        status=HOSTILE,
        channels={"nuclei": HOSTILE, "cells": "\u00fc"},
        cp_anywhere_version=HOSTILE,
        selected_parameters={HOSTILE: HOSTILE, "k": "</td>"},
    )
)
config_cases.append(config_case("seed_negative", seed=-7))
config_cases.append(config_case("seed_big_negative", seed=-(2**70) - 12345))
config_cases.append(config_case("seed_u64_max", seed=2**64 - 1))
config_cases.append(config_case("seed_beyond_u64", seed=2**64))


def _float_sweep() -> dict:
    import random

    rng = random.Random(20260105)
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
        0.5,
        2.5e-5,
        1 / 3,
        2 / 3,
        1e300,
        5e-324,
        1.7976931348623157e308,
        1e22,
    ]
    values += [rng.uniform(-1, 1) * 10.0 ** rng.randint(-12, 22) for _ in range(300)]
    values += [rng.randrange(-50000, 50000) / 32768 for _ in range(100)]
    params: dict[str, Any] = {f"p{i}": v for i, v in enumerate(values)}
    params["flag"] = True
    params["count"] = 3
    params["neg_count"] = -12
    return config_case(
        "float_sweep",
        selected_parameters=params,
        cppipe=({"values": values[:50]}, {"values": values[50:100]}),
        reference_scores={
            "tuning": {"nuclei_f1": rng.uniform(0, 1), "cells_dice": 0.12345}
        },
    )


config_cases.append(_float_sweep())


# ---------------------------------------------------------------------------
# Report and review documents
# ---------------------------------------------------------------------------


def evidence(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "selected",
        "selected_pipeline_name": "classical",
        "selected_parameters": {"nuclei_threshold": "otsu"},
        "stage0_profile": {"name": "fluorescence", "version": "1.0"},
        "stage0": {
            "a": {"status": "pass", "criteria_failed": {}},
            "b": {"status": "review", "criteria_failed": {"blur": True, "sat": False}},
            "c": {"status": "fail", "criteria_failed": {"empty": True}},
        },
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
            image_id,
            Status[row["status"].upper()],
            {},
            dict(row["criteria_failed"]),
        )
        for image_id, row in ev["stage0"].items()
    )
    size = ev["size"]
    candidates = {
        c["pipeline_name"]: _Trial(c["parameters"], c["score"], {}, {})
        for c in ev["candidates"]
    }
    seed = ev["seed"]
    if isinstance(seed, dict):
        seed = sum(w << (32 * i) for i, w in enumerate(seed["words"]))
        seed = -seed if ev["seed"]["negative"] else seed
    return AutoSegmentResult(
        status=ev["status"],
        stage0=QualityGateResult(
            reports, ev["stage0_profile"]["name"], ev["stage0_profile"]["version"]
        ),
        selected_pipeline_name=ev["selected_pipeline_name"],
        selected_parameters=ev["selected_parameters"],
        candidates=candidates,
        channels=ev["channels"],
        seed=seed,
        review=ReviewState(review["mode"], review["initial_status"]),
        cp_anywhere_version=ev["cp_anywhere_version"],
        reference_scores=ev["reference_scores"],
        size=SizeEvidence(
            size["source"],
            size.get("typical_diameter_um"),
            size.get("pooled_diameter_px"),
        ),
    )


def read_text(write: Any, result: AutoSegmentResult) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out"
        write(result, path)
        return path.read_text()


def op(action: str, ts: str, reviewer=None, reason="", selected=None) -> dict[str, Any]:
    out = {"action": action, "timestamp": ts, "reviewer": reviewer, "reason": reason}
    if action == "override":
        out["selected"] = selected
    return out


def document_case(
    name: str,
    ev: dict[str, Any],
    mode: str = "optional",
    status: str = "not_reviewed",
    ops: list[dict[str, Any]] = (),  # type: ignore[assignment]
) -> dict[str, Any]:
    review = {"mode": mode, "initial_status": status}
    result = build(ev, review)
    initial = read_text(AutoSegmentResult.save_review, result)
    _FixedNow.stamps = [o["timestamp"] for o in ops]
    steps = []
    for o in ops:
        try:
            if o["action"] == "accept":
                result.review.accept(reviewer=o["reviewer"], reason=o["reason"])
            elif o["action"] == "reject":
                result.review.reject(reviewer=o["reviewer"], reason=o["reason"])
            else:
                result.review.override(
                    selected=o["selected"], reviewer=o["reviewer"], reason=o["reason"]
                )
            steps.append(
                {"ok": True, "text": read_text(AutoSegmentResult.save_review, result)}
            )
        except ValueError as err:
            steps.append({"ok": False, "error": str(err)})
    return {
        "name": name,
        "evidence_json": json.dumps(ev),
        "mode": mode,
        "initial_status": status,
        "initial_review_text": initial,
        "ops": list(ops),
        "steps": steps,
        "final_review_text": read_text(AutoSegmentResult.save_review, result),
        "expected_html": read_text(AutoSegmentResult.report, result),
    }


def _doc_cases() -> list[dict]:
    cases = [
        document_case("empty", evidence(stage0={})),
        document_case(
            "accept",
            evidence(
                size={"source": "estimated", "typical_diameter_um": 18.25},
                candidates=[
                    {
                        "pipeline_name": "classical",
                        "parameters": {
                            "nuclei_threshold": "otsu",
                            "x": 0.5,
                            "n": 3,
                            "t": True,
                        },
                        "score": 0.8123456789,
                    },
                    {"pipeline_name": "stardist", "parameters": {}, "score": 12.0},
                ],
            ),
            ops=[op("accept", "2026-01-02T03:04:05+00:00", "dave")],
        ),
        document_case(
            "required_chain",
            evidence(
                size={"source": "estimated", "pooled_diameter_px": 12.34},
                candidates=[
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
        document_case(
            "disabled",
            evidence(),
            mode="disabled",
            ops=[
                op("accept", "t", "a"),
                op("override", "t", "a", "r", "x"),
                op("reject", "t"),
            ],
        ),
        document_case(
            "hostile",
            evidence(
                status=HOSTILE,
                selected_pipeline_name=HOSTILE,
                selected_parameters=None,
                stage0={
                    HOSTILE: {"status": "pass", "criteria_failed": {HOSTILE: True}}
                },
                stage0_profile={"name": HOSTILE, "version": HOSTILE},
                size={"source": HOSTILE, "typical_diameter_um": 1.25},
                candidates=[
                    {
                        "pipeline_name": HOSTILE,
                        "parameters": {HOSTILE: HOSTILE},
                        "score": 1.0,
                    }
                ],
                channels={"nuclei": HOSTILE, "cells": "<b>"},
                cp_anywhere_version=HOSTILE,
            ),
            status="<s>",
            ops=[op("override", HOSTILE, HOSTILE, HOSTILE, HOSTILE)],
        ),
        document_case(
            "big_seed",
            evidence(
                status="review_required",
                selected_pipeline_name=None,
                selected_parameters=None,
                seed={"negative": True, "words": [12345, 0, 64]},
            ),
            mode="required",
        ),
    ]
    return cases


document_cases = _doc_cases()
OUT.write_text(
    json.dumps(
        {"config": config_cases, "documents": document_cases},
        indent=1,
        ensure_ascii=True,
    )
    + "\n"
)
print(
    f"wrote {len(config_cases)} config and {len(document_cases)} document "
    f"cases to {OUT}"
)
