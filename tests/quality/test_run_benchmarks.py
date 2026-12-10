"""The default configuration is valid and plans only what each manifest supports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scripts.validation import run_benchmarks as runner

_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "configurations"
    / "default.json"
)


def test_the_default_configuration_is_valid() -> None:
    config = runner.load_config(_CONFIG)
    assert config["seed"] == 12345  # noqa: PLR2004
    assert len({item["name"] for item in config["datasets"]}) == len(config["datasets"])


def test_a_dataset_without_whole_cell_labels_never_plans_a_secondary_run() -> None:
    config = runner.load_config(_CONFIG)
    plans = {item["name"]: runner.plan(item) for item in config["datasets"]}
    assert "secondary" in plans["helacytonuc"]
    assert "secondary" not in plans["bbbc039"]
    asked = runner.plan({"name": "bbbc039", "tracks": ["secondary", "nuclear"]})
    assert asked == ["nuclear"]  # secondary was asked for and is left out


def test_the_quality_track_needs_a_condition_or_degradations() -> None:
    item: dict[str, Any] = {"name": "bbbc006", "tracks": ["quality"]}
    config: dict[str, Any] = {"seed": 1, "random_candidates": 1, "datasets": [item]}
    assert any("quality" in p for p in runner.validate_config(config))
    item["quality"] = {"degradations": True}
    assert runner.validate_config(config) == []


@pytest.mark.parametrize(
    "bad",
    [
        {"datasets": []},
        {"seed": 1, "random_candidates": 1, "datasets": [{"name": "nope"}]},
    ],
)
def test_bad_configurations_are_reported(bad: dict) -> None:
    assert runner.validate_config(bad)
