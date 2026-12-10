"""The held-out default is chosen without the dataset it is scored on."""

from __future__ import annotations

import math

import pandas as pd

from scripts.validation import selection_analysis as analysis
from scripts.validation.candidate_results import FEATURE, OK, REFERENCE, RUN

_BASELINE = "c000"
_LABELS = {"c000": "propagation", "c001": "propagation, log", "c002": "distance_n"}


def _metrics(
    name: str, f1: dict[str, float], blind: dict[str, float], images: int = 4
) -> pd.DataFrame:
    rows = []
    for image in range(images):
        for candidate, value in f1.items():
            rows.append(
                {
                    "dataset": name,
                    "image_id": f"{name}-{image}",
                    "task": "secondary",
                    "nuclei_source": "predicted",
                    "reference_name": "human",
                    "candidate_id": candidate,
                    f"{RUN}status": OK,
                    f"{REFERENCE}f1": value,
                    f"{FEATURE}current_score": 1.0 - value,
                    f"{FEATURE}proposed_score": blind[candidate],
                }
            )
    return pd.DataFrame(rows)


def test_the_default_is_chosen_on_other_datasets_and_scored_here() -> None:
    good_log = {"c000": 0.5, "c001": 0.8, "c002": 0.2}
    data = {
        "one": _metrics("one", good_log, good_log),
        "two": _metrics("two", good_log, good_log),
        "four": _metrics("four", good_log, good_log),
        "three": _metrics("three", {"c000": 0.6, "c001": 0.3, "c002": 0.2}, good_log),
    }
    table = analysis.where_gains_come_from(data, _LABELS, _BASELINE).set_index(
        "dataset"
    )
    assert table.loc["three", "fixed_elsewhere_is"] == "propagation, log"
    # The default that suited the others is a bad choice here, and the table says so.
    assert table.loc["three", "fixed_elsewhere"] == 0.3
    assert table.loc["three", "baseline"] == 0.6
    assert table.loc["one", "fixed_elsewhere"] == 0.8


def test_the_oracle_is_the_best_per_image_and_blind_rules_never_beat_it() -> None:
    f1 = {"c000": 0.5, "c001": 0.8, "c002": 0.2}
    data = {"a": _metrics("a", f1, f1), "b": _metrics("b", f1, f1)}
    table = analysis.where_gains_come_from(data, _LABELS, _BASELINE).set_index(
        "dataset"
    )
    assert table.loc["a", "oracle"] == 0.8
    assert table.loc["a", "proposed_score"] == 0.8
    assert table.loc["a", "current_score"] <= table.loc["a", "oracle"]


def test_a_named_default_is_scored_beside_the_blind_rules() -> None:
    f1 = {"c000": 0.5, "c001": 0.8, "c002": 0.2}
    blind = {"c000": 0.9, "c001": 0.1, "c002": 0.1}  # the blind score picks badly
    data = {"a": _metrics("a", f1, blind), "b": _metrics("b", f1, blind)}
    table = analysis.where_gains_come_from(
        data, _LABELS, _BASELINE, named={"log_on": "c001"}
    ).set_index("dataset")
    assert table.loc["a", "log_on"] == 0.8
    assert table.loc["a", "proposed_score"] == 0.5
    assert table.loc["a", "proposed_minus_log_on"] < 0


def test_a_single_dataset_has_no_default_chosen_elsewhere() -> None:
    f1 = {"c000": 0.5, "c001": 0.8}
    table = analysis.where_gains_come_from(
        {"a": _metrics("a", f1, f1)}, _LABELS, _BASELINE
    )
    assert math.isnan(table.loc[0, "fixed_elsewhere"])
    assert table.loc[0, "fixed_elsewhere_is"] == "no other dataset"


def test_datasets_that_share_images_do_not_choose_each_others_defaults() -> None:
    f1 = {"c000": 0.5, "c001": 0.8}
    data = {
        "bbbc038": _metrics("bbbc038", f1, f1),
        "bbbc039": _metrics("bbbc039", f1, f1),
    }
    table = analysis.where_gains_come_from(data, _LABELS, _BASELINE)
    assert (table["fixed_elsewhere_chosen_on"] == 0).all()
