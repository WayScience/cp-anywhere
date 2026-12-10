"""Related images and datasets stay together across splits."""

from __future__ import annotations

import pandas as pd

from scripts.validation import splits

_FOLDS = 4


def _table() -> pd.DataFrame:
    rows = []
    for dataset, groups in (
        ("bbbc039", 6),
        ("bbbc038", 5),
        ("bbbc018", 4),
        ("helacytonuc", 9),
    ):
        for group in range(groups):
            rows.extend(
                {
                    "dataset": dataset,
                    "group_id": f"g{group}",
                    "image_id": f"{dataset}-{group}-{i}",
                }
                for i in range(3)
            )
    return pd.DataFrame(rows)


def test_datasets_that_share_images_form_one_cluster() -> None:
    clusters = splits.dataset_clusters()
    assert clusters["bbbc038"] == clusters["bbbc039"] == clusters["bbbc018"]
    assert "helacytonuc" not in clusters
    assert splits.cluster_of("helacytonuc", clusters) == "helacytonuc"


def test_a_group_never_straddles_two_folds() -> None:
    table = _table()
    fold = splits.grouped_folds(table, _FOLDS, seed=1)
    assert splits.check_no_leak(table, fold) == []
    assert set(fold) == set(range(_FOLDS))


def test_same_group_name_in_overlapping_datasets_stays_together() -> None:
    table = _table()
    fold = splits.grouped_folds(table, _FOLDS, seed=2)
    unit = table.assign(fold=fold)
    for group in ("g0", "g1"):
        part = unit[
            unit["dataset"].isin(["bbbc038", "bbbc039", "bbbc018"])
            & (unit["group_id"] == group)
        ]
        assert part["fold"].nunique() == 1


def test_folds_repeat_for_a_seed_and_change_with_another() -> None:
    table = _table()
    first = splits.grouped_folds(table, _FOLDS, seed=3)
    assert first.equals(splits.grouped_folds(table, _FOLDS, seed=3))
    assert not first.equals(splits.grouped_folds(table, _FOLDS, seed=4))


def test_holding_out_a_dataset_holds_out_everything_it_shares_with() -> None:
    table = _table()
    held = {
        name: (train, test) for name, train, test in splits.leave_one_dataset_out(table)
    }
    train, test = next(v for k, v in held.items() if k != "helacytonuc")
    assert set(table.loc[test, "dataset"]) == {"bbbc038", "bbbc039", "bbbc018"}
    assert not set(table.loc[train, "dataset"]) & {"bbbc038", "bbbc039", "bbbc018"}
    assert len(held) == 2  # noqa: PLR2004
