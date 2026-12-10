"""Split benchmark tables so that related images never straddle a split.

Decision models learn from the candidate tables, so a leak between training and
test images would flatter them. Three kinds of relation are kept together:

- images that share a ``group_id`` (a well, a plate, a layout, a stack of focus
  planes of one scene);
- every image of one dataset, when a whole dataset is held out;
- datasets that share images (``benchmarks/datasets/overlaps.json``), which move as
  one unit.

    from scripts.validation import splits
    folds = splits.grouped_folds(images, folds=5, seed=0)

All functions are deterministic for a given seed.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

OVERLAPS = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "datasets" / "overlaps.json"
)
KEY = ("dataset", "group_id")


def dataset_clusters(path: Path = OVERLAPS) -> dict[str, str]:
    """Map each dataset to a cluster. Datasets that share images share one."""
    shared = json.loads(path.read_text(encoding="utf-8"))["shared_images"]
    parent: dict[str, str] = {}

    def find(name: str) -> str:
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for item in shared:
        first, *rest = item["datasets"]
        for other in rest:
            parent[find(other)] = find(first)
    return {name: find(name) for name in list(parent)}


def cluster_of(dataset: str, clusters: dict[str, str]) -> str:
    return clusters.get(dataset, dataset)


def grouped_folds(table: pd.DataFrame, folds: int = 5, seed: int = 0) -> pd.Series:
    """A fold number for every row. Rows with the same dataset cluster and group match.

    Groups are shuffled with ``seed`` and dealt out one at a time to the fold with
    the fewest rows, so folds stay close in size.
    """
    if folds < 2:  # noqa: PLR2004
        raise ValueError("folds must be at least 2")
    clusters = dataset_clusters()
    unit = table.apply(
        lambda row: f"{cluster_of(str(row['dataset']), clusters)}|{row['group_id']}",
        axis=1,
    )
    sizes = unit.value_counts()
    order = np.random.default_rng(seed).permutation(sizes.index.to_numpy())
    load = np.zeros(folds, dtype=int)
    assigned: dict[str, int] = {}
    for name in order:
        fold = int(np.argmin(load))
        assigned[name] = fold
        load[fold] += int(sizes[name])
    return unit.map(assigned).astype(int)


def leave_one_dataset_out(
    table: pd.DataFrame,
) -> Iterator[tuple[str, pd.Index, pd.Index]]:
    """Held-out cluster name, then the train and test row labels.

    A cluster of datasets that share images is held out together.
    """
    clusters = dataset_clusters()
    names = table["dataset"].map(lambda d: cluster_of(str(d), clusters))
    for held_out in sorted(names.unique()):
        yield held_out, table.index[names != held_out], table.index[names == held_out]


def check_no_leak(table: pd.DataFrame, fold: pd.Series) -> list[str]:
    """Problems if any dataset cluster and group appears in more than one fold."""
    clusters = dataset_clusters()
    unit = table.apply(
        lambda row: f"{cluster_of(str(row['dataset']), clusters)}|{row['group_id']}",
        axis=1,
    )
    spread = fold.groupby(unit).nunique()
    return [f"{name} is in {n} folds" for name, n in spread.items() if n > 1]
