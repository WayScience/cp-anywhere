"""Where do the gains come from: the candidates, the defaults, or the selection?

For each dataset, with nuclei segmented by AutoSegment and the human reference, the
table compares what one image would get from:

- ``baseline``: the search's starting setting;
- ``fixed_elsewhere``: one setting chosen on the *other* datasets only (best mean F1
  with every dataset weighing the same), then applied here. Datasets that share
  images with this one are left out of that choice (``overlaps.json``);
- ``current_score`` and ``proposed_score``: the blind scores, best candidate per
  image;
- ``oracle``: the best candidate per image, chosen with the reference.

``best_fixed`` in the other tables is chosen with the same dataset it is scored on,
so it is optimistic. ``fixed_elsewhere`` is the fair comparison for a default.

The difference ``oracle`` minus ``fixed_elsewhere`` is what selection could still add
to a good default. ``proposed_score`` minus ``fixed_elsewhere`` is what the blind
score actually adds. If it is negative, a fixed default is the better choice.
"""

from __future__ import annotations

import pandas as pd

from scripts.validation.candidate_results import FEATURE, OK, REFERENCE, RUN
from scripts.validation.splits import cluster_of, dataset_clusters

F1 = f"{REFERENCE}f1"
SCORES = {
    "current_score": f"{FEATURE}current_score",
    "proposed_score": f"{FEATURE}proposed_score",
}


def _secondary(metrics: pd.DataFrame, source: str, reference: str) -> pd.DataFrame:
    keep = (
        (metrics["task"] == "secondary")
        & (metrics["nuclei_source"] == source)
        & (metrics["reference_name"] == reference)
        & (metrics[f"{RUN}status"] == OK)
    )
    return metrics[keep]


def _pick(frame: pd.DataFrame, column: str, baseline: str) -> float:
    """Mean F1 when each image takes its highest-scoring candidate."""
    values = []
    for _, image in frame.groupby("image_id"):
        usable = image.dropna(subset=[column])
        row = usable.loc[usable[column].astype(float).idxmax()] if len(usable) else None
        values.append(
            float(row[F1])
            if row is not None
            else float(image.loc[image["candidate_id"] == baseline, F1].iloc[0])
        )
    return float(pd.Series(values).mean())


def where_gains_come_from(
    metrics_by_dataset: dict[str, pd.DataFrame],
    labels: dict[str, str],
    baseline: str,
    *,
    source: str = "predicted",
    reference: str = "human",
    named: dict[str, str] | None = None,
) -> pd.DataFrame:
    """One row per dataset. ``labels`` maps candidate id to a readable name.

    ``named`` maps a column name to a candidate id that was fixed before looking at
    these datasets, such as ``{"log_on": "c001"}``. It is scored like any default.
    """
    clusters = dataset_clusters()
    own = {
        name: _secondary(m, source, reference) for name, m in metrics_by_dataset.items()
    }
    own = {name: frame for name, frame in own.items() if not frame.empty}
    means = {
        name: frame.groupby("candidate_id")[F1].mean() for name, frame in own.items()
    }
    rows = []
    for name, frame in own.items():
        others = [
            other
            for other in own
            if cluster_of(other, clusters) != cluster_of(name, clusters)
        ]
        row = {
            "dataset": name,
            "images": int(frame["image_id"].nunique()),
            "baseline": float(means[name].get(baseline, float("nan"))),
            "oracle": float(frame.groupby("image_id")[F1].max().mean()),
        }
        if others:
            pooled = pd.concat([means[o] for o in others], axis=1).mean(axis=1)
            chosen = str(pooled.idxmax())
            row["fixed_elsewhere"] = float(means[name].get(chosen, float("nan")))
            row["fixed_elsewhere_is"] = labels.get(chosen, chosen)
            row["fixed_elsewhere_chosen_on"] = len(others)
        else:
            row["fixed_elsewhere"] = float("nan")
            row["fixed_elsewhere_is"] = "no other dataset"
            row["fixed_elsewhere_chosen_on"] = 0
        for rule, column in SCORES.items():
            row[rule] = (
                _pick(frame, column, baseline) if column in frame else float("nan")
            )
        row["selection_adds_over_fixed"] = (
            row["proposed_score"] - row["fixed_elsewhere"]
        )
        for column_name, candidate in (named or {}).items():
            row[column_name] = float(means[name].get(candidate, float("nan")))
            row[f"proposed_minus_{column_name}"] = (
                row["proposed_score"] - row[column_name]
            )
        rows.append(row)
    return pd.DataFrame(rows)
