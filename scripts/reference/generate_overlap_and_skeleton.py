# ty: ignore[import-not-found]
# ruff: noqa: ANN001, ANN201, ANN202, PLR0913, PLR0915, PLR0917, PLR2004
"""Regenerate the overlap, skeleton, and EMD fixtures from CellProfiler 4.2.8.

Drives the real ``MeasureImageOverlap``, ``MeasureObjectOverlap`` and
``MeasureObjectSkeleton`` modules (and, for "K Means" decimation, the real
scikit-learn ``KMeans`` they call) on deterministic seeded sweeps, plus the
hand-built counterexamples the tests rely on. Writes:

- ``fixtures/overlap_and_skeleton/reference.json`` (image overlap, object
  overlap, and object skeleton with hole-filling variants), and
- ``fixtures/overlap_and_skeleton/skeleton_emd_and_masks.json`` (skeleton
  decimated EMD, image masks, and the crop error messages), and
- ``fixtures/overlap_and_skeleton/kmeans_emd.json`` (above-cap K Means EMD).

Run under the reference environment:

    PYTHONPATH=~/.cache/cp-anywhere/reference/cellprofiler \\
    ~/.cache/cp-anywhere/reference/venv/bin/python \\
    scripts/reference/generate_overlap_and_skeleton.py
"""

import json
import os
import warnings
from pathlib import Path

import numpy as np
from cellprofiler.modules.measureimageoverlap import MeasureImageOverlap
from cellprofiler.modules.measureobjectoverlap import MeasureObjectOverlap
from cellprofiler.modules.measureobjectskeleton import MeasureObjectSkeleton
from cellprofiler_core.image import Image, ImageSetList
from cellprofiler_core.measurement import Measurements
from cellprofiler_core.object import Objects, ObjectSet
from cellprofiler_core.preferences import set_headless

set_headless()

OUT = Path(__file__).resolve().parents[2] / "fixtures/overlap_and_skeleton"
COMMIT = "2df090ff281cff80943fe679a1c3192fbda9cd6d"


def _single_digit_ids(labels):
    """Object rows are stored as one digit per cell, so IDs wrap at 9.

    Merged IDs are fine: the tests exercise overlap scoring, not object
    distinctness, and CellProfiler's own measurements only look at the
    per-pixel pair (truth label, test label).
    """
    ids = np.cumsum(labels).reshape(labels.shape).astype(np.uint32)
    return (ids % 9) * labels


def labels_to_rows(labels):
    return ["".join(str(int(v)) for v in row) for row in labels]


def object_workspace(truth, test, skeleton=None):
    objects = ObjectSet()
    for name, labels in (("Truth", truth), ("Test", test)):
        item = Objects()
        item.segmented = labels
        objects.add_objects(item, name)
    images = ImageSetList().get_image_set(0)
    if skeleton is not None:
        images.add("Skel", Image(skeleton > 0))
    images.add("Truth", Image(truth > 0))
    images.add("Test", Image(test > 0))
    return objects, images


def run_image_and_object_overlap(truth, test):
    """Two-module run: MeasureImageOverlap then MeasureObjectOverlap."""
    objects, images = object_workspace(truth, test)
    records = {}

    def put(key, value):
        records[key] = float(value)

    image = MeasureImageOverlap()
    image.ground_truth.value, image.test_img.value = "Truth", "Test"
    image.wants_emd.value = False
    image.max_points.value = 250
    image.decimation_method.value = "K Means"
    image.max_distance.value = 250
    image.penalize_missing.value = False

    obj = MeasureObjectOverlap()
    obj.object_name_GT.value = "Truth"
    obj.object_name_ID.value = "Test"

    class WS:
        image_set = images
        get_objects = objects.get_objects
        object_set = objects

        measurements = type(
            "M",
            (),
            {"add_image_measurement": staticmethod(put)},
        )()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        image.run(WS())
        obj.run(WS())
    return records


def run_object_skeleton(labels, skeleton, max_hole, with_intensity=None):
    objects, images = object_workspace(labels, labels, skeleton=skeleton)
    module = MeasureObjectSkeleton()
    module.seed_objects_name.value = "Truth"
    module.image_name.value = "Skel"
    module.wants_to_fill_holes.value = max_hole is not None
    if max_hole is not None:
        module.maximum_hole_size.value = max_hole
    wrapper = Measurements()

    class WS:
        image_set = images
        get_objects = objects.get_objects
        object_set = objects
        measurements = wrapper

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module.run(WS())
    features = {}
    for key in wrapper.get_feature_names("Truth"):
        features[key] = np.asarray(
            wrapper.get_current_measurement("Truth", key)
        ).tolist()
    return features


def main():
    rng = np.random.default_rng(20261207)
    cases = []
    # A hand-drawn skeleton case with a known branch/endpoint structure and a
    # small hand-verifiable overlap, kept so a generator bug cannot erase it.
    skeleton = np.zeros((12, 15), dtype=np.uint32)
    skeleton[2:9, 8] = 1
    skeleton[2, 3:11] = 1
    skeleton[8, 8:11] = 1
    truth = np.zeros((12, 15), dtype=np.uint32)
    truth[3:5, 3:5] = 3
    test = np.zeros((12, 15), dtype=np.uint32)
    test[0, 6] = 2
    test[0, 10] = 5
    test[1, 11] = 5
    test[2, 3] = 1
    test[2, 4] = 1
    test[2, 5] = 2
    test[2, 6] = 2
    test[3, 3] = 2
    test[3, 4] = 2
    test[7, 3] = 5
    test[7, 7] = 5
    test[7, 10] = 5
    test[8, 7] = 4
    test[8, 8] = 4
    test[8, 10] = 5
    max_hole = None
    features = run_object_skeleton(truth, skeleton, max_hole)
    overlap = run_image_and_object_overlap(truth, test)
    cases.append(
        {
            "case": 0,
            "truth": labels_to_rows(truth),
            "test": labels_to_rows(test),
            "skeleton": labels_to_rows(skeleton),
            "max_hole": max_hole,
            "overlap": overlap,
            "skeleton_features": features,
        }
    )
    # Seeded random sweeps over shapes and densities.
    for case in range(1, 5):
        height = int(rng.integers(8, 20))
        width = int(rng.integers(8, 22))
        density = [0.08, 0.2, 0.7, 0.9][case % 4]
        truth = (rng.random((height, width)) < density).astype(np.uint32)
        # Rows are stored as one digit per cell, so IDs wrap at 9; merged
        # IDs are fine, the tests exercise overlap scoring, not distinctness.
        truth = _single_digit_ids(truth)
        test = _single_digit_ids(test)
        test_density = [0.35, 0.65, 0.1, 0.8][case % 4]
        test = (rng.random((height, width)) < test_density).astype(np.uint32)
        test = _single_digit_ids(test)
        skeleton = (rng.random((height, width)) < 0.35).astype(np.uint32)
        max_hole = [2, 10, None, 4][case % 4]
        features = run_object_skeleton(truth, skeleton, max_hole)
        overlap = run_image_and_object_overlap(truth, test)
        cases.append(
            {
                "case": case,
                "truth": labels_to_rows(truth),
                "test": labels_to_rows(test),
                "skeleton": labels_to_rows(skeleton),
                "max_hole": max_hole,
                "overlap": overlap,
                "skeleton_features": features,
            }
        )
    reference = {"cellprofiler_commit": COMMIT, "cases": cases}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reference.json").write_text(json.dumps(reference, indent=1) + "\n")

    # Skeleton-decimated EMD sweep, mirroring skel.get_kmeans_points sizes.
    emd_rng = np.random.default_rng(915)
    values = []
    for i in range(150):
        shape = (int(emd_rng.integers(3, 15)), int(emd_rng.integers(3, 18)))
        a = (emd_rng.random(shape) < (i % 9 + 1) / 10).astype(np.uint32)
        b = (emd_rng.random(shape) < ((i // 3) % 9 + 1) / 10).astype(np.uint32)
        points = [4, 2, 130, 250, 99][i % 5]
        distance = [2, 5, 1, 10, 4][i % 5]
        penalty = i % 2 == 0
        module = MeasureObjectOverlap()
        module.max_points.value = points
        module.max_distance.value = distance
        module.penalize_missing.value = penalty
        module.decimation_method.value = "Skeleton"
        x, y = Objects(), Objects()
        x.segmented, y.segmented = a, b
        score = int(module.compute_emd(y, x))
        values.append(
            {
                "gt": a.tolist(),
                "test": b.tolist(),
                "max_points": points,
                "max_distance": distance,
                "penalize": penalty,
                "emd": score,
            }
        )
    masked_rng = np.random.default_rng(4242)
    masked = []
    for i in range(60):
        shape = (int(masked_rng.integers(4, 12)), int(masked_rng.integers(4, 12)))
        truth = (masked_rng.random(shape) < 0.3).astype(bool)
        test = (masked_rng.random(shape) < 0.3).astype(bool)
        truth_mask = (masked_rng.random(shape) < 0.5).astype(bool)
        test_mask = (masked_rng.random(shape) < 0.5).astype(bool)
        decimation = "skeleton" if i % 2 == 0 else "kmeans"
        max_points = [6, 130, 250, 4][i % 4]
        max_distance = 5 + i % 3
        penalize = i % 2 == 0
        metrics = image_overlap_emd(
            truth,
            test,
            truth_mask,
            test_mask,
            decimation,
            max_points,
            max_distance,
            penalize,
        )
        masked.append(
            {
                "truth": truth.tolist(),
                "test": test.tolist(),
                "truth_mask": truth_mask.tolist(),
                "test_mask": test_mask.tolist(),
                "decimation": decimation,
                "max_points": max_points,
                "max_distance": max_distance,
                "penalize": penalize,
                "metrics": metrics,
            }
        )
    crop = [
        ["smaller", "ValueError: Image to be cropped is smaller: (3, 4) vs (5, 6)"],
        [
            "bigger",
            "RuntimeError: Images are of different size and no crop mask available.\n"
            "Use the Crop and Align modules to match images of different sizes.",
        ],
    ]
    payload = {"emd": values, "masked": masked, "crop": crop}
    (OUT / "skeleton_emd_and_masks.json").write_text(
        json.dumps(payload, indent=1) + "\n"
    )
    print(
        "wrote",
        OUT / "reference.json",
        len(cases),
        "cases;",
        OUT / "skeleton_emd_and_masks.json",
        len(values),
        "emd cases",
    )


def image_overlap_emd(
    truth, test, truth_mask, test_mask, decimation, max_points, max_distance, penalize
):
    """Run the real MeasureImageOverlap with EMD on one masked pair."""
    objects = ObjectSet()
    images = ImageSetList().get_image_set(0)
    for name, labels in (("Truth", truth), ("Test", test)):
        item = Objects()
        item.segmented = labels.astype(np.uint32)
        objects.add_objects(item, name)
    images.add("Truth", Image(truth, mask=truth_mask))
    images.add("Test", Image(test, mask=test_mask))
    records = {}

    def put(key, value):
        records[key] = value

    class WS:
        image_set = images
        get_objects = objects.get_objects
        object_set = objects

        measurements = type(
            "M",
            (),
            {"add_image_measurement": staticmethod(put)},
        )()

    image = MeasureImageOverlap()
    image.ground_truth.value, image.test_img.value = "Truth", "Test"
    image.wants_emd.value = True
    image.max_points.value = max_points if max_points >= 100 else 250
    image.decimation_method.value = "K Means" if decimation == "kmeans" else "Skeleton"
    image.max_distance.value = max_distance
    image.penalize_missing.value = penalize

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            image.run(WS())
        except Exception as error:
            return {"error": f"{type(error).__name__}: {error}"}
    return {
        key: (value.item() if hasattr(value, "item") else value)
        for key, value in records.items()
    }


def generate_kmeans_emd():
    """Capture clustered EMD with a pinned, single-thread reference."""
    import sklearn  # noqa: PLC0415
    from threadpoolctl import threadpool_info, threadpool_limits  # noqa: PLC0415

    if (np.__version__, sklearn.__version__) != ("1.23.5", "1.3.2"):
        msg = "K Means fixtures require NumPy 1.23.5 and scikit-learn 1.3.2"
        raise RuntimeError(msg)
    blas = {
        (pool.get("architecture"), pool.get("version"))
        for pool in threadpool_info()
        if pool["internal_api"] == "openblas"
    }
    if not {("armv8", "0.3.20"), ("armv8", "0.3.18")} <= blas:
        msg = "K Means fixtures require the arm64 OpenBLAS reference wheels"
        raise RuntimeError(msg)
    rng = np.random.default_rng(956)
    cases = []
    # Include cropped foreground, sparse label IDs, and cases with fewer
    # distinct locations than centers (overlapping pixels count twice).
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(15):
            points = [100, 140, 250][i % 3]
            shape = [(11, 12), (17, 19), (26, 21)][i % 3]
            distance = [9, 5, 20][i % 3]
            penalty = i % 2 == 0
            truth = rng.random(shape) < (0.80 if i == 0 else 0.62)
            test = rng.random(shape) < (0.80 if i == 0 else 0.69)
            masks = None
            if i % 5 == 1:
                masks = [rng.random(shape) < 0.9 for _ in range(2)]
            labels = [a * (1 + 4 * (rng.random(shape) < 0.4)) for a in (truth, test)]
            gt, found = Objects(), Objects()
            gt.segmented, found.segmented = (a.astype(np.uint32) for a in labels)
            module = MeasureObjectOverlap()
            module.max_points.value = points
            module.decimation_method.value = "K Means"
            module.max_distance.value = distance
            module.penalize_missing.value = penalty
            assert module.max_points.value == points < len(gt.ijv) + len(found.ijv)
            active = (
                np.ones(shape, dtype=bool) if masks is None else masks[0] & masks[1]
            )
            assert points < np.count_nonzero(truth & active) + np.count_nonzero(
                test & active
            )
            truth_mask, test_mask = masks or (None, None)
            image_columns = image_overlap_emd(
                truth, test, truth_mask, test_mask, "kmeans", points, distance, penalty
            )
            cases.append(
                {
                    "truth": labels_to_rows(labels[0]),
                    "test": labels_to_rows(labels[1]),
                    "masks": [labels_to_rows(mask) for mask in masks]
                    if masks
                    else None,
                    "max_points": points,
                    "max_distance": distance,
                    "penalize": penalty,
                    "object_emd": int(module.compute_emd(found, gt)),
                    "image_emd": image_columns["Overlap_EarthMoversDistance_Test"],
                }
            )
    payload = {
        "cellprofiler_commit": COMMIT,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "openblas": {"architecture": "armv8", "numpy": "0.3.20", "scipy": "0.3.18"},
        "threads": 1,
        "cases": cases,
    }
    (OUT / "kmeans_emd.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()
    generate_kmeans_emd()
