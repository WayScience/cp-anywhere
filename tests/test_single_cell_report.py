"""Tests for the static single-cell report builder."""

import dataclasses
import hashlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

import cp_anywhere as cp

FAMILIES = ("image_intensity", "object_intensity", "object_size_shape")
SHAPE = (64, 64)
CENTERS = [(16, 10), (16, 32), (16, 54), (48, 10), (48, 32), (48, 54)]
# image id -> (treatment, disk brightness): the two groups differ a lot, so a
# sound projection must separate them.
# Named test constants (ruff PLR2004): three images of six objects each, with
# two channels and an outline per object.
OBJECTS = 18
IMAGE_COUNT = 3
ASSETS = OBJECTS * 3
SAMPLED = 7
RANKED = 5
DISK_RADIUS_SQUARED = 25
NEAREST = 5
PURITY = 0.95
DEFAULT_NEIGHBORS = 15
DEFAULT_EPOCHS = 500
TUNED_NEIGHBORS = 10
TUNED_MIN_DIST = 0.3
TUNED_EPOCHS = 80
TUNED_SEED = 5
OPAQUE = 255
CROP = 32
LARGE_CROP = 48
CENTER_TOLERANCE = 6
DATA_AND_PAGE_SCRIPTS = 2
IMAGES = {
    "plateA_A01": ("control", 1000),
    "plateA_A02": ("control", 1200),
    "plateB_B01": ("drug", 9000),
}


def _field(image_id: str, treatment: str, level: int) -> cp.ReportField:
    labels = np.zeros(SHAPE, dtype=np.int32)
    dna = np.full(SHAPE, 100, dtype=np.uint16)
    actin = np.full(SHAPE, 50, dtype=np.uint16)
    rows, cols = np.indices(SHAPE)
    for number, (row, col) in enumerate(CENTERS, start=1):
        radius = 3 + number % 4
        disk = (rows - row) ** 2 + (cols - col) ** 2 <= radius**2
        labels[disk] = number
        dna[disk] = level + 100 * number
        actin[disk] = level // 2 + 40 * number
    images = {"DNA": dna, "Actin": actin}
    objects = {"Nuclei": labels}
    result = cp.measure(images, objects, image_id=image_id, families=FAMILIES)
    return cp.ReportField(
        result, images, objects, {"treatment": treatment, "plate": image_id[:6]}
    )


@pytest.fixture(scope="module")
def fields() -> list[cp.ReportField]:
    return [_field(name, *meta) for name, meta in IMAGES.items()]


def _payload(root: Path) -> dict:
    page = (root / "index.html").read_text(encoding="utf-8")
    match = re.search(
        r'<script type="application/json" id="report-data">(.*?)</script>', page, re.S
    )
    assert match
    return json.loads(match.group(1))


def _options(**changes: Any) -> cp.ReportOptions:  # noqa: ANN401
    base = cp.ReportOptions(title="Test report", crop_size=32)
    return dataclasses.replace(base, **changes)


def test_builds_a_complete_report_and_every_asset_matches_its_hash(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    built = cp.build_single_cell_report(fields, tmp_path / "report", _options())
    root = built.path
    assert built.objects == OBJECTS
    assert built.images == IMAGE_COUNT
    assert (root / ".nojekyll").exists()
    assert not (tmp_path / ".report.partial").exists()
    catalog = pq.read_table(root / "data" / "image_assets.parquet").to_pylist()
    assert len(catalog) == ASSETS  # two channels plus the outline
    for row in catalog:
        data = (root / row["path"]).read_bytes()
        assert len(data) == row["bytes"]
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
    cells = pq.read_table(root / "data" / "cells.parquet")
    assert cells.num_rows == OBJECTS
    assert {"projection_1", "projection_2", "Metadata_treatment"} <= set(
        cells.column_names
    )
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["summary"]["displayed"] == OBJECTS
    assert manifest["assets"]["count"] == ASSETS
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest


def test_crops_are_fixed_size_and_share_one_display_range_per_channel(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    root = cp.build_single_cell_report(
        fields, tmp_path / "report", _options(crop_size=32)
    ).path
    payload = _payload(root)
    channel = payload["channels"][0]
    assert channel["name"] == "DNA"
    low, high = channel["low"], channel["high"]
    # Object 5 of the first image, with its centre pixel computed independently.
    position = payload["points"]["cell_id"].index("plateA_A01:Nuclei:5")
    path = f"assets/crops/{channel['dir']}/{payload['points']['stem'][position]}.jpg"
    with Image.open(root / path) as image:
        assert image.size == (CROP, CROP)
        assert image.mode == "L"
        crop = np.asarray(image)
    value = 1000 + 100 * 5
    expected = round(min(max((value - low) / (high - low), 0), 1) * 255)
    assert abs(int(crop[16, 16]) - expected) <= CENTER_TOLERANCE
    # Outside the image the crop is padded with the display minimum, not stretched.
    outline = root / f"assets/outlines/{payload['points']['stem'][position]}.png"
    with Image.open(outline) as image:
        rgba = np.asarray(image)
    assert rgba.shape == (CROP, CROP, 4)
    assert rgba[..., 3].max() == OPAQUE
    assert set(map(tuple, rgba[rgba[..., 3] > 0])) == {(255, 196, 0, 255)}


def _uniform_field(image_id: str, treatment: str, level: int) -> cp.ReportField:
    """Six identical disks whose only difference between images is brightness."""
    labels = np.zeros(SHAPE, dtype=np.int32)
    dna = np.full(SHAPE, 100, dtype=np.uint16)
    rows, cols = np.indices(SHAPE)
    for number, (row, col) in enumerate(CENTERS, start=1):
        disk = (rows - row) ** 2 + (cols - col) ** 2 <= DISK_RADIUS_SQUARED
        labels[disk] = number
        dna[disk] = level + 7 * number**2
    images, objects = {"DNA": dna}, {"Nuclei": labels}
    result = cp.measure(images, objects, image_id=image_id, families=FAMILIES)
    return cp.ReportField(result, images, objects, {"treatment": treatment})


def test_projection_separates_groups_that_differ_only_in_brightness(
    tmp_path: Path,
) -> None:
    pair = [
        _uniform_field("c1", "control", 1000),
        _uniform_field("c2", "control", 1100),
        _uniform_field("d1", "drug", 9000),
    ]
    pca = cp.build_single_cell_report(
        pair, tmp_path / "pca", _options(projection="pca")
    ).path
    cells = pq.read_table(pca / "data" / "cells.parquet").to_pandas()
    control = cells.loc[cells.Metadata_treatment == "control", "projection_1"]
    drug = cells.loc[cells.Metadata_treatment == "drug", "projection_1"]
    assert control.max() < drug.min() or drug.max() < control.min()
    # The default, UMAP, keeps each group's objects next to each other.
    umap = cp.build_single_cell_report(pair, tmp_path / "umap", _options()).path
    cells = pq.read_table(umap / "data" / "cells.parquet").to_pandas()
    xy = cells[["projection_1", "projection_2"]].to_numpy()
    group = cells.Metadata_treatment.to_numpy()
    near = ((xy[:, None] - xy[None]) ** 2).sum(axis=2)
    np.fill_diagonal(near, np.inf)
    nearest = np.argsort(near, axis=1)[:, :NEAREST]
    assert (group[nearest] == group[:, None]).mean() > PURITY


def test_pca_matches_an_independent_eigendecomposition(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    root = cp.build_single_cell_report(
        fields, tmp_path / "report", _options(projection="pca")
    ).path
    cells = pq.read_table(root / "data" / "cells.parquet").to_pandas()
    features = [
        c
        for c in cells.columns
        if not c.startswith(("Metadata_", "projection_"))
        and c not in {"cell_id", "image_id", "scope", "object_id"}
    ]
    matrix = cells[features].to_numpy(dtype=float)
    matrix = matrix[:, [np.nanstd(matrix[:, j]) > 0 for j in range(matrix.shape[1])]]
    matrix = np.where(np.isnan(matrix), np.nanmedian(matrix, axis=0), matrix)
    z = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)
    # Eigenvectors of the covariance matrix instead of the SVD the builder uses.
    values, vectors = np.linalg.eigh(z.T @ z)
    order = np.argsort(values)[::-1]
    expected = z @ vectors[:, order[:2]]
    got = cells[["projection_1", "projection_2"]].to_numpy()
    for axis in range(2):  # an eigenvector's sign is arbitrary
        assert np.allclose(np.abs(got[:, axis]), np.abs(expected[:, axis]), atol=1e-4)
    share = values[order[:2]] / values.sum()
    reported = _payload(root)["projection"]["explained_variance"]
    assert np.allclose(reported, share, atol=1e-5)


def test_sampling_is_seeded_and_the_page_states_the_population(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    def shown(name: str, seed: int) -> list[str]:
        out = tmp_path / name
        cp.build_single_cell_report(
            fields, out, _options(max_objects=SAMPLED, seed=seed)
        )
        return _payload(out)["points"]["cell_id"]

    first = shown("a", 3)
    assert len(first) == SAMPLED
    assert shown("b", 3) == first
    assert shown("c", 4) != first
    summary = _payload(tmp_path / "a")
    assert summary["summary"]["population"] == OBJECTS
    assert summary["sampling"] == {
        "seed": 3,
        "max_objects": SAMPLED,
        "sampled": True,
    }


def test_the_same_inputs_build_the_same_report(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    one = cp.build_single_cell_report(fields, tmp_path / "one", _options())
    two = cp.build_single_cell_report(fields, tmp_path / "two", _options())
    assert one.manifest == two.manifest
    assert (one.path / "index.html").read_bytes() == (
        two.path / "index.html"
    ).read_bytes()


def test_paths_are_read_lazily_and_give_the_same_report(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    on_disk = []
    for item in fields:
        stem = item.result.image_id
        images = {}
        for name, array in item.images.items():
            np.save(tmp_path / f"{stem}_{name}.npy", np.asarray(array))
            images[name] = tmp_path / f"{stem}_{name}.npy"
        np.save(tmp_path / f"{stem}_labels.npy", np.asarray(item.objects["Nuclei"]))
        objects = {"Nuclei": tmp_path / f"{stem}_labels.npy"}
        on_disk.append(cp.ReportField(item.result, images, objects, item.metadata))
    a = cp.build_single_cell_report(fields, tmp_path / "arrays", _options())
    b = cp.build_single_cell_report(on_disk, tmp_path / "paths", _options())
    assert a.manifest["assets"] == b.manifest["assets"]


def test_hostile_text_cannot_break_out_of_the_embedded_data(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    hostile = '</script><img src=x onerror="alert(1)">&'
    evil = [
        cp.ReportField(
            f.result, f.images, f.objects, {**f.metadata, "note": hostile + str(i)}
        )
        for i, f in enumerate(fields)
    ]
    options = _options(
        title="</title><script>alert(1)</script>",
        settings={"Segmentation": hostile},
        sources=(("Source " + hostile, "https://example.org/a"),),
    )
    root = cp.build_single_cell_report(evil, tmp_path / "report", options).path
    page = (root / "index.html").read_text(encoding="utf-8")
    # the data element and the page script
    assert page.count("</script>") == DATA_AND_PAGE_SCRIPTS
    assert "<img src=x" not in page
    assert "&lt;/title&gt;" in page
    payload = _payload(root)
    assert payload["title"] == options.title
    assert payload["settings"] == [["Segmentation", hostile]]
    column = next(c for c in payload["meta_columns"] if c["name"] == "note")
    assert column["values"] == [hostile + str(i) for i in range(3)]


def test_the_page_needs_nothing_from_the_network(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    root = cp.build_single_cell_report(fields, tmp_path / "report", _options()).path
    page = (root / "index.html").read_text(encoding="utf-8")
    assert "<script src" not in page
    # The only <link> is an inline icon, so the browser does not ask for /favicon.ico.
    assert re.findall(r"<link[^>]*>", page) == ['<link rel="icon" href="data:,">']
    assert "@import" not in page
    assert not re.search(r'(?:src|href)="https?:', page)


def test_the_page_has_the_lasso_controls_and_no_hard_coded_selection(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    root = cp.build_single_cell_report(fields, tmp_path / "report", _options()).path
    page = (root / "index.html").read_text(encoding="utf-8")
    for element in (
        "move-plot",
        "selection-gallery",
        "selection-count",
        "selection-images",
        "selection-prev",
        "selection-next",
        "clear-selection",
    ):
        assert f'id="{element}"' in page, element
    # The gallery starts closed and the toggle starts off: nothing is selected.
    assert re.search(r'<section id="selection-gallery"[^>]*\shidden', page)
    assert re.search(r'<button id="move-plot"[^>]*aria-pressed="false"', page)
    assert "drag around points" in page.lower()


def test_the_page_describes_the_settings_that_were_used(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    options = _options(
        crop_size=LARGE_CROP,
        outlines=False,
        settings={"Segmentation": "threshold"},
        channels=("Actin",),
    )
    root = cp.build_single_cell_report(fields, tmp_path / "report", options).path
    payload = _payload(root)
    assert payload["crop_size"] == LARGE_CROP
    assert payload["outlines"] is False
    assert [c["name"] for c in payload["channels"]] == ["Actin"]
    assert payload["channels"][0]["color"] == "#ffffff"
    assert payload["settings"] == [["Segmentation", "threshold"]]
    assert not (root / "assets" / "outlines").exists()
    families = {(m["scope"], m["family"]) for m in payload["measurements"]}
    assert ("Nuclei", "AreaShape") in families
    assert ("Image", "Intensity") in families
    colored = [c["name"] for c in payload["meta_columns"] if c["colorable"]]
    assert colored == ["image_id", "plate", "treatment"]


def test_color_features_can_be_chosen_or_ranked(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    ranked = cp.build_single_cell_report(
        fields, tmp_path / "ranked", _options(max_color_features=RANKED)
    ).path
    names = [f["name"] for f in _payload(ranked)["features"]]
    assert len(names) == RANKED
    chosen = cp.build_single_cell_report(
        fields,
        tmp_path / "chosen",
        _options(color_features=("AreaShape_Area", "Intensity_MeanIntensity_DNA")),
    ).path
    assert [f["name"] for f in _payload(chosen)["features"]] == [
        "AreaShape_Area",
        "Intensity_MeanIntensity_DNA",
    ]
    with pytest.raises(ValueError, match="unknown color_features"):
        cp.build_single_cell_report(
            fields, tmp_path / "bad", _options(color_features=("Nope",))
        )


def test_supplied_coordinates_are_used_exactly(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    coordinates = {
        (f.result.image_id, int(i)): (float(i), float(len(f.result.image_id)))
        for f in fields
        for i in f.result.object_ids["Nuclei"]
    }
    root = cp.build_single_cell_report(
        fields,
        tmp_path / "report",
        _options(coordinates=coordinates, coordinates_label="My embedding"),
    ).path
    payload = _payload(root)
    assert payload["projection"]["method"] == "supplied"
    assert payload["projection"]["label"] == "My embedding"
    for cell, x, y in zip(
        payload["points"]["cell_id"],
        payload["points"]["x"],
        payload["points"]["y"],
        strict=True,
    ):
        image_id, _, object_id = cell.split(":")
        assert (x, y) == coordinates[(image_id, int(object_id))]
    del coordinates[("plateA_A01", 1)]
    with pytest.raises(ValueError, match="coordinates are missing for 1"):
        cp.build_single_cell_report(
            fields, tmp_path / "gap", _options(coordinates=coordinates)
        )


def test_umap_is_the_default_and_its_settings_are_on_the_page(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    root = cp.build_single_cell_report(
        fields,
        tmp_path / "report",
        _options(
            n_neighbors=TUNED_NEIGHBORS,
            min_dist=TUNED_MIN_DIST,
            n_epochs=TUNED_EPOCHS,
            seed=TUNED_SEED,
        ),
    ).path
    projection = _payload(root)["projection"]
    assert projection["method"] == "umap"
    assert projection["axes"] == ["UMAP 1", "UMAP 2"]
    assert projection["explained_variance"] is None
    assert projection["parameters"]["n_neighbors"] == TUNED_NEIGHBORS
    assert projection["parameters"]["min_dist"] == TUNED_MIN_DIST
    assert projection["parameters"]["n_epochs"] == TUNED_EPOCHS
    assert projection["parameters"]["random_state"] == TUNED_SEED
    assert projection["parameters"]["neighbors"] == "exact"
    assert projection["parameters"]["initialization"] == "PCA"
    options = json.loads((root / "manifest.json").read_text(encoding="utf-8"))[
        "options"
    ]
    assert (options["projection"], options["n_neighbors"], options["n_epochs"]) == (
        "umap",
        TUNED_NEIGHBORS,
        TUNED_EPOCHS,
    )
    assert _payload(root)["sources"][-1] == {
        "label": "UMAP",
        "url": "https://arxiv.org/abs/1802.03426",
    }
    # The default settings: 15 neighbours, 500 epochs.
    defaults = cp.build_single_cell_report(
        fields, tmp_path / "defaults", _options()
    ).path
    shown = _payload(defaults)["projection"]["parameters"]
    assert (shown["n_neighbors"], shown["n_epochs"]) == (
        DEFAULT_NEIGHBORS,
        DEFAULT_EPOCHS,
    )


def test_the_seed_changes_the_umap_layout_but_a_repeat_does_not(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    def layout(name: str, seed: int) -> bytes:
        root = cp.build_single_cell_report(
            fields, tmp_path / name, _options(seed=seed, n_epochs=60)
        ).path
        cells = pq.read_table(root / "data" / "cells.parquet")
        return (
            cells.select(["projection_1", "projection_2"])
            .to_pandas()
            .to_numpy()
            .tobytes()
        )

    assert layout("a", 1) == layout("b", 1)
    assert layout("c", 1) != layout("d", 2)


def test_a_table_with_one_varying_feature_is_refused_before_any_image_is_written(
    tmp_path: Path,
) -> None:
    ids = np.arange(1, 7)
    result = cp.MeasurementResult(
        "flat",
        {"Nuclei": {"Varies": np.arange(6.0), "Constant": np.full(6, 2.0)}},
        {"Nuclei": ids},
        [],
    )
    labels = np.zeros(SHAPE, dtype=np.int32)
    for number, (row, col) in enumerate(CENTERS, start=1):
        labels[row - 2 : row + 3, col - 2 : col + 3] = number
    field = cp.ReportField(
        result, {"DNA": np.ones(SHAPE, np.uint16)}, {"Nuclei": labels}
    )
    with pytest.raises(ValueError, match="at least two features"):
        cp.build_single_cell_report([field], tmp_path / "report", _options())
    assert list(tmp_path.iterdir()) == []
    # Supplying your own layout needs no features at all.
    coordinates = {("flat", int(i)): (float(i), float(i % 3)) for i in ids}
    built = cp.build_single_cell_report(
        [field], tmp_path / "own", _options(coordinates=coordinates)
    )
    assert built.objects == len(ids)


def test_a_failed_build_leaves_nothing_behind(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="max_site_bytes"):
        cp.build_single_cell_report(
            fields, tmp_path / "report", _options(max_site_bytes=1000)
        )
    assert list(tmp_path.iterdir()) == []


def test_an_existing_report_is_only_replaced_on_request(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    out = tmp_path / "report"
    cp.build_single_cell_report(fields, out, _options(title="first"))
    with pytest.raises(ValueError, match="refusing to replace"):
        cp.build_single_cell_report(fields, out, _options(title="second"))
    assert _payload(out)["title"] == "first"
    cp.build_single_cell_report(fields, out, _options(title="second", overwrite=True))
    assert _payload(out)["title"] == "second"


def _swap(item: cp.ReportField, **changes: Any) -> cp.ReportField:  # noqa: ANN401
    return dataclasses.replace(item, **changes)


def _volume(item: cp.ReportField) -> cp.ReportField:
    return _swap(
        item,
        images={
            "DNA": np.zeros((2, *SHAPE), dtype=np.uint16),
            "Actin": item.images["Actin"],
        },
    )


def _wrong_shape(item: cp.ReportField) -> cp.ReportField:
    return _swap(
        item, images={**item.images, "DNA": np.asarray(item.images["DNA"])[:32]}
    )


def _no_pixels(item: cp.ReportField) -> cp.ReportField:
    return _swap(item, objects={"Nuclei": np.zeros(SHAPE, dtype=np.int32)})


def _float_labels(item: cp.ReportField) -> cp.ReportField:
    return _swap(
        item, objects={"Nuclei": np.asarray(item.objects["Nuclei"]).astype(np.float64)}
    )


def _no_actin(item: cp.ReportField) -> cp.ReportField:
    return _swap(item, images={"DNA": item.images["DNA"]})


def _bad_metadata(item: cp.ReportField) -> cp.ReportField:
    return _swap(item, metadata={"list": [1, 2]})


def _reserved_metadata(item: cp.ReportField) -> cp.ReportField:
    return _swap(item, metadata={"image_id": "x"})


@pytest.mark.parametrize(
    ("breaker", "match"),
    [
        (_volume, "2D plane"),
        (_wrong_shape, "has shape"),
        (_no_pixels, "has pixels in its label image"),
        (_float_labels, "must be integers"),
        (_no_actin, "set ReportOptions.channels to choose"),
        (_bad_metadata, "must be a string, number or bool"),
        (_reserved_metadata, "reserved"),
    ],
)
def test_bad_pixels_or_metadata_are_refused(
    fields: list[cp.ReportField],
    tmp_path: Path,
    breaker: Callable[[cp.ReportField], cp.ReportField],
    match: str,
) -> None:
    broken = [breaker(fields[0]), *fields[1:]]
    with pytest.raises((ValueError, TypeError), match=match):
        cp.build_single_cell_report(broken, tmp_path / "report", _options())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"scope": "Cells"}, "not measured for image"),
        ({"scope": "Image"}, "not the Image scope"),
        ({"crop_size": 33}, "even number"),
        ({"crop_size": 8}, "even number"),
        ({"max_objects": 2}, "max_objects"),
        ({"projection": "tsne"}, "projection must be one of"),
        ({"display_percentiles": (50.0, 10.0)}, "display_percentiles"),
        ({"jpeg_quality": 0}, "jpeg_quality"),
        ({"title": "  "}, "title"),
        ({"sources": (("x", "javascript:alert(1)"),)}, "http"),
        ({"channels": ("DNA", "DNA")}, "must not repeat"),
    ],
)
def test_bad_options_are_refused(
    fields: list[cp.ReportField], tmp_path: Path, changes: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        cp.build_single_cell_report(fields, tmp_path / "report", _options(**changes))


def test_inputs_that_cannot_make_a_report_are_refused(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="at least one image"):
        cp.build_single_cell_report([], tmp_path / "a", _options())
    with pytest.raises(ValueError, match="appears more than once"):
        cp.build_single_cell_report([fields[0], fields[0]], tmp_path / "b", _options())
    with pytest.raises(ValueError, match="need at least 3 objects"):
        cp.build_single_cell_report(
            [_swap(fields[0], result=fields[0].result.select_scopes(["Nuclei"]))][:0]
            or [_one_object(fields[0])],
            tmp_path / "c",
            _options(),
        )


def _one_object(item: cp.ReportField) -> cp.ReportField:
    result = item.result
    features: dict[str, dict[str, float | int | np.ndarray]] = {
        "Nuclei": {k: np.asarray(v)[:1] for k, v in result.features["Nuclei"].items()}
    }
    kept = cp.MeasurementResult(
        result.image_id,
        features,
        {"Nuclei": result.object_ids["Nuclei"][:1]},
        [],
    )
    return _swap(item, result=kept)


def test_the_page_script_has_no_syntax_errors() -> None:
    """A syntax error silently blanks the whole page, so parse the script."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = Path(cp.__file__).parent / "_report_web" / "app.js"
    done = subprocess.run(
        [node, "--check", str(script)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_decoding_a_crop_gives_a_valid_grayscale_jpeg(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    root = cp.build_single_cell_report(fields, tmp_path / "report", _options()).path
    jpeg = next((root / "assets" / "crops").rglob("*.jpg")).read_bytes()
    assert jpeg[:2] == b"\xff\xd8"
    with Image.open(io.BytesIO(jpeg)) as image:
        image.load()
        assert image.format == "JPEG"


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples" / "single-cell-report"


def _load_example_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "example_build_report", EXAMPLES / "build_report.py"
    )
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_csv_example_builds_a_report_from_files(
    fields: list[cp.ReportField], tmp_path: Path
) -> None:
    lines = ["image_id,labels,image:DNA,image:Actin,meta:treatment,meta:well"]
    for item in fields:
        stem = item.result.image_id
        for name, array in item.images.items():
            np.save(tmp_path / f"{stem}_{name}.npy", np.asarray(array))
        np.save(tmp_path / f"{stem}_labels.npy", np.asarray(item.objects["Nuclei"]))
        lines.append(
            f"{stem},{stem}_labels.npy,{stem}_DNA.npy,{stem}_Actin.npy,"
            f"{item.metadata['treatment']},{stem[-3:]}"
        )
    (tmp_path / "samples.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    builder = _load_example_builder()
    out = tmp_path / "report"
    status = builder.main(
        [
            str(tmp_path / "samples.csv"),
            "--output",
            str(out),
            "--title",
            "From a table",
            "--crop-size",
            "32",
            "--setting",
            "Segmentation=hand drawn",
        ]
    )
    assert status == 0
    payload = _payload(out)
    assert payload["summary"]["displayed"] == OBJECTS
    assert payload["title"] == "From a table"
    assert ["Segmentation", "hand drawn"] in payload["settings"]
    assert ["Measurements", "cp-anywhere " + ", ".join(FAMILIES)] in payload["settings"]
    assert {"treatment", "well"} <= {c["name"] for c in payload["meta_columns"]}
    # A bad table is a clear failure, not a traceback.
    (tmp_path / "bad.csv").write_text("name\nx\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="missing column"):
        builder.main([str(tmp_path / "bad.csv"), "--output", str(tmp_path / "x")])


def test_the_pages_template_is_pinned_and_publishes_only_from_main() -> None:
    yaml = pytest.importorskip("yaml")
    text = (EXAMPLES / "pages.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    uses = re.findall(r"uses:\s*(\S+)", text)
    assert uses
    for reference in uses:
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", reference), reference
    guard = "github.ref == 'refs/heads/main'"
    upload = next(
        step
        for step in workflow["jobs"]["build"]["steps"]
        if "upload-pages-artifact" in step.get("uses", "")
    )
    assert guard in upload["if"]
    assert "pull_request" in upload["if"]
    deploy = workflow["jobs"]["deploy"]
    assert guard in deploy["if"]
    assert deploy["permissions"] == {"pages": "write", "id-token": "write"}
    assert workflow["permissions"] == {"contents": "read"}


def test_label_ids_with_no_pixels_are_left_out_and_counted(tmp_path: Path) -> None:
    """``measure`` reports every id up to the maximum, so gaps give empty rows."""
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[5:12, 5:12] = 1
    labels[20:28, 5:13] = 2
    labels[10:20, 25:35] = 5  # ids 3 and 4 never occur
    labels[30:38, 30:38] = 7  # id 6 never occurs
    images = {
        "DNA": np.random.default_rng(0).integers(1, 5000, (40, 40)).astype(np.uint16)
    }
    result = cp.measure(
        images,
        {"Nuclei": labels},
        image_id="gap",
        families=["object_intensity", "object_size_shape"],
    )
    assert result.object_ids["Nuclei"].tolist() == [1, 2, 3, 4, 5, 6, 7]
    root = cp.build_single_cell_report(
        [cp.ReportField(result, images, {"Nuclei": labels})],
        tmp_path / "report",
        _options(),
    ).path
    payload = _payload(root)
    assert sorted(payload["points"]["object_id"]) == [1, 2, 5, 7]
    assert payload["summary"]["displayed"] == len((1, 2, 5, 7))
    assert payload["summary"]["population"] == len((1, 2, 5, 7))
    assert payload["summary"]["empty_ids"] == len((3, 4, 6))
    cells = pq.read_table(root / "data" / "cells.parquet")
    assert sorted(cells.column("object_id").to_pylist()) == [1, 2, 5, 7]
