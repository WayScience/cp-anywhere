"""Round trips of CellProfiler-written Identify settings for AutoSegment."""

from pathlib import Path

import pytest

from cp_anywhere._autosegment_cppipe import load_seed, write_cppipe
from cp_anywhere.cppipe import CppipeError

_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "cppipe"
_PAIR = _FIXTURES / "secondary" / "identify_secondary_objects_propagation.cppipe"
_OTSU_SLOT_COUNT = 2


def test_seed_keeps_policy_and_accepts_custom_names(tmp_path: Path) -> None:
    text = (
        _PAIR.read_text()
        .replace("Nuclei", "Seeds")
        .replace("Cells", "Regions")
        .replace("image:DNA", "image:DAPI")
        .replace("image:Stain", "image:Membrane")
    )
    text = text.replace(
        "Lower and upper bounds on threshold:0.0,1.0",
        "Lower and upper bounds on threshold:0.03,0.85",
        1,
    )
    path = tmp_path / "seed.cppipe"
    path.write_text(text)
    seed = load_seed(path)

    assert (seed.nuclei_image, seed.cells_image) == ("DAPI", "Membrane")
    assert seed.primary["exclude_border_objects"] is True
    assert seed.primary["exclude_size"] is False
    assert (seed.primary["min_diameter"], seed.primary["max_diameter"]) == (10, 40)
    assert seed.primary["low_resolution_maxima"] is True
    assert seed.primary["threshold_range"] == (0.03, 0.85)
    assert seed.secondary["discard_edge"] is False
    assert seed.secondary["fill_holes"] is True
    assert seed.secondary["method"] == "propagation"
    output = tmp_path / "noop.cppipe"
    write_cppipe(output, seed, seed.primary, seed.secondary)
    assert output.read_bytes() == path.read_bytes()


def test_write_updates_only_active_threshold_slot_and_keeps_other_modules(
    tmp_path: Path,
) -> None:
    text = _PAIR.read_text().replace("ModuleCount:2", "ModuleCount:3")
    text = text.replace("Threshold strategy:Global", "Threshold strategy:Adaptive", 1)
    text = text.replace(
        "Thresholding method:Minimum Cross-Entropy", "Thresholding method:Otsu", 1
    )
    other = (
        "\n\nAPlugin:[module_num:3|variable_revision_number:72|enabled:True]\n"
        "    Setting with punctuation:keep:everything|here\n"
    )
    path = tmp_path / "seed.cppipe"
    path.write_bytes((text.rstrip("\n") + other).replace("\n", "\r\n").encode())
    seed = load_seed(str(path))
    assert seed.primary["threshold"] == "li"
    output = tmp_path / "selected.cppipe"
    write_cppipe(
        output,
        seed,
        {
            "threshold": "robust_background",
            "log_transform": True,
            "threshold_correction_factor": 1.28,
        },
        {
            "method": "watershed_gradient",
            "threshold": "otsu_three_class",
            "assign_middle_to_foreground": False,
        },
    )
    result = output.read_bytes()
    assert result.endswith(other.replace("\n", "\r\n").encode())
    assert result.count(b"Thresholding method:Otsu\r\n") == _OTSU_SLOT_COUNT
    assert (
        b"Thresholding method:Robust Background\r\n\r\nIdentifySecondaryObjects:"
        in result
    )
    assert b"Thresholding method:Minimum Cross-Entropy\r\n\r\nAPlugin:" in result
    parsed = load_seed(output)
    assert parsed.primary == {
        **seed.primary,
        "threshold": "robust_background",
        "log_transform": True,
        "threshold_correction_factor": 1.28,
    }
    assert parsed.secondary == {
        **seed.secondary,
        "method": "watershed_gradient",
        "threshold": "otsu_three_class",
        "assign_middle_to_foreground": False,
    }


def test_linked_tertiary_module_supplies_shrink_policy(tmp_path: Path) -> None:
    source = _FIXTURES / "tertiary" / "shrink.cppipe"
    seed = load_seed(source)
    assert seed.shrink_primary
    output = tmp_path / "copied.cppipe"
    write_cppipe(output, seed, {}, {})
    assert output.read_bytes() == source.read_bytes()


def test_disabled_identify_module_is_preserved_but_not_counted(tmp_path: Path) -> None:
    text = _PAIR.read_text().replace("ModuleCount:2", "ModuleCount:3")
    disabled = (
        "\n\nIdentifyPrimaryObjects:"
        "[module_num:3|variable_revision_number:14|enabled:False]\n"
        "    Unrelated setting:untouched\n"
    )
    source = tmp_path / "disabled.cppipe"
    source.write_text(text.rstrip("\n") + disabled)
    output = tmp_path / "selected.cppipe"
    seed = load_seed(source)
    write_cppipe(output, seed, {"threshold": 0.4}, {})
    assert output.read_text().endswith(disabled)
    source.write_text(source.read_text().replace("enabled:False", "enabled:True"))
    with pytest.raises(CppipeError, match="exactly one enabled"):
        load_seed(source)


def test_distance_n_preserves_dormant_threshold_for_method_switch(
    tmp_path: Path,
) -> None:
    source = tmp_path / "distance.cppipe"
    source.write_text(
        _PAIR.read_text().replace("objects:Propagation", "objects:Distance - N")
    )
    seed = load_seed(source)
    assert seed.secondary["method"] == "distance_n"
    assert seed.secondary["threshold"] == "li"
    assert seed.secondary["distance_to_dilate"] == 10  # noqa: PLR2004
    output = tmp_path / "switched.cppipe"
    write_cppipe(output, seed, {}, {"method": "propagation"})
    assert load_seed(output).secondary == {**seed.secondary, "method": "propagation"}


def test_dormant_measurement_prevents_distance_n_method_switch(tmp_path: Path) -> None:
    primary, secondary = _PAIR.read_text().split("\nIdentifySecondaryObjects:")
    secondary = secondary.replace("objects:Propagation", "objects:Distance - N")
    secondary = secondary.replace(
        "Thresholding method:Minimum Cross-Entropy",
        "Thresholding method:Measurement",
        1,
    )
    source = tmp_path / "seed.cppipe"
    source.write_text(primary + "\nIdentifySecondaryObjects:" + secondary)
    seed = load_seed(source)
    assert seed.secondary["method"] == "distance_n"
    assert "threshold" not in seed.secondary
    output = tmp_path / "selected.cppipe"
    with pytest.raises(CppipeError, match="Measurement thresholding"):
        write_cppipe(output, seed, {}, {"method": "propagation"})
    assert not output.exists()
    write_cppipe(output, seed, {}, seed.secondary)
    assert output.read_bytes() == source.read_bytes()


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("input objects:Nuclei", "input objects:Other", "must follow and consume"),
        ("advanced settings?:Yes", "advanced settings?:No", "basic mode"),
        ("objects:Propagation", "objects:Distance - B", "Distance - B"),
        ("Threshold setting version:12", "Threshold setting version:11", "version"),
        ("Two classes", "Four classes", "Otsu classes"),
        ("Minimum Cross-Entropy", "Sauvola", "global threshold method"),
        ("variable_revision_number:15", "variable_revision_number:14", "revision"),
        ("(Min,Max):10,40", "(Min,Max):0,40", "size_range"),
    ],
)
def test_load_rejects_unsupported_variants(
    tmp_path: Path, old: str, new: str, error: str
) -> None:
    source = tmp_path / "unsupported.cppipe"
    source.write_text(_PAIR.read_text().replace(old, new, 1))
    with pytest.raises(CppipeError, match=error):
        load_seed(source)


@pytest.mark.parametrize(
    ("primary", "secondary", "error"),
    [
        ({"min_diameter": 10.4}, {}, "size_range"),
        ({}, {"distance_to_dilate": 5.4}, "distance_to_dilate"),
        ({"threshold": "otsu_integer"}, {}, "global threshold method"),
        (
            {"threshold_scope": "adaptive", "threshold": 0.4},
            {},
            "adaptive threshold method",
        ),
        ({"intensity_scale": "percentile"}, {}, "settings cannot be exported"),
    ],
)
def test_write_rejects_unrepresentable_settings(
    tmp_path: Path, primary: dict[str, object], secondary: dict[str, object], error: str
) -> None:
    output = tmp_path / "unsupported.cppipe"
    seed = load_seed(_PAIR)
    with pytest.raises(CppipeError, match=error):
        write_cppipe(output, seed, primary, secondary)
    assert not output.exists()
