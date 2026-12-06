"""Reading pixel size and channel labels from OME metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cp_anywhere import ome

LEVELS = 4
BASE_UM = 0.344

# The real S-BIAD1323 DAPI field's `.zattrs` for the image group, trimmed.
BIOFORMATS2RAW_IMAGE_ATTRS = {
    "multiscales": [
        {
            "axes": [
                {"name": "t", "type": "time"},
                {"name": "c", "type": "channel"},
                {"name": "z", "type": "space"},
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ],
            "name": "DAPI",
            "datasets": [
                {
                    "path": str(level),
                    "coordinateTransformations": [
                        {
                            "type": "scale",
                            "scale": [
                                1.0,
                                1.0,
                                1.0,
                                BASE_UM * 2**level,
                                BASE_UM * 2**level,
                            ],
                        }
                    ],
                }
                for level in range(LEVELS)
            ],
            "version": "0.4",
        }
    ],
    "omero": {
        "channels": [
            {
                "label": "DAPI",
                "window": {"min": 127.0, "max": 9046.0, "start": 127.0, "end": 9046.0},
            }
        ]
    },
}


def test_reads_pixel_size_per_pyramid_level() -> None:
    meta = ome.from_ome_zarr_attrs(BIOFORMATS2RAW_IMAGE_ATTRS)

    assert meta.levels == LEVELS
    assert meta.pixel_size_um(0) == pytest.approx(0.344)
    assert meta.pixel_size_um(3) == pytest.approx(2.752)
    assert meta.name == "DAPI"


def test_reads_channel_labels_and_windows() -> None:
    meta = ome.from_ome_zarr_attrs(BIOFORMATS2RAW_IMAGE_ATTRS)

    assert meta.channel_labels == ("DAPI",)
    assert meta.channel_windows == ((127.0, 9046.0),)
    assert meta.nuclei_channel() == "DAPI"


def test_ome_zarr_0_5_keeps_the_same_fields_under_an_ome_key() -> None:
    attrs = {"ome": BIOFORMATS2RAW_IMAGE_ATTRS | {"version": "0.5"}}

    assert ome.from_ome_zarr_attrs(attrs).pixel_size_um(1) == pytest.approx(0.688)


def test_multiscale_level_scale_multiplies_the_dataset_scale() -> None:
    attrs = json.loads(json.dumps(BIOFORMATS2RAW_IMAGE_ATTRS))
    attrs["multiscales"][0]["coordinateTransformations"] = [
        {"type": "scale", "scale": [1, 1, 1, 2.0, 2.0]}
    ]

    assert ome.from_ome_zarr_attrs(attrs).pixel_size_um(0) == pytest.approx(0.688)


@pytest.mark.parametrize(
    ("unit", "factor"),
    [("nanometer", 1e-3), ("micrometer", 1.0), ("um", 1.0), ("millimeter", 1e3)],
)
def test_units_are_converted_to_micrometers(unit: str, factor: float) -> None:
    attrs = json.loads(json.dumps(BIOFORMATS2RAW_IMAGE_ATTRS))
    for axis in attrs["multiscales"][0]["axes"]:
        if axis["name"] in ("y", "x"):
            axis["unit"] = unit

    assert ome.from_ome_zarr_attrs(attrs).pixel_size_um(0) == pytest.approx(
        BASE_UM * factor
    )


def test_unknown_unit_is_an_error_not_a_guess() -> None:
    attrs = json.loads(json.dumps(BIOFORMATS2RAW_IMAGE_ATTRS))
    attrs["multiscales"][0]["axes"][3]["unit"] = "parsec"

    with pytest.raises(ValueError, match="parsec"):
        ome.from_ome_zarr_attrs(attrs)


def test_missing_unit_gives_no_pixel_size_and_says_why() -> None:
    attrs = json.loads(json.dumps(BIOFORMATS2RAW_IMAGE_ATTRS))
    del attrs["multiscales"][0]["axes"][3]["unit"]
    meta = ome.from_ome_zarr_attrs(attrs)

    with pytest.raises(ValueError, match="no unit"):
        meta.pixel_size_um(0)


def test_anisotropic_pixels_are_rejected() -> None:
    attrs = json.loads(json.dumps(BIOFORMATS2RAW_IMAGE_ATTRS))
    attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"][
        -1
    ] = 0.5

    with pytest.raises(ValueError, match="anisotropic"):
        ome.from_ome_zarr_attrs(attrs)


def test_level_out_of_range_is_an_error() -> None:
    meta = ome.from_ome_zarr_attrs(BIOFORMATS2RAW_IMAGE_ATTRS)

    with pytest.raises(IndexError, match="level"):
        meta.pixel_size_um(LEVELS)


def test_no_multiscales_is_an_error() -> None:
    with pytest.raises(ValueError, match="multiscales"):
        ome.from_ome_zarr_attrs({"omero": {}})


def test_nuclei_channel_is_none_when_ambiguous_or_absent() -> None:
    both = ome.ImageMetadata(
        pixel_sizes_um=(0.5,), channel_labels=("DAPI", "Hoechst"), channel_windows=()
    )
    none = ome.ImageMetadata(
        pixel_sizes_um=(0.5,), channel_labels=("GFP", "mCherry"), channel_windows=()
    )

    assert both.nuclei_channel() is None
    assert none.nuclei_channel() is None


def test_reads_a_bioformats2raw_directory(tmp_path: Path) -> None:
    root = tmp_path / "field.ome.zarr"
    (root / "0").mkdir(parents=True)
    (root / ".zattrs").write_text('{"bioformats2raw.layout": 3}')
    (root / "0" / ".zattrs").write_text(json.dumps(BIOFORMATS2RAW_IMAGE_ATTRS))

    meta = ome.read_ome_zarr_metadata(root)

    assert meta.pixel_size_um(2) == pytest.approx(1.376)


def test_reads_a_plain_ome_zarr_directory_and_a_file_url(tmp_path: Path) -> None:
    root = tmp_path / "plain.ome.zarr"
    root.mkdir()
    (root / ".zattrs").write_text(json.dumps(BIOFORMATS2RAW_IMAGE_ATTRS))

    assert ome.read_ome_zarr_metadata(root).levels == LEVELS
    assert ome.read_ome_zarr_metadata(root.as_uri()).levels == LEVELS


def test_zarr_v3_reads_zarr_json(tmp_path: Path) -> None:
    root = tmp_path / "v3.ome.zarr"
    root.mkdir()
    (root / "zarr.json").write_text(
        json.dumps(
            {"zarr_format": 3, "attributes": {"ome": BIOFORMATS2RAW_IMAGE_ATTRS}}
        )
    )

    assert ome.read_ome_zarr_metadata(root).pixel_size_um(0) == pytest.approx(0.344)


def test_missing_metadata_names_what_was_tried(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"\.zattrs"):
        ome.read_ome_zarr_metadata(tmp_path)


OME_XML = """<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="field">
    <Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16"
            SizeX="64" SizeY="64" SizeZ="1" SizeC="2" SizeT="1"
            PhysicalSizeX="0.65" PhysicalSizeY="0.65" PhysicalSizeXUnit="µm"
            PhysicalSizeYUnit="µm">
      <Channel ID="Channel:0:0" Name="Hoechst"/>
      <Channel ID="Channel:0:1" Name="Phalloidin"/>
    </Pixels>
  </Image>
</OME>
"""


def test_reads_ome_xml_pixel_size_and_channels() -> None:
    meta = ome.from_ome_xml(OME_XML)

    assert meta.levels == 1
    assert meta.pixel_size_um(0) == pytest.approx(0.65)
    assert meta.channel_labels == ("Hoechst", "Phalloidin")
    assert meta.nuclei_channel() == "Hoechst"
    assert meta.name == "field"


def test_ome_xml_defaults_to_micrometers_when_the_unit_is_omitted() -> None:
    meta = ome.from_ome_xml(OME_XML.replace(' PhysicalSizeXUnit="µm"', ""))

    assert meta.pixel_size_um(0) == pytest.approx(0.65)


def test_ome_xml_without_physical_size_has_no_pixel_size() -> None:
    xml = OME_XML.replace(' PhysicalSizeX="0.65" PhysicalSizeY="0.65"', "")

    with pytest.raises(ValueError, match="PhysicalSize"):
        ome.from_ome_xml(xml).pixel_size_um(0)


def test_ome_xml_refuses_entity_declarations() -> None:
    hostile = OME_XML.replace("<OME", '<!DOCTYPE x [<!ENTITY a "b">]><OME', 1)

    with pytest.raises(ValueError, match="DOCTYPE"):
        ome.from_ome_xml(hostile)
