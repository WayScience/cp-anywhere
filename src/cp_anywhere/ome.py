"""Pixel size and channel labels from OME metadata.

Object size in pixels depends on how finely the image was sampled, but object
size in micrometers does not. These readers turn OME-Zarr and OME-XML
metadata into a pixel size in micrometers, so one size can drive every
pyramid level (see :class:`cp_anywhere.SizeConfig`).

They read metadata only, never pixels, and use only the standard library.
A missing unit, an unknown unit, or pixels that are not square raise
``ValueError`` instead of guessing.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

_UM_PER_UNIT = {
    "angstrom": 1e-4,
    "nanometer": 1e-3,
    "nm": 1e-3,
    "micrometer": 1.0,
    "micron": 1.0,
    "um": 1.0,
    "µm": 1.0,
    "\u03bcm": 1.0,
    "millimeter": 1e3,
    "mm": 1e3,
    "centimeter": 1e4,
    "cm": 1e4,
    "meter": 1e6,
    "m": 1e6,
}
_NUCLEAR_STAINS = re.compile(r"dapi|hoechst|draq5|nucle|^dna$", re.IGNORECASE)
_ANISOTROPY_TOLERANCE = 1e-6
_URL_TIMEOUT_SECONDS = 30
_MAX_METADATA_BYTES = 16_000_000
_NO_SIZE = "this level has no pixel size: "


@dataclass(frozen=True)
class ImageMetadata:
    """What the metadata says about one image, in micrometers."""

    pixel_sizes_um: tuple[float | None, ...]
    """Micrometers per pixel for each pyramid level, finest first. ``None``
    where the metadata gave no usable size (see ``size_problems``)."""

    channel_labels: tuple[str, ...] = ()
    channel_windows: tuple[tuple[float, float] | None, ...] = ()
    """Display ``(min, max)`` per channel, when the file records one."""

    name: str | None = None
    size_problems: tuple[str, ...] = ()
    """Why a level has no pixel size, one entry per such level."""

    @property
    def levels(self) -> int:
        return len(self.pixel_sizes_um)

    def pixel_size_um(self, level: int = 0) -> float:
        """Micrometers per pixel at ``level``."""
        if not 0 <= level < self.levels:
            raise IndexError(f"level {level} is outside 0..{self.levels - 1}")
        size = self.pixel_sizes_um[level]
        if size is None:
            reason = self.size_problems[level] if self.size_problems else "unknown"
            raise ValueError(f"{_NO_SIZE}{reason}")
        return size

    def nuclei_channel(self) -> str | None:
        """The one channel whose label looks like a nuclear stain (DAPI,
        Hoechst, DRAQ5, ...), or ``None`` when none or several match."""
        matches = [
            label for label in self.channel_labels if _NUCLEAR_STAINS.search(label)
        ]
        return matches[0] if len(matches) == 1 else None


def _to_um(unit: str, where: str) -> float:
    try:
        return _UM_PER_UNIT[unit.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown length unit {unit!r} on {where}") from None


def _axis_units(axes: list[Mapping[str, Any]]) -> dict[str, str | None]:
    return {str(axis["name"]).lower(): axis.get("unit") for axis in axes}


def _scales(transforms: list[Mapping[str, Any]] | None, ndim: int) -> list[float]:
    scale = [1.0] * ndim
    for transform in transforms or ():
        if transform.get("type") == "scale":
            values = transform["scale"]
            if len(values) != ndim:
                raise ValueError("a scale transform does not match the axes")
            scale = [a * float(b) for a, b in zip(scale, values, strict=True)]
    return scale


def _level_size(
    axes: list[Mapping[str, Any]],
    dataset: Mapping[str, Any],
    multiscale_transforms: list[Mapping[str, Any]] | None,
) -> tuple[float | None, str]:
    names = [str(axis["name"]).lower() for axis in axes]
    scale = [
        a * b
        for a, b in zip(
            _scales(dataset.get("coordinateTransformations"), len(axes)),
            _scales(multiscale_transforms, len(axes)),
            strict=True,
        )
    ]
    units = _axis_units(axes)
    values = []
    for name in ("y", "x"):
        if name not in names:
            return None, f"no {name!r} axis"
        unit = units[name]
        if not unit:
            return None, f"axis {name!r} has no unit"
        values.append(scale[names.index(name)] * _to_um(unit, f"axis {name!r}"))
    y_um, x_um = values
    if abs(y_um - x_um) > _ANISOTROPY_TOLERANCE * max(abs(y_um), abs(x_um)):
        raise ValueError(
            f"anisotropic pixels ({y_um} x {x_um} um): object size in pixels "
            "is not one number"
        )
    return x_um, ""


def from_ome_zarr_attrs(attrs: Mapping[str, Any]) -> ImageMetadata:
    """Metadata from an OME-Zarr image group's attributes.

    Accepts v0.4 (``multiscales`` at the top of ``.zattrs``) and v0.5 (the
    same keys under ``ome`` in ``zarr.json``).
    """
    root = attrs.get("ome", attrs)
    multiscales = root.get("multiscales")
    if not multiscales:
        raise ValueError("no multiscales found: not an OME-Zarr image group")
    multiscale = multiscales[0]
    axes = list(multiscale["axes"])
    sizes: list[float | None] = []
    problems: list[str] = []
    for dataset in multiscale["datasets"]:
        size, problem = _level_size(
            axes, dataset, multiscale.get("coordinateTransformations")
        )
        sizes.append(size)
        problems.append(problem)
    channels = (root.get("omero") or {}).get("channels") or []
    labels = tuple(str(channel.get("label", "")) for channel in channels)
    windows: list[tuple[float, float] | None] = []
    for channel in channels:
        window = channel.get("window")
        windows.append(
            (float(window["min"]), float(window["max"]))
            if window and "min" in window and "max" in window
            else None
        )
    return ImageMetadata(
        pixel_sizes_um=tuple(sizes),
        channel_labels=labels,
        channel_windows=tuple(windows),
        name=multiscale.get("name"),
        size_problems=tuple(problems),
    )


def _read_text(base: str, name: str) -> str | None:
    """Read ``name`` under a directory or URL; ``None`` if it is absent."""
    if "://" in base:
        url = base.rstrip("/") + "/" + name
        try:
            with urllib.request.urlopen(url, timeout=_URL_TIMEOUT_SECONDS) as reply:
                return reply.read(_MAX_METADATA_BYTES).decode("utf-8")
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                return None
            raise
        except urllib.error.URLError as error:
            if isinstance(error.reason, FileNotFoundError):
                return None
            raise
    path = Path(base) / name
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _attrs_at(base: str) -> dict[str, Any] | None:
    v3 = _read_text(base, "zarr.json")
    if v3 is not None:
        return dict(json.loads(v3).get("attributes", {}))
    v2 = _read_text(base, ".zattrs")
    return None if v2 is None else dict(json.loads(v2))


def read_ome_zarr_metadata(source: str | Path) -> ImageMetadata:
    """Read OME-Zarr metadata from a directory or an ``http(s)``/``file`` URL.

    A ``bioformats2raw`` root (what Bio-Formats writes) holds its images in
    numbered groups; the first one is read. Pixels are never fetched.
    """
    base = source.as_uri() if isinstance(source, Path) else str(source)
    if "://" not in base:
        base = str(Path(base))
    attrs = _attrs_at(base)
    if attrs is None:
        raise FileNotFoundError(f"no zarr.json or .zattrs found at {base}")
    if "bioformats2raw.layout" in attrs:
        inner = base.rstrip("/") + "/0" if "://" in base else str(Path(base) / "0")
        attrs = _attrs_at(inner)
        if attrs is None:
            raise FileNotFoundError(f"no zarr.json or .zattrs found at {inner}")
    return from_ome_zarr_attrs(attrs)


def from_ome_xml(xml: str, image_index: int = 0) -> ImageMetadata:
    """Metadata from an OME-XML string (OME-TIFF's ``ImageDescription``).

    There is one level: OME-XML describes one resolution per image.
    ``PhysicalSizeX``/``Y`` default to micrometers when no unit is given,
    as the OME schema says.
    """
    if re.search(r"<!(DOCTYPE|ENTITY)", xml, re.IGNORECASE):
        raise ValueError("refusing OME-XML with a DOCTYPE or ENTITY declaration")
    # A DOCTYPE was refused above, so there are no entities to expand.
    root = ET.fromstring(xml)
    images = [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == "Image"]
    if not images:
        raise ValueError("no Image element in the OME-XML")
    image = images[image_index]
    pixels = next(e for e in image if e.tag.rsplit("}", 1)[-1] == "Pixels")
    channels = tuple(
        e.get("Name", "") for e in pixels if e.tag.rsplit("}", 1)[-1] == "Channel"
    )
    size: float | None = None
    problem = ""
    sizes = []
    for axis in ("X", "Y"):
        raw = pixels.get(f"PhysicalSize{axis}")
        if raw is None:
            problem = f"no PhysicalSize{axis} in the OME-XML"
            break
        unit = pixels.get(f"PhysicalSize{axis}Unit", "µm")
        sizes.append(float(raw) * _to_um(unit, f"PhysicalSize{axis}Unit"))
    if not problem:
        x_um, y_um = sizes
        if abs(x_um - y_um) > _ANISOTROPY_TOLERANCE * max(abs(x_um), abs(y_um)):
            raise ValueError(
                f"anisotropic pixels ({y_um} x {x_um} um): object size in pixels "
                "is not one number"
            )
        size = x_um
    return ImageMetadata(
        pixel_sizes_um=(size,),
        channel_labels=channels,
        name=image.get("Name"),
        size_problems=(problem,),
    )
