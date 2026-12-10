"""Build a small, pinned BBBC006 focus-series subset for image-quality checks.

BBBC006 (human U2OS, Hoechst 33342 nuclei and phalloidin, CC0) is one 384-well
plate imaged at 2 sites per well. Each site was imaged as a 34-plane z-stack at
2 um steps (66 um in total). The stack is split over 34 archives, one per plane
(``BBBC006_v1_images_z_00.zip`` .. ``_33.zip``, about 0.8 GB each, 28.6 GB in
all). Every archive holds all 768 sites, 2 channels each (``w1`` Hoechst,
``w2`` phalloidin).

Downloading even two archives would give a two-plane series, so this adapter
reads only the wanted members of each archive with HTTP Range requests (the
server supports them) and never stores the archives. The default subset is 4
wells x 2 sites x 34 planes x 2 channels = 544 TIFFs, about 0.3 GB.

Pins. A whole-archive SHA-256 would need all 28.6 GB, so the 34 image archives are
pinned by size and ETag (``Z_ARCHIVES``), and every downloaded member is pinned
by SHA-256 in ``bbbc006_pins.json`` (next to this file). The small files
(``ARCHIVES``) are pinned by SHA-256. Pass ``--write-pins`` once to create or
refresh the member pins; later runs refuse any member that differs.

Annotations. ``BBBC006_v1_labels.zip`` holds one 8-bit label PNG per site,
made by CellProfiler IdentifyPrimaryObjects (Otsu) on a single plane. It is an
algorithm output, not a human label. Object count matches the published
nucleus count at archive z_16 for 758 of 768 sites (9 label images are blank),
so ``ref_nuclei`` is written only for the z_16 fields. The
``BBBC006_v1_counts.csv`` counts are the counts at archive z_18 (100 percent
match), not z_16: the page says z=16.
Label ids are spread over 1..255, not consecutive, so they are renumbered.

    uv run --no-sync python build_bbbc006.py --out ~/.cache/cp-anywhere/bbbc006

The out folder holds ``archives/`` (small files and cached members),
``bbbc006/<field_id>.npz`` and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BASE = "https://data.broadinstitute.org/bbbc/BBBC006"
HERE = Path(__file__).resolve().parent
PINS = HERE / "bbbc006_pins.json"
TIMEOUT = 60
RETRIES = 5
ARCHIVES = {
    "bbbc006": {
        "BBBC006_v1_labels.zip": (
            f"{BASE}/BBBC006_v1_labels.zip",
            "2d3ec4e5a3ec0bb94820c9bcd6f102821862f526df2552ff9065a75b1c5e33ac",
        ),
        "BBBC006_v1_counts.csv": (
            f"{BASE}/BBBC006_v1_counts.csv",
            "7fdc4b496cb6558e266d9f1bbc99cda3568d3fc2856c102a98fae315baf89d88",
        ),
        "BBBC006_results_bray.csv": (
            f"{BASE}/BBBC006_results_bray.csv",
            "95dc13b0645d45148ae0c66a3ebae52a76f570b8e96219fdc077c3fa4a6a1590",
        ),
    }
}
# z index -> (bytes, ETag) of BBBC006_v1_images_z_<zz>.zip, read with HEAD.
Z_ARCHIVES = {
    0: (836753429, '"31dfd815-4c091a00a3092"'),
    1: (838947564, '"320152ec-4c091ac802b5d"'),
    2: (841062093, '"322196cd-4c091ba2935e9"'),
    3: (842991110, '"323f0606-4c091c6ff834a"'),
    4: (844667574, '"32589ab6-4c091d412a4cf"'),
    5: (846121809, '"326ecb51-4c091e1602534"'),
    6: (847288707, '"32809983-4c091ee5d156e"'),
    7: (848106623, '"328d147f-4c091fc0ac631"'),
    8: (848535044, '"32939e04-4c0920a939b53"'),
    9: (848600109, '"32949c2d-4c0921895a419"'),
    10: (848232548, '"328f0064-4c092200126ed"'),
    11: (847505406, '"3283e7fe-4c0922f24f04a"'),
    12: (846402917, '"32731565-4c0923e5b2fcb"'),
    13: (845002067, '"325db553-4c0924e255ff7"'),
    14: (843305254, '"3243d126-4c0925f966dbb"'),
    15: (841216608, '"3223f260-4c0926f9c7548"'),
    16: (838730060, '"31fe014c-4c0927fd75263"'),
    17: (836036880, '"31d4e910-4c0928ead520e"'),
    18: (833257303, '"31aa7f57-4c0929e198f67"'),
    19: (830604933, '"31820685-4c092ac48bb03"'),
    20: (828833528, '"3166fef8-4c092ba8656a5"'),
    21: (828467904, '"31616ac0-4c092c907d483"'),
    22: (829393431, '"316f8a17-4c092d9137ffd"'),
    23: (831105881, '"3189ab59-4c092e7eb1a2d"'),
    24: (833064158, '"31a78cde-4c092f7c611ed"'),
    25: (835160956, '"31c78b7c-4c09305a2537f"'),
    26: (837318734, '"31e8784e-4c09314da5d47"'),
    27: (839283258, '"3206723a-4c09323d59cb0"'),
    28: (840993460, '"32208ab4-4c093323ecc33"'),
    29: (842387870, '"3235d19e-4c0933ff2c276"'),
    30: (843407825, '"324561d1-4c09351380ce7"'),
    31: (844085054, '"324fb73e-4c0936300d173"'),
    32: (844397050, '"325479fa-4c0937597755c"'),
    33: (844352967, '"3253cdc7-4c09386f35192"'),
}
Z_PLANES = tuple(range(34))
REFERENCE_Z = 16  # the page's "optimal focal plane" and the plane of the labels
COUNTS_Z = 18  # the plane that BBBC006_v1_counts.csv really describes
Z_STEP_UM = 2.0
WELLS = ("c22", "k01", "l21", "o17")  # see select_wells
SITES = (1, 2)
MEMBER = re.compile(r".*_([a-p]\d\d)_s([12])_w([12])([0-9a-f-]{36})\.tif$")
LICENSE = (
    "CC0 1.0 (Anne Carpenter waived all copyright; the BBBC page links the CC0 deed)"
)
SOURCE = "https://bbbc.broadinstitute.org/BBBC006"
CITATION = (
    "Ljosa V, Sokolnicki KL, Carpenter AE. Annotated high-throughput microscopy "
    "image sets for validation. Nature Methods 9:637 (2012)."
)


class RangeFile(io.RawIOBase):
    """A read-only seekable view of a URL, fetched with bounded Range requests."""

    def __init__(self, url: str, size: int | None = None) -> None:
        self.url, self.pos, self.bytes_read = url, 0, 0
        self.size, self.etag = self._head() if size is None else (size, None)

    def _open(self, request: urllib.request.Request) -> tuple[bytes, dict]:
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                    return response.read(), dict(response.headers)
            except (OSError, urllib.error.URLError):
                if attempt == RETRIES - 1:
                    raise
                time.sleep(2**attempt)
        raise AssertionError  # pragma: no cover

    def _head(self) -> tuple[int, str | None]:
        request = urllib.request.Request(self.url, method="HEAD")
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                    return int(response.headers["Content-Length"]), response.headers[
                        "ETag"
                    ]
            except (OSError, urllib.error.URLError):
                if attempt == RETRIES - 1:
                    raise
                time.sleep(2**attempt)
        raise AssertionError  # pragma: no cover

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = (0, self.pos, self.size)[whence]
        self.pos = base + offset
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size < 0 or self.pos + size > self.size:
            size = self.size - self.pos
        if size <= 0:
            return b""
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{self.pos + size - 1}"}
        )
        data, _ = self._open(request)
        if len(data) != size:
            msg = f"Range request for {self.url} returned {len(data)} of {size} bytes"
            raise OSError(msg)
        self.pos += size
        self.bytes_read += size
        return data

    def readinto(self, buffer) -> int:  # noqa: ANN001
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _download(url: str) -> bytes:
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT * 2) as response:
                return response.read()
        except (OSError, urllib.error.URLError):
            if attempt == RETRIES - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError  # pragma: no cover


def select_wells(counts_csv: Path) -> list[str]:
    """Four wells from the nucleus counts, with no random choice.

    Keep wells where both sites have at least 20 nuclei, order them by mean
    count (ties by well id), and take the 10th, 35th, 60th and 85th percentile
    positions. This spans sparse to dense wells.
    """
    with counts_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_well: dict[str, list[int]] = {}
    for row in rows:
        by_well.setdefault(row["Image_Metadata_Well"], []).append(
            int(row["Image_Count_Nuclei"])
        )
    eligible = sorted(
        (sum(counts) / len(counts), well)
        for well, counts in by_well.items()
        if min(counts) >= 20  # noqa: PLR2004
    )
    picks = [eligible[int(q * (len(eligible) - 1))][1] for q in (0.1, 0.35, 0.6, 0.85)]
    return sorted(picks)


def member_key(z: int, well: str, site: int, channel: int) -> str:
    return f"{z:02d}|{well}|{site}|{channel}"


def fetch(
    dataset: str,
    folder: Path,
    wells: tuple[str, ...] = WELLS,
    *,
    write_pins: bool = False,
) -> dict[str, Path]:
    """Download the small files and the wanted image members, all verified.

    Returns ``{name: path}``. Image archives come back as folders named after
    the archive (``BBBC006_v1_images_z_16.zip``) that hold only the selected
    members, so ``build_bbbc006`` never needs the 0.8 GB archives themselves.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, (url, expected) in ARCHIVES[dataset].items():
        path = folder / name
        if not path.exists():
            path.write_bytes(_download(url))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            msg = f"{name}: SHA-256 {digest} does not match the pinned {expected}"
            raise ValueError(msg)
        paths[name] = path
    pins = json.loads(PINS.read_text()) if PINS.exists() else {}
    for z in Z_PLANES:
        name = f"BBBC006_v1_images_z_{z:02d}.zip"
        wanted = {
            member_key(z, well, site, channel)
            for well in wells
            for site in SITES
            for channel in (1, 2)
        }
        target = folder / name
        target.mkdir(exist_ok=True)
        paths[name] = target
        todo = {
            key
            for key in wanted
            if not (target / f"{key.replace('|', '_')}.tif").exists()
        }
        if todo:
            remote = RangeFile(f"{BASE}/{name}", Z_ARCHIVES[z][0])
            with zipfile.ZipFile(remote) as zipped:
                found = {}
                for info in zipped.infolist():
                    match = MEMBER.match(info.filename)
                    if match:
                        key = member_key(z, match[1], int(match[2]), int(match[3]))
                        found[key] = info
                for key in sorted(todo):
                    (target / f"{key.replace('|', '_')}.tif").write_bytes(
                        zipped.read(found[key])  # zipfile also checks the CRC-32
                    )
                    pins.setdefault(key, {"member": found[key].filename})
        for key in sorted(wanted):
            data = (target / f"{key.replace('|', '_')}.tif").read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if write_pins:
                pins.setdefault(key, {})["sha256"] = digest
            elif pins.get(key, {}).get("sha256") != digest:
                msg = f"{name} member {key}: SHA-256 {digest} is not the pinned one"
                raise ValueError(msg)
    if write_pins:
        PINS.write_text(json.dumps(dict(sorted(pins.items())), indent=1) + "\n")
    return paths


def normalized_grayscale(image: np.ndarray) -> np.ndarray:
    """Scale by the dtype maximum, as the other cell benchmarks do. No per-image
    rescaling: that would hide the very intensity changes that defocus causes."""
    if image.ndim != 2 or 0 in image.shape:  # noqa: PLR2004
        raise ValueError("BBBC006 inputs must be nonempty 2D grayscale arrays")
    return (image.astype(np.float64) / np.iinfo(image.dtype).max).astype(np.float32)


def read_plane(path: Path) -> np.ndarray:
    """Read one LZW 16-bit TIFF with Pillow (tifffile would need imagecodecs)."""
    with Image.open(path) as image:
        return np.asarray(image)


def _labels(zipped: zipfile.ZipFile, well: str, site: int) -> np.ndarray:
    name = f"BBBC006_v1_labels/mcf-z-stacks-03212011_{well}_s{site}.png"
    raw = np.asarray(Image.open(io.BytesIO(zipped.read(name))))
    ids = np.unique(raw[raw > 0])
    out = np.zeros(raw.shape, dtype=np.int32)
    for new, old in enumerate(ids, start=1):
        out[raw == old] = new
    return out


def _published(path: Path) -> dict[tuple[str, int], dict[int, dict]]:
    """Per stack, per z index: stage position and the published nuclei count."""
    stacks: dict[tuple[str, int], dict[int, dict]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            z = int(row["Image_Metadata_ZStep"]) - 1
            key = (row["Image_Metadata_Well"], int(row["Image_Metadata_Site"]))
            stacks.setdefault(key, {})[z] = {
                "position_um": float(row["Image_Metadata_ZPosition"]),
                "count": int(row["Image_Count_Nuclei"]),
                "focus_score": float(row["Image_ImageQuality_FocusScore_OrigDAPI"]),
            }
    return stacks


def build_bbbc006(archives: dict[str, Path], out: Path) -> dict:
    """One ``<well>-s<site>-z<zz>.npz`` per site and z plane.

    ``nuclei_image`` is w1 (Hoechst) and ``cell_image`` is w2 (phalloidin), both
    float32 in [0, 1] (uint16 / 65535). ``ref_nuclei`` (int32) is written only
    for the reference plane z_16, where the labels were made.
    """
    published = _published(archives["BBBC006_results_bray.csv"])
    wells = tuple(
        sorted(
            {
                m[1]
                for path in archives["BBBC006_v1_images_z_00.zip"].glob("*.tif")
                if (m := re.match(r"00_([a-p]\d\d)_", path.name))
            }
        )
    )
    fields = []
    with zipfile.ZipFile(archives["BBBC006_v1_labels.zip"]) as labels_zip:
        for well in wells:
            for site in SITES:
                stack = published[(well, site)]
                peak = max(stack, key=lambda z: stack[z]["focus_score"])
                labels = _labels(labels_zip, well, site)
                for z in Z_PLANES:
                    folder = archives[f"BBBC006_v1_images_z_{z:02d}.zip"]
                    planes = {
                        channel: read_plane(
                            folder
                            / f"{member_key(z, well, site, channel).replace('|', '_')}.tif"
                        )
                        for channel in (1, 2)
                    }
                    if any(
                        p.dtype != np.uint16 or p.shape != (520, 696)
                        for p in planes.values()
                    ):
                        msg = f"{well} s{site} z{z}: expected uint16 520x696"
                        raise ValueError(msg)
                    field_id = f"{well}-s{site}-z{z:02d}"
                    arrays: dict[str, Any] = {
                        "nuclei_image": normalized_grayscale(planes[1]),
                        "cell_image": normalized_grayscale(planes[2]),
                    }
                    entry = {
                        "id": field_id,
                        "group": well,
                        "condition": {
                            "z_index": z,
                            "z_offset_um": (z - REFERENCE_Z) * Z_STEP_UM,
                            "z_position_um": stack[z]["position_um"],
                            "z_offset_measured_um": round(
                                stack[z]["position_um"]
                                - stack[REFERENCE_Z]["position_um"],
                                1,
                            ),
                            "z_offset_from_published_peak_um": round(
                                stack[z]["position_um"] - stack[peak]["position_um"],
                                1,
                            ),
                            "published_peak_z_index": peak,
                            "channels": {
                                "nuclei": "w1 Hoechst 33342 (15 ms)",
                                "cells": "w2 phalloidin (1000 ms)",
                            },
                            "well": well,
                            "field": site,
                        },
                        "published_nuclei_count": stack[z]["count"],
                        "shape": [520, 696],
                    }
                    if (
                        z == REFERENCE_Z and labels.max() > 0
                    ):  # 9 sites have blank labels
                        arrays["ref_nuclei"] = labels
                        entry["n_ref_nuclei"] = int(labels.max())
                    np.savez_compressed(out / f"{field_id}.npz", **arrays)
                    fields.append(entry)
    return {
        "channels": {"nuclei": "w1 Hoechst 33342", "cells": "w2 phalloidin"},
        "reference_z_index": REFERENCE_Z,
        "z_step_um": Z_STEP_UM,
        "wells": list(wells),
        "fields": fields,
        "excluded": [],
        "references": {
            "ref_nuclei": (
                "CellProfiler IdentifyPrimaryObjects (Otsu) label image from the "
                "dataset, z_16 fields only; algorithm output, not human"
            )
        },
        "notes": (
            "z_offset_um is (z_index - 16) * 2 um, the page's definition. The "
            "published FocusScore peaks at z_index 20 for most stacks (20 to 22 here), so the "
            "sharpest plane is about 8 um (up to 12 um here) from z_16; z_offset_from_published_peak_um is the "
            "stage distance to that stack's published peak. Counts in "
            "published_nuclei_count come from BBBC006_results_bray.csv "
            "(CellProfiler, 2012) for the same plane. The z direction is not signed "
            "in any metadata, so use the absolute offset."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=Path("~/.cache/cp-anywhere/bbbc006")
    )
    parser.add_argument("--wells", nargs="+", default=None)
    parser.add_argument("--write-pins", action="store_true")
    args = parser.parse_args(argv)
    root = args.out.expanduser()
    folder = root / "bbbc006"
    folder.mkdir(parents=True, exist_ok=True)
    wells = tuple(args.wells or WELLS)
    archives = fetch("bbbc006", root / "archives", wells, write_pins=args.write_pins)
    if args.wells is None and select_wells(archives["BBBC006_v1_counts.csv"]) != list(
        WELLS
    ):
        raise ValueError("WELLS no longer matches select_wells(); update it")
    manifest = build_bbbc006(archives, folder)
    manifest.update(
        {
            "dataset": "bbbc006",
            "license": LICENSE,
            "source_url": SOURCE,
            "citation": CITATION,
            "pixel_size_um": None,
            "archives_sha256": {
                name: digest for name, (_, digest) in ARCHIVES["bbbc006"].items()
            },
            "image_archives_pin": {
                f"BBBC006_v1_images_z_{z:02d}.zip": {"bytes": size, "etag": etag}
                for z, (size, etag) in Z_ARCHIVES.items()
            },
            "member_pins": PINS.name,
        }
    )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    print(f"bbbc006: {len(manifest['fields'])} fields -> {folder}")


if __name__ == "__main__":
    main()
