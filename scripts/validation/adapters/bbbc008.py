"""CP Anywhere adapter for BBBC008 (human HT29 cells, foreground / confluence).

12 fields (two wells, six sites each), 512 x 512, 8-bit TIFF, two channels:
``channel1`` = Hoechst (nuclei), ``channel3`` = phalloidin (cell body). The pH3
channel was left out by the dataset authors. Ground truth is two BINARY foreground
masks per field (one per channel): thresholded first, then cleaned up by hand. There
are no instance annotations, so this adapter writes no ``ref_nuclei`` or
``ref_cells``.

Defect handled here: the masks are 1-bit TIFFs with photometric MINISWHITE (0 = white),
and ``tifffile`` returns the raw bits, so a naive read has foreground and background
swapped (foreground then measures 5 % of pixels dark instead of bright). The builder
inverts when the photometric tag says MINISWHITE and checks the result against PIL.

Follows build_cell_benchmark.py: pinned ARCHIVES, checksum-verifying ``fetch``,
``build_bbbc008(archives, out) -> dict``.
Run from this folder:  ``uv run --no-sync python build_bbbc008.py --out ./out``
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import tifffile
from PIL import Image

BASE = "https://data.broadinstitute.org/bbbc/BBBC008"
ARCHIVES = {
    "bbbc008": {
        "BBBC008_v1_images.zip": (
            f"{BASE}/BBBC008_v1_images.zip",
            "ff49adf65f57078c9d62e6fd2ffede7290f749fd63cfb543864da49d5bacd91d",
        ),
        "BBBC008_v1_foreground.zip": (
            f"{BASE}/BBBC008_v1_foreground.zip",
            "a40a7d416f8d6ebec39c4d0f68432423984fbd5b4ba20ac48be9bbe48f9da886",
        ),
    }
}
LICENSE = "CC BY-NC-SA 3.0 Unported (David Root, Anne Carpenter): non-commercial"
SOURCE = "https://bbbc.broadinstitute.org/BBBC008"
DOI = "10.1038/nmeth.2083"
IMAGE_DIR = "human_ht29_colon_cancer_2_images"
MASK_DIR = "human_ht29_colon_cancer_2_foreground"
NAME = re.compile(
    r"^(?P<plate>.+)_(?P<well>[A-P]\d{2})f(?P<field>\d{2})d(?P<dye>\d)_slice(?P<slice>\d+)_channel1\.tif$"
)


def fetch(dataset: str, folder: Path) -> dict[str, Path]:
    """Download missing archives and verify every one against its pinned sum."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, expected) in ARCHIVES[dataset].items():
        path = folder / name
        if not path.exists():
            with urlopen(url, timeout=120) as response:
                path.write_bytes(response.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            msg = f"{name}: SHA-256 {digest} does not match the pinned {expected}"
            raise ValueError(msg)
        paths[name] = path
    return paths


def read_foreground(raw: bytes) -> np.ndarray:
    """Read a 1-bit mask as bool, True = foreground (white in the stored image)."""
    with tifffile.TiffFile(io.BytesIO(raw)) as tif:
        page = tif.pages.first
        bits = page.asarray().astype(bool)
        white_is_zero = page.photometric == tifffile.PHOTOMETRIC.MINISWHITE
    mask = ~bits if white_is_zero else bits
    shown = np.asarray(Image.open(io.BytesIO(raw)).convert("L")) > 127  # noqa: PLR2004
    if not np.array_equal(mask, shown):
        msg = "mask polarity disagrees with how PIL displays the TIFF"
        raise ValueError(msg)
    return mask


def build_bbbc008(archives: dict[str, Path], out: Path) -> dict:
    """One npz per field.

    Keys: ``nuclei_image`` (Hoechst) and ``cell_image`` (phalloidin), float32 /255;
    ``ref_cell_foreground`` uint8 0/1 = cell foreground from the channel-3 mask;
    ``ref_nuclei_foreground`` uint8 0/1 = nuclear foreground from the channel-1 mask.
    No instance labels exist and none are invented.
    """
    out.mkdir(parents=True, exist_ok=True)
    fields = []
    with (
        zipfile.ZipFile(archives["BBBC008_v1_images.zip"]) as images,
        zipfile.ZipFile(archives["BBBC008_v1_foreground.zip"]) as masks,
    ):
        names = sorted(
            n
            for n in images.namelist()
            if n.startswith(IMAGE_DIR) and n.endswith("channel1.tif")
        )
        for name in names:
            match = NAME.match(Path(name).name)
            if not match:
                msg = f"unrecognized BBBC008 file {name}"
                raise ValueError(msg)
            base = Path(name).name.removesuffix("_channel1.tif")
            hoechst = tifffile.imread(io.BytesIO(images.read(name)))
            phalloidin = tifffile.imread(
                io.BytesIO(images.read(f"{IMAGE_DIR}/{base}_channel3.tif"))
            )
            nuc_fg = read_foreground(masks.read(f"{MASK_DIR}/{base}_channel1.tif"))
            cell_fg = read_foreground(masks.read(f"{MASK_DIR}/{base}_channel3.tif"))
            if not (hoechst.shape == phalloidin.shape == nuc_fg.shape == cell_fg.shape):
                msg = f"{base}: image and mask shapes differ"
                raise ValueError(msg)
            field_id = f"{match['well']}-slice{match['slice']}"
            np.savez_compressed(
                out / f"{field_id}.npz",
                nuclei_image=(hoechst / 255.0).astype(np.float32),
                cell_image=(phalloidin / 255.0).astype(np.float32),
                ref_cell_foreground=cell_fg.astype(np.uint8),
                ref_nuclei_foreground=nuc_fg.astype(np.uint8),
            )
            fields.append(
                {
                    "id": field_id,
                    "group": match["well"],
                    "condition": {
                        "well": match["well"],
                        "slice": int(match["slice"]),
                        "plate": match["plate"],
                    },
                    "shape": list(hoechst.shape),
                    "nuclear_foreground_fraction": round(float(nuc_fg.mean()), 4),
                    "cell_foreground_fraction": round(float(cell_fg.mean()), 4),
                }
            )
    return {
        "channels": {"nuclei": "channel1 (Hoechst)", "cells": "channel3 (phalloidin)"},
        "fields": fields,
        "excluded": [],
        "references": {
            "ref_cell_foreground": "cell foreground (channel-3 mask), binary, thresholded then "
            "hand-cleaned",
            "ref_nuclei_foreground": "nuclear foreground (channel-1 mask), binary, "
            "thresholded then hand-cleaned",
        },
        "notes": (
            "Binary foreground only: no nucleus or cell instances, so no ref_nuclei or "
            "ref_cells. Connected components of a foreground mask merge touching nuclei "
            "and must not be used as instance ground truth. The masks are MINISWHITE 1-bit "
            "TIFFs; read_foreground inverts the raw bits. Images are 8-bit with a baseline "
            "near 8 and no published pixel size; they are scaled by 255 like the other "
            "adapters."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args(argv)
    root = args.out.expanduser()
    archives = fetch("bbbc008", root / "archives")
    folder = root / "bbbc008"
    manifest = build_bbbc008(archives, folder)
    manifest.update(
        {
            "dataset": "bbbc008",
            "license": LICENSE,
            "source_url": SOURCE,
            "pixel_size_um": None,
            "archives_sha256": {k: d for k, (_, d) in ARCHIVES["bbbc008"].items()},
        }
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"bbbc008: {len(manifest['fields'])} fields -> {folder}")


if __name__ == "__main__":
    main()
