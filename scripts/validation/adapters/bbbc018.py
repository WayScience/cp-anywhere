"""CP Anywhere adapter for BBBC018 (human HT29 cells, 14 enriched phenotypes).

Images: 56 fields, 512 x 512, three 12-bit channels stored as 16-bit little-endian
Cellomics DIB files (DNA = Hoechst, actin = phalloidin, pH3). Ground truth is a pair of
1-pixel hand-drawn *outline* PNGs per field (``<well>-nuclei.png`` and
``<well>-cells.png``). Well 10779 has images but no outlines (too blurred, per the
BBBC page). This adapter turns the outlines into instance labels by labelling the
4-connected non-outline regions that do not touch the image border; that is a derived
conversion of human outlines, recorded as such in the manifest.

Follows the conventions of scripts/validation/build_cell_benchmark.py: pinned
ARCHIVES, a checksum-verifying ``fetch`` and ``build_bbbc018(archives, out) -> dict``.
Run from this folder:  ``uv run --no-sync python build_bbbc018.py --out ./out``
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from collections import deque
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
from PIL import Image

BASE = "https://data.broadinstitute.org/bbbc/BBBC018"
ARCHIVES = {
    "bbbc018": {
        "BBBC018_v1_images.zip": (
            f"{BASE}/BBBC018_v1_images.zip",
            "e2996b78e16de2eff74db649c1fe5335edfd82ded061e7e6afeadf27caa09df1",
        ),
        "BBBC018_v1_outlines.zip": (
            f"{BASE}/BBBC018_v1_outlines.zip",
            "62209f0a904a545806c884efb8b5459a2cb12fac1080b7a6d45301ad395cc042",
        ),
    }
}
LICENSE = "CC BY-NC-SA 3.0 Unported (David Root, Anne Carpenter): non-commercial"
SOURCE = "https://bbbc.broadinstitute.org/BBBC018"
DOI = "10.1038/nmeth.2083"
SIZE = 512
DIB_HEADER = 52  # 40-byte BITMAPINFOHEADER + 12 bytes of bitfield masks
BITS = 12  # Cellomics 12-bit data in 16-bit words; the maximum seen is 4095
FULL_SCALE = float(2**BITS - 1)

# Phenotype class of each group of four consecutive well indices. The class names come
# from the example-image file names on the BBBC018 page (``<Class>.<score id>.<first
# well>.png``); each class is one top-scoring sample of Jones et al. 2009, and the four
# fields of a sample are consecutive well indices (checked: 14 groups x 4 = 56 wells).
PHENOTYPE_BY_FIRST_WELL = {
    733: "Peripheral actin",
    3997: "Phospho-histone H3 dots",
    5621: "Angular cell edges",
    5897: "Large spread",
    7313: "Prophase",
    9337: "Anaphase/telophase",
    10777: "Metaphase",
    13361: "Long projections",
    13569: "Motile",
    15961: "Crescent nuclei",
    16817: "Peas in a pod",
    17301: "Actin dots",
    17673: "Actin blebs",
    19465: "Prometaphase",
}
MIN_REGION_PX = 10  # drop enclosed gaps smaller than this (outline pockets, not cells)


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


def read_dib(raw: bytes) -> np.ndarray:
    """Read a Cellomics 512 x 512 16-bit DIB. Pixels start at byte 52, top row first.

    The header says height +512 (bottom-up), but the pixels are top-down: the outlines
    only line up without a vertical flip (checked by contrast in the assessment).
    """
    if len(raw) != DIB_HEADER + SIZE * SIZE * 2:
        msg = f"unexpected DIB size {len(raw)}"
        raise ValueError(msg)
    return np.frombuffer(raw, dtype="<u2", offset=DIB_HEADER).reshape(SIZE, SIZE)


def label_outline_interiors(outline: np.ndarray) -> np.ndarray:
    """Label 4-connected non-outline regions; drop regions touching the border.

    Outline pixels and the outside background stay 0. Cells whose outline is not
    closed leak into the background and are lost (counted by the caller).
    """
    outline = np.asarray(outline, dtype=bool)
    rows, cols = outline.shape
    free = (~outline).ravel()
    labels = np.zeros(free.shape, dtype=np.int32)
    seen = np.zeros(free.shape, dtype=bool)
    next_label = 0
    for start in np.flatnonzero(free):
        if seen[start]:
            continue
        seen[start] = True
        queue = deque([int(start)])
        component = []
        border = False
        while queue:
            index = queue.popleft()
            component.append(index)
            y, x = divmod(index, cols)
            if y in (0, rows - 1) or x in (0, cols - 1):
                border = True
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < rows and 0 <= nx < cols:
                    neighbor = ny * cols + nx
                    if free[neighbor] and not seen[neighbor]:
                        seen[neighbor] = True
                        queue.append(neighbor)
        if not border:
            next_label += 1
            labels[component] = next_label
    return labels.reshape(rows, cols)


def dilate_into_outline(labels: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """Give each 1-px outline pixel to an adjacent label (4-neighbour, lowest id).

    Used so that a label covers the object including its drawn boundary and touching
    cells have no gap. Outline pixels with no labelled neighbour stay 0.
    """
    out = labels.copy()
    pad = np.pad(labels, 1)
    candidates = np.stack(
        [pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]]
    ).astype(np.int64)
    candidates[candidates == 0] = np.iinfo(np.int32).max
    best = candidates.min(axis=0)
    take = outline & (labels == 0) & (best != np.iinfo(np.int32).max)
    out[take] = best[take]
    return out


def outline_mask(image: Image.Image) -> np.ndarray:
    """Binary outline from a PNG: any non-zero pixel (some have gray edges)."""
    return np.asarray(image.convert("L")) > 0


def is_outline_image(mask: np.ndarray) -> bool:
    """A real outline has a few percent of its pixels set; a photo has nearly all."""
    return mask.mean() < 0.5  # noqa: PLR2004


def normalized(image: np.ndarray) -> np.ndarray:
    return (image.astype(np.float64) / FULL_SCALE).clip(0, 1).astype(np.float32)


def drop_small(labels: np.ndarray, minimum: int) -> np.ndarray:
    """Remove regions under ``minimum`` pixels and renumber 1..n."""
    counts = np.bincount(labels.ravel())
    keep = counts >= minimum
    keep[0] = False
    remap = np.zeros(counts.size, dtype=np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1, dtype=np.int32)
    return remap[labels]


def link_nuclei_to_cells(nuclei: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Cell label holding most of each nucleus (index = nucleus label, 0 = none)."""
    link = np.zeros(int(nuclei.max()) + 1, dtype=np.int32)
    for label in range(1, link.size):
        inside = cells[nuclei == label]
        inside = inside[inside > 0]
        if inside.size:
            link[label] = np.bincount(inside).argmax()
    return link


def build_bbbc018(archives: dict[str, Path], out: Path) -> dict:
    """One npz per field.

    Keys: ``nuclei_image``, ``cell_image`` (float32, /4095); ``ref_nuclei`` (int32,
    derived from hand outlines; absent where the published nuclei.png is not an
    outline); ``ref_cells`` (int32): only outline regions that contain at least one
    reference nucleus; ``ref_cells_unanchored`` (int32): the other enclosed regions of
    at least MIN_REGION_PX pixels, which can be nucleus-free cells OR enclosed
    background between cells (cannot be told apart from outlines alone);
    ``nucleus_to_cell`` (int32, index = nucleus label, value = ref_cells label or 0).
    """
    out.mkdir(parents=True, exist_ok=True)
    fields, excluded = [], []
    with (
        zipfile.ZipFile(archives["BBBC018_v1_images.zip"]) as images,
        zipfile.ZipFile(archives["BBBC018_v1_outlines.zip"]) as outlines,
    ):
        wells = sorted(
            {
                m.group(1)
                for n in images.namelist()
                if (m := re.match(r".*/(\d{5})-DNA\.DIB$", n))
            }
        )
        have = set(outlines.namelist())
        for index, well in enumerate(wells):
            cells_name = f"BBBC018_v1_outlines/{well}-cells.png"
            nuclei_name = f"BBBC018_v1_outlines/{well}-nuclei.png"
            if cells_name not in have or nuclei_name not in have:
                excluded.append(
                    {
                        "id": f"well{well}",
                        "reason": "no outlines published (too blurred)",
                    }
                )
                continue
            dna = read_dib(images.read(f"BBBC018_v1_images/{well}-DNA.DIB"))
            actin = read_dib(images.read(f"BBBC018_v1_images/{well}-actin.DIB"))
            first = int(wells[index // 4 * 4])
            arrays: dict[str, Any] = {
                "nuclei_image": normalized(dna),
                "cell_image": normalized(actin),
            }
            record = {
                "id": f"well{well}",
                "group": PHENOTYPE_BY_FIRST_WELL[first],
                "condition": {
                    "well_index": int(well),
                    "phenotype": PHENOTYPE_BY_FIRST_WELL[first],
                    "sample_first_well_index": first,
                },
                "shape": [SIZE, SIZE],
            }
            problems = []
            cell_outline = outline_mask(
                Image.open(io.BytesIO(outlines.read(cells_name)))
            )
            regions = drop_small(label_outline_interiors(cell_outline), MIN_REGION_PX)
            nuc_outline = outline_mask(
                Image.open(io.BytesIO(outlines.read(nuclei_name)))
            )
            if is_outline_image(nuc_outline):
                nuclei = drop_small(label_outline_interiors(nuc_outline), MIN_REGION_PX)
                nuclei = dilate_into_outline(nuclei, nuc_outline)
                regions = dilate_into_outline(regions, cell_outline)
                link = link_nuclei_to_cells(nuclei, regions)
                anchored = np.unique(link[link > 0])
                keep = np.isin(regions, anchored)
                cells = np.where(keep, regions, 0)
                remap = np.zeros(regions.max() + 1, dtype=np.int32)
                remap[anchored] = np.arange(1, anchored.size + 1, dtype=np.int32)
                arrays["ref_cells"] = remap[cells]
                arrays["ref_cells_unanchored"] = drop_small(
                    np.where(keep, 0, regions), 1
                )
                arrays["ref_nuclei"] = nuclei
                arrays["nucleus_to_cell"] = remap[link]
                record["n_ref_nuclei"] = int(nuclei.max())
                record["n_ref_cells"] = int(anchored.size)
                record["n_unanchored_regions"] = int(
                    arrays["ref_cells_unanchored"].max()
                )
                record["n_nuclei_without_cell"] = int(
                    (arrays["nucleus_to_cell"][1:] == 0).sum()
                )
                per_cell = np.bincount(
                    arrays["nucleus_to_cell"][1:], minlength=anchored.size + 1
                )
                record["n_cells_with_multiple_nuclei"] = int((per_cell[1:] > 1).sum())
            else:
                regions = dilate_into_outline(regions, cell_outline)
                arrays["ref_cells_unanchored"] = regions
                record["n_unanchored_regions"] = int(regions.max())
                problems.append(
                    "published nuclei.png is a grayscale photo, not an outline: no "
                    "ref_nuclei, so no ref_cells (cell regions saved only as "
                    "ref_cells_unanchored)"
                )
            record["problems"] = problems
            np.savez_compressed(out / f"well{well}.npz", **arrays)
            fields.append(record)
    return {
        "channels": {"nuclei": "DNA (Hoechst 33342)", "cells": "actin (phalloidin)"},
        "unused_channel": "pH3 (phospho-histone H3, mitosis marker)",
        "fields": fields,
        "excluded": excluded,
        "annotation_provenance": {
            "source": "human-drawn 1-pixel outlines (BBBC 'outlines of objects' kind)",
            "conversion": "DERIVED: 4-connected regions enclosed by outlines, not touching "
            "the image border, regions under 10 px dropped, outline pixels given to an "
            "adjacent region. Not an independent instance annotation.",
            "cells": "ref_cells keeps only regions containing a reference nucleus. Other "
            "enclosed regions are in ref_cells_unanchored: nucleus-free cells and enclosed "
            "background between cells look the same in an outline.",
        },
        "notes": (
            "Objects cut by the image border are lost in the conversion unless their "
            "outline closes inside the image. Outlines that are not closed leak into the "
            "background and the object is lost."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args(argv)
    root = args.out.expanduser()
    archives = fetch("bbbc018", root / "archives")
    folder = root / "bbbc018"
    manifest = build_bbbc018(archives, folder)
    manifest.update(
        {
            "dataset": "bbbc018",
            "license": LICENSE,
            "source_url": SOURCE,
            "pixel_size_um": None,
            "archives_sha256": {k: d for k, (_, d) in ARCHIVES["bbbc018"].items()},
        }
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"bbbc018: {len(manifest['fields'])} fields -> {folder}")


if __name__ == "__main__":
    main()
