"""Build the public whole-cell benchmark datasets used by ``cell_score_benchmark``.

BBBC007 (Drosophila Kc167, DNA and Actin, CC0) and BBBC020 (mouse macrophages,
CD11b and DAPI, CC BY-NC-SA 3.0) both ship hand-drawn cell outlines.
``helacytonuc`` is the test split of HeLaCytoNuc (Rodare 3001, CC BY 4.0): HeLa
cells with DAPI nuclei (blue) and phalloidin (red), hand-annotated nuclei and
whole-cell masks, plus the masks that CellProfiler made for the same images. Only
the test split is built: it is the only split with manual annotations, and the
published train and validation masks are CellProfiler output, not human labels.
Reference keys in every ``<field>.npz``: ``ref_nuclei`` and ``ref_cells`` (instance
labels), ``ref_nuclei_foreground`` and ``ref_cell_foreground`` (binary masks),
``cp_nuclei`` and ``cp_cells`` (CellProfiler output). Only keys a dataset really
has are written.
The BBBC004, 005, 006, 008, 018, 038 and 039 adapters live in
``scripts/validation/adapters`` and each describes its own choices in its
docstring. ``tissuenet`` is the 8-image TissueNet subset that the Cellpose 2.0 paper
shared on figshare: membrane and nuclear channels with whole-cell masks that
were drawn by Cellpose and corrected by hand (labels Apache 2.0, images under
the TissueNet license, which is non-commercial). Each
field becomes ``<id>.npz`` with ``nuclei_image`` and ``cell_image`` (float32,
scaled by the dtype maximum) and ``ref_cells`` (int32 labels), plus a
``manifest.json`` that records sources, SHA-256 sums and the choices made.

    uv run --no-sync python -m scripts.validation.build_cell_benchmark \\
        bbbc007 bbbc020 --out ~/.cache/cp-anywhere/cell-benchmark

The archives are downloaded once, checked against pinned SHA-256 sums, and
kept in ``<out>/archives``. No image data is stored in the repository. BBBC020
is licensed for non-commercial use, so do not redistribute its arrays.

References are not exhaustive. BBBC007 drops cells that touch the border, and
BBBC020 omits cells that are cut off or too overlapped to separate. Unlabeled
cells still count against a prediction, the same for every candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import tifffile
from PIL import Image

from scripts.validation.pilot_checks import manual_labels, normalized_grayscale

BASE = "https://data.broadinstitute.org/bbbc"
RODARE = "https://rodare.hzdr.de/record/3001/files"
ARCHIVES = {
    "bbbc007": {
        "BBBC007_v1_images.zip": (
            f"{BASE}/BBBC007/BBBC007_v1_images.zip",
            "b7009e2fce0a3152a5c9adda916eaa699d09696f4bd02a7d05d12d041e30c6d1",
        ),
        "BBBC007_v1_outlines.zip": (
            f"{BASE}/BBBC007/BBBC007_v1_outlines.zip",
            "6a5246f9a9d743d22eafdb409fae638a8461af97e9ff9c4a92f25eba236224d3",
        ),
    },
    "helacytonuc": {
        "HeLaCytoNuc_test.zip": (
            f"{RODARE}/HeLaCytoNuc_test.zip",
            "9f50e9b5df435cafb95d3434571df5cf70e0af387f5cdeb06081fb521f5ded0e",
        ),
        "HeLaCytoNuc_test_cellprofiler_masks.zip": (
            f"{RODARE}/HeLaCytoNuc_test_cellprofiler_masks.zip",
            "8c75f36321d29ea36dde954072a92db9494257fc77b4d574a57fd061b015ae8f",
        ),
    },
    "tissuenet": {
        "human_in_the_loop.zip": (
            "https://ndownloader.figshare.com/files/36713346",
            "1744d57e3d4d6b56237e7b27acd6fc32cdcd3c87c098df49994d1795fd1b92d8",
        ),
    },
    "bbbc020": {
        "BBBC020_v1_images.zip": (
            f"{BASE}/BBBC020/BBBC020_v1_images.zip",
            "edf4a87be957ec2b7ab268bef92c2efae8e098dc0855a4fa9df80895ff7062e4",
        ),
        "BBBC020_v1_outlines_cells.zip": (
            f"{BASE}/BBBC020/BBBC020_v1_outlines_cells.zip",
            "6f65b05eb5d5c52829004760a01a93c07863676547605516b6e5fce47f8516d5",
        ),
    },
}
ADAPTERS = (
    "bbbc004",
    "bbbc005",
    "bbbc006",
    "bbbc008",
    "bbbc018",
    "bbbc038",
    "bbbc039",
)
CHANNEL_SUFFIXES = (
    ("_D_1UL", "DNA"),
    ("_F_2UL", "Actin"),
    ("d0", "DNA"),
    ("d1", "Actin"),
    ("d", "DNA"),
    ("f", "Actin"),
)
LICENSES = {
    "bbbc007": "CC0",
    "bbbc020": "CC BY-NC-SA 3.0 Unported (Roland Lang): non-commercial, share alike",
    "tissuenet": "Labels Apache 2.0; images are non-commercial (TissueNet license)",
    "helacytonuc": "CC BY 4.0",
}
SOURCES = {
    "bbbc007": "https://bbbc.broadinstitute.org/BBBC007",
    "bbbc020": "https://bbbc.broadinstitute.org/BBBC020",
    "tissuenet": "https://figshare.com/articles/dataset/20510016",
    "helacytonuc": "https://doi.org/10.14278/rodare.3001",
}
CITATION = (
    "Ljosa V, Sokolnicki KL, Carpenter AE. Annotated high-throughput microscopy "
    "image sets for validation. Nature Methods 9:637 (2012)."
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


def _bbbc007_key(name: str) -> tuple[str, str, str]:
    path = Path(name)
    for suffix, channel in CHANNEL_SUFFIXES:
        if path.stem.endswith(suffix):
            return path.parent.name, path.stem[: -len(suffix)], channel
    msg = f"unrecognized BBBC007 file {name}"
    raise ValueError(msg)


def build_bbbc007(archives: dict[str, Path], out: Path) -> dict:
    pairs: dict[tuple[str, str], dict] = defaultdict(dict)
    with (
        zipfile.ZipFile(archives["BBBC007_v1_images.zip"]) as images,
        zipfile.ZipFile(archives["BBBC007_v1_outlines.zip"]) as outlines,
    ):
        for name in sorted(images.namelist()):
            if not name.lower().endswith(".tif") or "__MACOSX" in name:
                continue
            group, field, channel = _bbbc007_key(name)
            outline = name.replace("BBBC007_v1_images/", "BBBC007_v1_outlines/", 1)
            pairs[(group, field)][channel] = (
                tifffile.imread(io.BytesIO(images.read(name))),
                tifffile.imread(io.BytesIO(outlines.read(outline))),
            )
    fields, excluded = [], []
    for (group, field), channels in sorted(pairs.items()):
        field_id = re.sub(r"[^a-zA-Z0-9]+", "-", f"{group}-{field}").strip("-")
        if any(image.ndim != 2 for image, _ in channels.values()):  # noqa: PLR2004
            excluded.append(
                {"id": field_id, "reason": "RGB-stored TIFF, not converted"}
            )
            continue
        dna, dna_outline = channels["DNA"]
        actin, actin_outline = channels["Actin"]
        cells = manual_labels(actin_outline)
        nuclei = manual_labels(dna_outline)
        np.savez_compressed(
            out / f"{field_id}.npz",
            nuclei_image=normalized_grayscale(dna),
            cell_image=normalized_grayscale(actin),
            ref_cells=cells.astype(np.int32),
            ref_nuclei=nuclei.astype(np.int32),
        )
        fields.append(
            {
                "id": field_id,
                "group": group,
                "n_ref_cells": int(cells.max()),
                "n_ref_nuclei": int(nuclei.max()),
                "shape": list(dna.shape),
            }
        )
    return {
        "channels": {"nuclei": "DNA", "cells": "Actin"},
        "fields": fields,
        "excluded": excluded,
        "notes": (
            "Reference cells are the 4-connected non-outline regions of the manual "
            "outlines (scripts/validation/pilot_checks.manual_labels). Outline "
            "pixels are background, so touching cells have a one-pixel gap."
        ),
    }


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions that the border cannot reach."""
    padded = np.pad(mask, 1)
    reach = np.zeros_like(padded)
    reach[0, :] = ~padded[0, :]
    reach[-1, :] = ~padded[-1, :]
    reach[:, 0] |= ~padded[:, 0]
    reach[:, -1] |= ~padded[:, -1]
    background = ~padded
    while True:
        grown = reach.copy()
        grown[1:] |= reach[:-1]
        grown[:-1] |= reach[1:]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown &= background
        if (grown == reach).all():
            return ~reach[1:-1, 1:-1]
        reach = grown


def _bbbc020_labels(zipped: zipfile.ZipFile, field: str) -> np.ndarray | None:
    """One filled mask per cell. Overlap goes to the cell with the nearest centroid."""
    pattern = re.compile(
        rf"^BBC020_v1_outlines_cells/{re.escape(field)}_c1_(\d+)\.TIF$"
    )
    found = sorted(
        (int(match.group(1)), name)
        for name in zipped.namelist()
        if (match := pattern.match(name)) and zipped.getinfo(name).file_size
    )
    if not found:
        return None
    masks = np.stack(
        [
            _fill_holes(np.asarray(Image.open(io.BytesIO(zipped.read(name)))) > 0)
            for _, name in found
        ]
    )
    cover = masks.sum(axis=0)
    labels = np.where(cover == 1, masks.argmax(axis=0) + 1, 0).astype(np.int32)
    rows, cols = np.nonzero(cover > 1)
    best = np.full(rows.size, np.inf)
    for index, mask in enumerate(masks):
        ys, xs = np.nonzero(mask)
        distance = np.where(
            mask[rows, cols],
            (rows - ys.mean()) ** 2 + (cols - xs.mean()) ** 2,
            np.inf,
        )
        closer = distance < best
        best[closer] = distance[closer]
        labels[rows[closer], cols[closer]] = index + 1
    return labels


def build_bbbc020(archives: dict[str, Path], out: Path) -> dict:
    fields, excluded = [], []
    with (
        zipfile.ZipFile(archives["BBBC020_v1_images.zip"]) as images,
        zipfile.ZipFile(archives["BBBC020_v1_outlines_cells.zip"]) as cells,
    ):
        names = sorted(
            {
                name.split("/")[1]
                for name in images.namelist()
                if name.count("/") >= 2 and name.split("/")[1]  # noqa: PLR2004
            }
        )
        for field in names:
            field_id = field.replace(" ", "_")
            labels = _bbbc020_labels(cells, field)
            if labels is None:
                excluded.append(
                    {"id": field_id, "reason": "no ground-truth cell masks"}
                )
                continue
            stain = {
                tag: tifffile.imread(
                    io.BytesIO(
                        images.read(f"BBBC020_v1_images/{field}/{field}_{tag}.TIF")
                    )
                )
                for tag in ("c1", "c5")
            }
            # c1 (CD11b) is yellow, so red carries it; c5 (DAPI) is blue.
            np.savez_compressed(
                out / f"{field_id}.npz",
                nuclei_image=(stain["c5"][..., 2] / 255.0).astype(np.float32),
                cell_image=(stain["c1"][..., 0] / 255.0).astype(np.float32),
                ref_cells=labels,
            )
            fields.append(
                {
                    "id": field_id,
                    "group": "bbbc020",
                    "n_ref_cells": int(np.unique(labels[labels > 0]).size),
                    "shape": list(labels.shape),
                }
            )
    return {
        "channels": {"nuclei": "c5 (DAPI, blue)", "cells": "c1 (CD11b, red)"},
        "fields": fields,
        "excluded": excluded,
        "notes": (
            "Masks are filled. Where cell masks overlap, the shared pixels go to "
            "the cell whose mask centroid is nearest. Cells cut by the image edge or "
            "too overlapped to separate are unlabeled."
        ),
    }


def build_tissuenet(archives: dict[str, Path], out: Path) -> dict:
    """Membrane (channel 0) is the cell stain and the nuclear stain is channel 1."""
    fields = []
    with zipfile.ZipFile(archives["human_in_the_loop.zip"]) as zipped:
        for name in sorted(zipped.namelist()):
            if not name.endswith("_seg.npy"):
                continue
            split, stem = name.split("/")[-2], Path(name).name.removesuffix("_seg.npy")
            # The pinned SHA-256 above is what makes loading this pickle safe.
            seg = np.load(io.BytesIO(zipped.read(name)), allow_pickle=True).item()
            image = tifffile.imread(
                io.BytesIO(zipped.read(name.replace("_seg.npy", ".tif")))
            ).astype(np.float32)
            labels = seg["masks"].astype(np.int32)
            field_id = f"{split}-{stem}"
            np.savez_compressed(
                out / f"{field_id}.npz",
                nuclei_image=image[1] / image[1].max(),
                cell_image=image[0] / image[0].max(),
                ref_cells=labels,
            )
            fields.append(
                {
                    "id": field_id,
                    "group": split,
                    "n_ref_cells": int(np.unique(labels[labels > 0]).size),
                    "shape": list(labels.shape),
                }
            )
    return {
        # Otsu's size estimate merges clumped tissue nuclei, so give the size.
        # The median reference cell is 17 px across, and 12 px is about 0.7 of that.
        "nuclear_diameter_px": 12.0,
        "channels": {"nuclei": "channel 1 (nuclear)", "cells": "channel 0 (membrane)"},
        "fields": fields,
        "excluded": [],
        "notes": (
            "Whole-cell masks were drawn by Cellpose and corrected by hand, so they "
            "are not fully independent of Cellpose. Some masks cover cells with no "
            "membrane signal; those count as spill for every candidate."
        ),
    }


def split_disconnected(labels: np.ndarray) -> np.ndarray:
    """Give every 4-connected piece of every label its own label.

    HeLaCytoNuc stores labels as uint8, so a field with more than 255 objects wraps
    around and one label ends up on several far-apart objects. Pieces of one
    wrapped label never touch in practice, so connectivity recovers them. Objects
    whose label wrapped to a multiple of 256 became background and cannot return.
    """
    out = np.zeros(labels.shape, dtype=np.int32)
    seen = np.zeros(labels.shape, dtype=bool)
    rows, cols = labels.shape
    next_label = 0
    for start in zip(*np.nonzero(labels), strict=True):
        if seen[start]:
            continue
        next_label += 1
        value = labels[start]
        seen[start] = True
        stack = [start]
        while stack:
            y, x = stack.pop()
            out[y, x] = next_label
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= ny < rows
                    and 0 <= nx < cols
                    and not seen[ny, nx]
                    and labels[ny, nx] == value
                ):
                    seen[ny, nx] = True
                    stack.append((ny, nx))
    return out


SATURATED = 255


def build_helacytonuc(archives: dict[str, Path], out: Path) -> dict:
    """The published test split: manual masks plus the CellProfiler masks.

    The 8-bit RGB images use red for the cytoplasm stain and blue for the nuclei
    (green is empty). ``cytoplasm_masks`` are whole-cell masks that include the
    nucleus. Manual nucleus and cell labels are numbered separately, so link them
    by overlap, not by label. About 14 percent of manual cells have no annotated
    nucleus. CellProfiler cells are secondary objects of its nuclei, so they
    share a label with the nucleus and always contain it.
    """
    fields = []
    wrapped = []
    with (
        zipfile.ZipFile(archives["HeLaCytoNuc_test.zip"]) as human,
        zipfile.ZipFile(archives["HeLaCytoNuc_test_cellprofiler_masks.zip"]) as cp,
    ):

        def read(zipped: zipfile.ZipFile, name: str) -> np.ndarray:
            return tifffile.imread(io.BytesIO(zipped.read(name)))

        names = sorted(
            Path(name).stem
            for name in human.namelist()
            if name.startswith("images/") and name.endswith(".tif")
        )
        for name in names:
            image = read(human, f"images/{name}.tif")
            arrays = {
                "ref_cells": read(human, f"cytoplasm_masks/{name}.tif"),
                "ref_nuclei": read(human, f"nuclei_masks/{name}.tif"),
                "cp_cells": read(cp, f"cytoplasm_masks/{name}.tif"),
                "cp_nuclei": read(cp, f"nuclei_masks/{name}.tif"),
            }
            for key, value in arrays.items():
                if value.max() >= SATURATED:
                    arrays[key] = split_disconnected(value)
                    wrapped.append(f"{name}:{key}")
            np.savez_compressed(
                out / f"{name}.npz",
                nuclei_image=(image[..., 2] / 255.0).astype(np.float32),
                cell_image=(image[..., 0] / 255.0).astype(np.float32),
                ref_cells=arrays["ref_cells"].astype(np.int32),
                ref_nuclei=arrays["ref_nuclei"].astype(np.int32),
                cp_cells=arrays["cp_cells"].astype(np.int32),
                cp_nuclei=arrays["cp_nuclei"].astype(np.int32),
            )
            fields.append(
                {
                    "id": name,
                    "group": "test",
                    "n_ref_cells": int(
                        np.unique(arrays["ref_cells"][arrays["ref_cells"] > 0]).size
                    ),
                    "n_ref_nuclei": int(
                        np.unique(arrays["ref_nuclei"][arrays["ref_nuclei"] > 0]).size
                    ),
                    "shape": list(image.shape[:2]),
                }
            )
    return {
        "split": "test",
        "wrapped_labels_split": wrapped,
        "channels": {"nuclei": "blue (DAPI)", "cells": "red (phalloidin)"},
        "fields": fields,
        "excluded": [],
        "references": {
            "ref_cells": "manual whole-cell masks (include the nucleus)",
            "ref_nuclei": "manual nuclei masks",
            "cp_cells": "CellProfiler whole-cell masks, one per CellProfiler nucleus",
            "cp_nuclei": "CellProfiler nuclei masks",
        },
        "notes": (
            "Test split only. The published train and validation masks come from "
            "CellProfiler and are not human labels, so they are not used. Manual "
            "masks keep cells that touch the image border. The masks are uint8, so "
            "labels wrap in fields with more than 255 objects; those planes are "
            "split by connectivity (see wrapped_labels_split)."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "datasets", nargs="+", choices=sorted(ARCHIVES) + sorted(ADAPTERS)
    )
    parser.add_argument(
        "--out", type=Path, default=Path("~/.cache/cp-anywhere/cell-benchmark")
    )
    args = parser.parse_args(argv)
    root = args.out.expanduser()
    builders = {
        "bbbc007": build_bbbc007,
        "bbbc020": build_bbbc020,
        "tissuenet": build_tissuenet,
        "helacytonuc": build_helacytonuc,
    }
    for name in args.datasets:
        if name in ADAPTERS:
            # Each adapter pins its own archives and writes its own manifest.
            importlib.import_module(f"scripts.validation.adapters.{name}").main(
                ["--out", str(root)]
            )
            continue
        archives = fetch(name, root / "archives")
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        manifest = builders[name](archives, folder)
        manifest.update(
            {
                "dataset": name,
                "license": LICENSES[name],
                "source_url": SOURCES[name],
                "citation": CITATION,
                "pixel_size_um": None,
                "archives_sha256": {
                    key: digest for key, (_, digest) in ARCHIVES[name].items()
                },
            }
        )
        (folder / "manifest.json").write_text(
            json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
        )
        print(f"{name}: {len(manifest['fields'])} fields -> {folder}")


if __name__ == "__main__":
    main()
