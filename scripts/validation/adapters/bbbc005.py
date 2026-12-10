"""Build a deterministic BBBC005 subset (SIMCEP, controlled focus blur and cell count).

BBBC005 has 9600 fields of 696 x 520 pixels, 8 bits, two stains each (19,200 TIFFs,
1.88 GB zip): 16 blur levels (plate rows A-P, Gaussian filter size F) x 24 cell
counts (plate columns, C) x 25 samples (s). The SIMCEP layout of a (C, s) pair is
the same at every blur level (checked: correlation 0.998 between F1 and F4), so
the 25 samples are 25 layouts, and each layout appears 16 times with increasing
blur. Ground truth is binary foreground (0/255) for the F1 (row A) image of each
(C, s) layout only: 1200 masks = 600 layouts x 2 stains. The F1 mask is applied to
all blur levels of the same layout, which is what the set is designed for.

Stain naming: the page and the Bray CSV say w1 = cell body and w2 = nuclei. The
pixels say the opposite: w1 objects are small (about 770 px, count close to C, 99.9
percent inside the w2 mask) and w2 objects are large polygons (about 2500 px,
clustered into far fewer blobs than C). This adapter follows the pixels:
``NUCLEUS_STAIN = "w1"``. See compat.json.

SUBSET (the whole zip is not needed and does not fit the 1.5 GB budget as TIFFs):
every blur level (16: F = 1, 4, 7, 10, 14, 17, 20, 23, 26, 29, 32, 35, 39, 42, 45,
48) x cell counts C in {10, 31, 57, 78, 100} x samples s in {01, 02, 03}, both
stains. That is 240 fields (480 TIFFs, 15 layouts x 16 blur levels). The 15 GT
layouts are wells {C10: A03, C31: A08, C57: A14, C78: A19, C100: A24} at F1.
Members are read with HTTP range requests; the central directory CRC-32 and size of
every member are checked, and per-member SHA-256 sums go in the manifest. Pass
``--verify-archive`` to stream the whole zip through SHA-256 against the pinned sum
(downloads 1.88 GB, stores nothing).

Each field becomes ``<id>.npz`` with

* ``nuclei_image``: float32 in [0, 1], stain w1 / 255.
* ``cell_image``: float32 in [0, 1], stain w2 / 255 (synthetic cell body).
* ``ref_nuclei_foreground``: uint8 0/1, nuclei (w1) GT mask of the F1 image of the
  same layout.
* ``ref_cell_foreground``: uint8 0/1, cell-body (w2) GT mask, same source.

There are no instance labels (``ref_nuclei`` / ``ref_cells`` are not written):
touching objects share one region. Component counts in the manifest are derived.

    uv run --no-sync python build_bbbc005.py --out <dir> [--verify-archive]

License: CC0 (Anne Carpenter waived all rights to the blurred images and GT).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import struct
import zipfile
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import tifffile

BASE = "https://data.broadinstitute.org/bbbc/BBBC005"
IMAGES_NAME = "BBBC005_v1_images.zip"
IMAGES_URL = f"{BASE}/{IMAGES_NAME}"
IMAGES_BYTES = 1882973059
IMAGES_SHA256 = "9ab5e7e1d544f5b88f43b6fc8c2236ff63a0659c9ba17b850d43f290d80c6815"
# name -> (url, sha256, bytes) for the archives that are downloaded in full
ARCHIVES: dict[str, tuple[str, str, int]] = {
    "BBBC005_v1_ground_truth.zip": (
        f"{BASE}/BBBC005_v1_ground_truth.zip",
        "40edbd48e0c28e9adeb000893888c7291b28c788d1093bda7b5999753795a514",
        12158428,
    ),
    "BBBC005_results_bray.csv": (
        f"{BASE}/BBBC005_results_bray.csv",
        "095dcd8740f071aa6a8c6b821079157ae45391f9c42b41eefc94d7a761cb441f",
        2450776,
    ),
}
LICENSE = "CC0 1.0 (public domain dedication by Anne Carpenter)"
SOURCE_URL = "https://bbbc.broadinstitute.org/BBBC005"

BLUR_LEVELS = (1, 4, 7, 10, 14, 17, 20, 23, 26, 29, 32, 35, 39, 42, 45, 48)
ALL_COUNTS = (1, 5, 10, 14, 18, 23, 27, 31, 35, 40, 44, 48, 53, 57, 61, 66, 70, 74, 78, 83,
              87, 91, 96, 100)  # fmt: skip
SUBSET_COUNTS = (10, 31, 57, 78, 100)
SUBSET_SAMPLES = (1, 2, 3)
NUCLEUS_STAIN, CELL_STAIN = "w1", "w2"  # by pixel evidence; the page says the reverse
NAME = re.compile(r"SIMCEPImages_([A-P])(\d+)_C(\d+)_F(\d+)_s(\d+)_w(\d)\.TIF$")
SHIFT = 4


class RemoteZip:
    """Read ZIP members over HTTP range requests; every member is CRC-32 checked."""

    def __init__(self, url: str, size: int, timeout: int = 60) -> None:
        self.url, self.size, self.timeout = url, size, timeout
        tail = self._get(max(0, size - 65536), size - 1)
        eocd = tail.rfind(b"PK\x05\x06")
        _, _, _, _, count, cd_size, cd_offset, _ = struct.unpack(
            "<4s4H2LH", tail[eocd : eocd + 22]
        )
        if cd_offset == 0xFFFFFFFF or count == 0xFFFF:  # noqa: PLR2004
            msg = "zip64 archives are not supported"
            raise ValueError(msg)
        directory = self._get(cd_offset, cd_offset + cd_size - 1)
        self.entries: dict[str, dict] = {}
        pos = 0
        while directory[pos : pos + 4] == b"PK\x01\x02":
            fields = struct.unpack("<4s4H2HLLLHHHHHLL", directory[pos : pos + 46])
            method, crc, csize, usize, nlen, elen, comment_length, offset = (
                fields[4], fields[7], fields[8], fields[9], fields[10], fields[11],
                fields[12], fields[16],
            )  # fmt: skip
            name = directory[pos + 46 : pos + 46 + nlen].decode("utf8")
            self.entries[name] = {
                "method": method, "crc": crc, "csize": csize, "usize": usize, "offset": offset,
            }  # fmt: skip
            pos += 46 + nlen + elen + comment_length
        if len(self.entries) != count:
            msg = (
                f"central directory lists {len(self.entries)} entries, expected {count}"
            )
            raise ValueError(msg)

    def _get(self, first: int, last: int) -> bytes:
        request = Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        with urlopen(request, timeout=self.timeout) as response:
            data = response.read()
        if len(data) != last - first + 1:
            msg = f"short range read: {len(data)} of {last - first + 1} bytes"
            raise OSError(msg)
        return data

    def namelist(self) -> list[str]:
        return list(self.entries)

    def read(self, name: str) -> bytes:
        entry = self.entries[name]
        header = self._get(entry["offset"], entry["offset"] + 29)
        nlen, elen = struct.unpack("<HH", header[26:30])
        start = entry["offset"] + 30 + nlen + elen
        raw = self._get(start, start + entry["csize"] - 1) if entry["csize"] else b""
        data = raw if entry["method"] == 0 else zlib.decompress(raw, -15)
        if len(data) != entry["usize"] or zlib.crc32(data) != entry["crc"]:
            msg = f"CRC-32 or size mismatch for {name}"
            raise ValueError(msg)
        return data


def fetch(folder: Path, *, verify_archive: bool = False) -> dict[str, Path]:
    """Download the small archives and verify them; optionally hash the big zip.

    The images zip is not stored. A cut-off download is a valid prefix that only
    fails later, so every archive is checked for byte size and SHA-256.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, expected, size) in ARCHIVES.items():
        path = folder / name
        if not path.exists():
            part = path.with_suffix(path.suffix + ".part")
            with urlopen(url, timeout=120) as response:
                part.write_bytes(response.read())
            part.rename(path)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != size or digest != expected:
            path.unlink()
            msg = (
                f"{name}: got {len(data)} bytes / {digest}, pinned {size} / {expected}"
            )
            raise ValueError(msg)
        paths[name] = path
    if verify_archive:
        digest, total = hashlib.sha256(), 0
        with urlopen(IMAGES_URL, timeout=120) as response:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                total += len(chunk)
        if total != IMAGES_BYTES or digest.hexdigest() != IMAGES_SHA256:
            msg = f"{IMAGES_NAME}: got {total} bytes / {digest.hexdigest()}"
            raise ValueError(msg)
    return paths


def label4(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected components by flood fill (numpy arrays, no scipy)."""
    mask = np.asarray(mask, bool)
    rows, cols = mask.shape
    labels = np.zeros(mask.shape, np.int32)
    count = 0
    for start in zip(*np.nonzero(mask), strict=True):
        if labels[start]:
            continue
        count += 1
        labels[start] = count
        stack = [start]
        while stack:
            y, x = stack.pop()
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= ny < rows
                    and 0 <= nx < cols
                    and mask[ny, nx]
                    and not labels[ny, nx]
                ):
                    labels[ny, nx] = count
                    stack.append((ny, nx))
    return labels, count


def contrast(image: np.ndarray, mask: np.ndarray) -> float:
    return float(image[mask].mean() - image[~mask].mean())


def best_shift(
    image: np.ndarray, mask: np.ndarray, radius: int = SHIFT
) -> tuple[int, int]:
    scores = {
        (dy, dx): contrast(image, np.roll(mask, (dy, dx), (0, 1)))
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
    }
    return max(scores, key=lambda key: scores[key])


def subset_keys() -> list[tuple[int, int, int]]:
    """Sorted (cell count, blur, sample) of the exported fields."""
    return sorted(
        (c, f, s) for c in SUBSET_COUNTS for f in BLUR_LEVELS for s in SUBSET_SAMPLES
    )


def _index(names: list[str]) -> dict[tuple[int, int, int, int], tuple[str, str]]:
    found = {}
    for name in names:
        if match := NAME.search(name):
            well = match.group(1) + match.group(2)
            found[
                (
                    int(match.group(3)),
                    int(match.group(4)),
                    int(match.group(5)),
                    int(match.group(6)),
                )
            ] = (name, well)
    return found


def build_bbbc005(
    archives: dict[str, Path],
    out: Path,
    *,
    images: RemoteZip | zipfile.ZipFile | None = None,
) -> dict:
    """Write the subset. ``images`` defaults to the remote zip read by range."""
    out.mkdir(parents=True, exist_ok=True)
    if images is None:
        images = RemoteZip(IMAGES_URL, IMAGES_BYTES)
    image_index = _index(images.namelist())
    gt_zip = zipfile.ZipFile(archives["BBBC005_v1_ground_truth.zip"])
    gt_index = _index(gt_zip.namelist())
    bray = _bray_counts(archives["BBBC005_results_bray.csv"])
    wn, wc = int(NUCLEUS_STAIN[1]), int(CELL_STAIN[1])

    layouts: dict[tuple[int, int], dict] = {}
    for count, sample in sorted({(c, s) for c, _, s in subset_keys()}):
        nuc = tifffile.imread(
            io.BytesIO(gt_zip.read(gt_index[(count, 1, sample, wn)][0]))
        )
        cel = tifffile.imread(
            io.BytesIO(gt_zip.read(gt_index[(count, 1, sample, wc)][0]))
        )
        nuc, cel = nuc > 0, cel > 0
        layouts[(count, sample)] = {
            "nuc": nuc,
            "cel": cel,
            "n_nuc_comp": label4(nuc)[1],
            "n_cel_comp": label4(cel)[1],
            "nuc_inside_cel": round(float((nuc & cel).sum() / nuc.sum()), 5),
            "gt_files": [gt_index[(count, 1, sample, w)][0] for w in (wn, wc)],
        }

    fields = []
    for count, blur, sample in subset_keys():
        layout = layouts[(count, sample)]
        raw, member_sha = {}, {}
        for stain in (wn, wc):
            name, well = image_index[(count, blur, sample, stain)]
            data = images.read(name)
            raw[stain] = tifffile.imread(io.BytesIO(data))
            member_sha[name] = hashlib.sha256(data).hexdigest()
        if any(a.dtype != np.uint8 or a.shape != (520, 696) for a in raw.values()):
            msg = f"unexpected image format at C{count} F{blur} s{sample}"
            raise ValueError(msg)
        field_id = f"bbbc005_C{count:03d}_F{blur:02d}_s{sample:02d}"
        np.savez_compressed(
            out / f"{field_id}.npz",
            nuclei_image=(raw[wn] / 255.0).astype(np.float32),
            cell_image=(raw[wc] / 255.0).astype(np.float32),
            ref_nuclei_foreground=layout["nuc"].astype(np.uint8),
            ref_cell_foreground=layout["cel"].astype(np.uint8),
        )
        shifts = {
            "nuclei": best_shift(raw[wn].astype(float), layout["nuc"]),
            "cells": best_shift(raw[wc].astype(float), layout["cel"]),
        }
        fields.append(
            {
                "id": field_id,
                # One group per layout: all 16 blur levels share the same cells.
                "group": f"C{count:03d}_s{sample:02d}",
                "condition": {
                    "cell_count": count,
                    "blur_filter_size": blur,
                    "blur_level_index": BLUR_LEVELS.index(blur) + 1,
                    "blur_sigma_inferred": 0.25 * blur,
                    "in_focus": blur == 1,
                    "sample": sample,
                    "well": well,
                    "nuclei_stain_file": f"w{wn}",
                },
                "shape": [520, 696],
                "n_stated_cells": count,
                "n_gt_nuclei_components_4conn": layout["n_nuc_comp"],
                "n_gt_cell_components_4conn": layout["n_cel_comp"],
                "nuclei_mask_inside_cell_mask": layout["nuc_inside_cel"],
                "bray_detected_nuclei_cellprofiler": bray.get((count, blur, sample)),
                "stain_contrast": {
                    "nuclei": round(contrast(raw[wn].astype(float), layout["nuc"]), 2),
                    "cells": round(contrast(raw[wc].astype(float), layout["cel"]), 2),
                },
                "best_shift_yx": {k: list(v) for k, v in shifts.items()},
                "source_sha256": member_sha,
                "gt_files": layout["gt_files"],
            }
        )
    return {
        "channels": {
            "nuclei": f"{NUCLEUS_STAIN} (small objects; documented as cell body)",
            "cells": f"{CELL_STAIN} (large polygons; documented as nuclei)",
        },
        "fields": fields,
        "excluded": [],
        "references": {
            "ref_nuclei_foreground": "binary w1 GT of the F1 image of the same (C, s) layout",
            "ref_cell_foreground": "binary w2 GT of the F1 image of the same (C, s) layout",
        },
        "subset": {
            "blur_filter_sizes": list(BLUR_LEVELS),
            "cell_counts": list(SUBSET_COUNTS),
            "samples": list(SUBSET_SAMPLES),
            "n_images_read": 2 * len(fields),
        },
        "notes": (
            "No instance labels. Masks exist only for F1 and are reused for every blur "
            "level of the same layout. Component counts and the Bray counts are derived "
            "or algorithmic, not references."
        ),
    }


def _bray_counts(path: Path) -> dict[tuple[int, int, int], int]:
    """CellProfiler detected-nuclei counts from Bray et al. 2011 (algorithm output)."""
    import pandas as pd

    table = pd.read_csv(path)
    counts = {}
    for row in table.to_dict("records"):
        match = NAME.search(row["Image_FileName_Nuclei"])
        if match:
            key = (int(match.group(3)), int(match.group(4)), int(match.group(5)))
            counts[key] = int(row["Image_Count_DetectedNuclei"])
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-archive", action="store_true")
    args = parser.parse_args(argv)
    root = args.out.expanduser()
    archives = fetch(root / "archives", verify_archive=args.verify_archive)
    folder = root / "bbbc005"
    manifest = build_bbbc005(archives, folder)
    manifest.update(
        {
            "dataset": "bbbc005",
            "license": LICENSE,
            "source_url": SOURCE_URL,
            "pixel_size_um": None,
            "archives_sha256": {
                **{k: v[1] for k, v in ARCHIVES.items()},
                IMAGES_NAME: IMAGES_SHA256,
            },
        }
    )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    print(f"bbbc005: {len(manifest['fields'])} fields -> {folder}")


if __name__ == "__main__":
    main()
