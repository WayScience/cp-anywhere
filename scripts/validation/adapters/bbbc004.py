"""Build the BBBC004 synthetic-overlap benchmark (SIMCEP) in cell-benchmark layout.

BBBC004 has five subsets of 20 images (950 x 950, 8-bit, one stain) with 300
objects per image. The subsets differ only in the overlap and clustering
probability: 0, 0.15, 0.3, 0.45, 0.6. The only ground truth is a binary
foreground mask (stored as RGB TIFF; the mask is in the BLUE channel only) and
the stated count of 300 objects. **No instance labels exist**: overlapping
objects share one connected region and cannot be separated, so instance F1 is
not supported. Supported tasks are foreground segmentation, counting, and image
quality / robustness-to-clustering sweeps.

Each field becomes ``<id>.npz`` with

* ``nuclei_image``: float32 in [0, 1] (uint8 / 255). The set has a single stain,
  used here as the object image. It is not necessarily a nuclear stain.
* ``ref_nuclei_foreground``: uint8 0/1 (human-free: SIMCEP renders the mask).

There is no ``cell_image``, ``ref_cells`` or ``ref_nuclei``. The manifest records
the 4-connected component count per mask (derived, not a reference) and the lower
bound on objects that merge or vanish (300 minus components).

    uv run --no-sync python build_bbbc004.py --out <dir> [--checks]

Archives are downloaded to ``<out>/archives`` (about 135 MB), verified against
pinned SHA-256 sums and sizes, and kept. License: CC BY-NC-SA 3.0 (non-commercial,
share alike): do not redistribute the arrays.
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

BASE = "https://data.broadinstitute.org/bbbc/BBBC004"
LEVELS = {"000": 0.0, "015": 0.15, "030": 0.30, "045": 0.45, "060": 0.60}
# name -> (url, sha256, bytes)
ARCHIVES: dict[str, tuple[str, str, int]] = {
    "BBBC004_v1_000_images.zip": (
        f"{BASE}/BBBC004_v1_000_images.zip",
        "9156756acddba4888f2bfa7097fe1fc5286bc84f7ad9dcf2b7cde6024856aec7",
        13034200,
    ),
    "BBBC004_v1_000_foreground.zip": (
        f"{BASE}/BBBC004_v1_000_foreground.zip",
        "cdc55860766a4bbe2c8af0d267f51bace9dc14d73bf39cf1419741b06c872d32",
        479591,
    ),
    "BBBC004_v1_015_images.zip": (
        f"{BASE}/BBBC004_v1_015_images.zip",
        "55ca377601025da5811ebf9b71500f38b83017f015a21ee015b86a6acf43d3b5",
        12871058,
    ),
    "BBBC004_v1_015_foreground.zip": (
        f"{BASE}/BBBC004_v1_015_foreground.zip",
        "a7f14154e3e49b3bc3ca21e0f65835376d11947de01d64d8df1bb23deea8d45a",
        449750,
    ),
    "BBBC004_v1_030_images.zip": (
        f"{BASE}/BBBC004_v1_030_images.zip",
        "d1a337ac0aab071bfbd657da8892c9d29b1948a746990c631a5090cc01c04154",
        12938287,
    ),
    "BBBC004_v1_030_foreground.zip": (
        f"{BASE}/BBBC004_v1_030_foreground.zip",
        "67c2414432c572f02cff713d063be5753f2a01f640bfaebb11692c0238fc6463",
        442780,
    ),
    "BBBC004_v1_045_images.zip": (
        f"{BASE}/BBBC004_v1_045_images.zip",
        "b07cfe9073801bce8e06a264d51327d757643c786f96a87126933dac45759bb1",
        12813319,
    ),
    "BBBC004_v1_045_foreground.zip": (
        f"{BASE}/BBBC004_v1_045_foreground.zip",
        "78d07d3fba3f3224e2575924a592c3734ddcc4dc38e69941f328e3e2ce2d8199",
        430717,
    ),
    "BBBC004_v1_060_images.zip": (
        f"{BASE}/BBBC004_v1_060_images.zip",
        "77b61446790bb3b872c9915ca2db59f3b2bc295f8efd58ff040836216a1dce4a",
        12651758,
    ),
    "BBBC004_v1_060_foreground.zip": (
        f"{BASE}/BBBC004_v1_060_foreground.zip",
        "3388dd9d83e2739ab2776a36fb535cd3a775962cf6077c1a6bc01671bbe33704",
        410256,
    ),
}
LICENSE = "CC BY-NC-SA 3.0 Unported (Pekka Ruusuvuori): non-commercial, share alike"
SOURCE_URL = "https://bbbc.broadinstitute.org/BBBC004"
STATED_COUNT = 300
SHIFT = 4


def fetch(folder: Path) -> dict[str, Path]:
    """Download missing archives; check byte size and SHA-256 of every one.

    A size check is needed because a cut-off download is a valid prefix that only
    fails later. Partial files are removed, never kept.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, expected, size) in ARCHIVES.items():
        path = folder / name
        if not path.exists():
            part = path.with_suffix(".part")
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
    """Mean stain under the mask minus mean stain outside it."""
    return float(image[mask].mean() - image[~mask].mean())


def best_shift(
    image: np.ndarray, mask: np.ndarray, radius: int = SHIFT
) -> tuple[int, int]:
    """Integer (dy, dx) in +-radius that maximizes contrast of the rolled mask."""
    scores = {
        (dy, dx): contrast(image, np.roll(mask, (dy, dx), (0, 1)))
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
    }
    return max(scores, key=lambda key: scores[key])


def build_bbbc004(
    archives: dict[str, Path], out: Path, *, checks: bool = False
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    fields: list[dict] = []
    for code, probability in LEVELS.items():
        with (
            zipfile.ZipFile(archives[f"BBBC004_v1_{code}_images.zip"]) as images,
            zipfile.ZipFile(archives[f"BBBC004_v1_{code}_foreground.zip"]) as fgs,
        ):
            number = {
                int(m.group(1)): name
                for name in images.namelist()
                if (m := re.search(r"/(\d+)GRAY\.tif$", name))
            }
            fg_number = {
                int(m.group(1)): name
                for name in fgs.namelist()
                if (m := re.search(r"/(\d+)\.tif$", name))
            }
            if sorted(number) != list(range(1, 21)) or sorted(fg_number) != sorted(
                number
            ):
                msg = f"overlap {code}: image and foreground numbering differ"
                raise ValueError(msg)
            for index in sorted(number):
                raw = tifffile.imread(io.BytesIO(images.read(number[index])))
                fg_rgb = tifffile.imread(io.BytesIO(fgs.read(fg_number[index])))
                # The mask is stored as RGB with the signal in blue only.
                foreground = (fg_rgb.max(axis=-1) > 0).astype(np.uint8)
                field_id = f"bbbc004_o{code}_i{index:02d}"
                np.savez_compressed(
                    out / f"{field_id}.npz",
                    nuclei_image=(raw / 255.0).astype(np.float32),
                    ref_nuclei_foreground=foreground,
                )
                _, n_components = label4(foreground)
                entry = {
                    "id": field_id,
                    "group": f"overlap_{code}",
                    "condition": {
                        "overlap_probability": probability,
                        "subset_code": code,
                        "image_index": index,
                    },
                    "shape": list(foreground.shape),
                    "n_stated_objects": STATED_COUNT,
                    "n_fg_components_4conn": n_components,
                    "n_objects_lost_to_merging_lower_bound": STATED_COUNT
                    - n_components,
                    "foreground_fraction": round(float(foreground.mean()), 5),
                    "source_files": [number[index], fg_number[index]],
                }
                if checks:
                    mask = foreground.astype(bool)
                    entry["stain_contrast"] = round(
                        contrast(raw.astype(float), mask), 2
                    )
                    entry["best_shift_yx"] = list(best_shift(raw.astype(float), mask))
                fields.append(entry)
    return {
        "channels": {
            "nuclei": "single SIMCEP stain (object image, not a verified nuclear stain)"
        },
        "fields": fields,
        "excluded": [],
        "references": {
            "ref_nuclei_foreground": "binary SIMCEP foreground mask (0/1), blue channel of the RGB TIFF"
        },
        "notes": (
            "No instance labels. Each image has 300 objects (stated), but overlapping "
            "objects form one connected region, so instance F1 is unsupported. The "
            "component counts are derived by 4-connectivity and are not references."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--checks", action="store_true", help="add contrast and shift checks"
    )
    args = parser.parse_args(argv)
    root = args.out.expanduser()
    archives = fetch(root / "archives")
    folder = root / "bbbc004"
    manifest = build_bbbc004(archives, folder, checks=args.checks)
    manifest.update(
        {
            "dataset": "bbbc004",
            "license": LICENSE,
            "source_url": SOURCE_URL,
            "pixel_size_um": None,
            "archives_sha256": {k: v[1] for k, v in ARCHIVES.items()},
        }
    )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    print(f"bbbc004: {len(manifest['fields'])} fields -> {folder}")


if __name__ == "__main__":
    main()
