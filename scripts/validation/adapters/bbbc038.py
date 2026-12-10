"""Build BBBC038 (Kaggle 2018 Data Science Bowl) for CP Anywhere.

BBBC038 (CC0) has three published sets:

* ``stage1_train``: 670 images with one PNG mask per nucleus (29,461 masks).
* ``stage1_test``: 65 images. The masks are the run-length rows of
  ``stage1_solution.csv`` (the hidden stage 1 answers, all ``Public``).
* ``stage2_test_final``: 3,019 images. Only the 106 rows of images marked
  ``Private`` in ``stage2_solution_final.csv`` have annotations. The other
  2,913 images are ``Ignored`` decoys with a dummy ``1 1`` mask: they were never
  scored and have no reference, so they are listed in ``excluded`` and not written.

The images are mixed: grey and colour fluorescence, bright-field and
purple-stained histology, many sizes. Nothing per image says which, so
``modality`` is a *heuristic* from pixel statistics (grey or colour, dark or
bright background). Dark nuclei on a bright background (``bright_background``
modalities) are inverted (1 - luminance) so that ``nuclei_image`` always has
bright nuclei. That is a stand-in, not a nuclear stain; filter on ``modality``.

Each field becomes ``<id>.npz`` with ``nuclei_image`` (float32 in [0, 1]),
``ref_nuclei`` (int32; one label per annotated nucleus; stage 1 train labels
follow sorted mask-file names, the others follow the CSV row order) and
``ref_nuclei_foreground`` (uint8, ``ref_nuclei > 0``, derived).
There is no cell stain and no whole-cell annotation, so ``cell_image`` and
``ref_cells`` are never written.

    uv run --no-sync python build_bbbc038.py --out <folder>

The published splits are kept as ``group``. No image is moved between splits.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from PIL import Image

BASE = "https://data.broadinstitute.org/bbbc/BBBC038"
ARCHIVES = {
    "bbbc038": {
        "stage1_train.zip": (
            f"{BASE}/stage1_train.zip",
            "dcb6edc2690f137406638b2309581a71522c4dff19157d118453b448dcddcb68",
        ),
        "stage1_test.zip": (
            f"{BASE}/stage1_test.zip",
            "c097954151884341448a5c77aab21f581815ad9cad203ff2ff38d6947c9f0733",
        ),
        "stage2_test_final.zip": (
            f"{BASE}/stage2_test_final.zip",
            "db2a2d1d7ae98a650a500b2e2c74355813ea887b4c90d5a75052f0deeffc9c6c",
        ),
        "stage1_train_labels.csv": (
            f"{BASE}/stage1_train_labels.csv",
            "0218e99f70dffd145f8a3b16322fc18e19321cd446542affb912aaac3814458d",
        ),
        "stage1_solution.csv": (
            f"{BASE}/stage1_solution.csv",
            "b697d9ae093d72079f45adea7e9823204d3f67dd5ab657f68ce86ab988fc32f9",
        ),
        "stage2_solution_final.csv": (
            f"{BASE}/stage2_solution_final.csv",
            "5e2181c10c4567c059f5b02ebe9def3c977ce13a8969762449739b7884c87b42",
        ),
        "metadata.xlsx": (
            f"{BASE}/metadata.xlsx",
            "3ebf48d0b562a8044854d64b3675cf35d49b6e9e84f34346184236130ac40be9",
        ),
    }
}
LICENSES = {"bbbc038": "CC0 1.0 (public domain dedication)"}
SOURCES = {"bbbc038": "https://bbbc.broadinstitute.org/BBBC038"}
CITATION = (
    "Caicedo JC et al. Nucleus segmentation across imaging experiments: the 2018 "
    "Data Science Bowl. Nature Methods 16:1247 (2019). "
    "Ljosa V, Sokolnicki KL, Carpenter AE. Nature Methods 9:637 (2012)."
)
GRAY_SPREAD = 8 / 255  # channel spread that still counts as grey
GRAY_FRACTION = 0.99  # share of pixels that must be grey for a grey image
BRIGHT_BACKGROUND = 0.5  # grey images: median luminance above this means dark-on-bright
COLOR_BACKGROUND = 0.2  # colour images: tissue stains have mid-tone backgrounds
IGNORED = "Ignored"


def fetch(dataset: str, folder: Path, attempts: int = 6) -> dict[str, Path]:
    """Download missing archives (resumable) and verify every pinned SHA-256."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, expected) in ARCHIVES[dataset].items():
        path = folder / name
        for attempt in range(attempts):
            if (
                path.exists()
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected
            ):
                break
            have = path.stat().st_size if path.exists() else 0
            request = Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            try:
                with urlopen(request, timeout=60) as response:
                    mode = "ab" if response.status == 206 else "wb"  # noqa: PLR2004
                    with path.open(mode) as handle:
                        while chunk := response.read(1 << 20):
                            handle.write(chunk)
            except OSError:
                time.sleep(2 * (attempt + 1))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            msg = f"{name}: SHA-256 {digest} does not match the pinned {expected}"
            raise ValueError(msg)
        paths[name] = path
    return paths


def rle_decode(text: str, height: int, width: int) -> np.ndarray:
    """Kaggle run-length decode: 1-based, column-major."""
    flat = np.zeros(height * width, dtype=bool)
    numbers = [int(x) for x in str(text).split()]
    for start, length in zip(numbers[0::2], numbers[1::2], strict=True):
        flat[start - 1 : start - 1 + length] = True
    return flat.reshape((width, height)).T


def compose(masks: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """Stack boolean masks into one int32 label image and count overlap pixels.

    Label k is the k-th mask in the given order. Where masks overlap the earlier
    label is kept, and the overlap is counted so the caller can report it.
    """
    labels = np.zeros(masks[0].shape, dtype=np.int32)
    overlap = 0
    for index, mask in enumerate(masks, start=1):
        taken = labels > 0
        overlap += int((mask & taken).sum())
        labels[mask & ~taken] = index
    return labels, overlap


def to_rgb(image: Image.Image) -> tuple[np.ndarray, str]:
    """Return float64 RGB in [0, 1] and a note on the source mode."""
    array = np.asarray(image)
    if array.ndim == 2:  # noqa: PLR2004
        scale = float(np.iinfo(array.dtype).max)
        grey = array.astype(np.float64) / scale
        return np.stack([grey] * 3, axis=-1), f"{image.mode} grey"
    scale = float(np.iinfo(array.dtype).max)
    return array[..., :3].astype(np.float64) / scale, image.mode


def classify(rgb: np.ndarray) -> dict:
    """Heuristic modality from pixels only (no labels used)."""
    luminance = rgb @ np.array([0.299, 0.587, 0.114])
    spread = rgb.max(axis=-1) - rgb.min(axis=-1)
    grey = float((spread <= GRAY_SPREAD).mean()) >= GRAY_FRACTION
    limit = BRIGHT_BACKGROUND if grey else COLOR_BACKGROUND
    bright = float(np.median(luminance)) > limit
    if grey and not bright:
        modality, image = "fluorescence_gray", luminance
    elif grey:
        modality, image = "brightfield_gray_bright_background", 1.0 - luminance
    elif not bright:
        modality, image = "fluorescence_color", rgb.max(axis=-1)
    else:
        modality, image = "histology_color_bright_background", 1.0 - luminance
    return {
        "modality": modality,
        "inverted": bright,
        "image": np.clip(image, 0.0, 1.0).astype(np.float32),
        "median_luminance": float(np.median(luminance)),
    }


def _field(
    group: str,
    image_id: str,
    image: Image.Image,
    labels: np.ndarray,
    extra: dict[str, Any],
    out: Path,
) -> dict:
    rgb, mode = to_rgb(image)
    info = classify(rgb)
    np.savez_compressed(
        out / f"{image_id}.npz",
        nuclei_image=info["image"],
        ref_nuclei=labels,
        ref_nuclei_foreground=(labels > 0).astype(np.uint8),
    )
    height, width = labels.shape
    return {
        "id": image_id,
        "group": group,
        "condition": {
            "modality": info["modality"],
            "modality_is_heuristic": True,
            "inverted_to_make_nuclei_bright": info["inverted"],
            "source_mode": mode,
            "height": height,
            "width": width,
            "size": f"{height}x{width}",
            "median_luminance": round(info["median_luminance"], 4),
        },
        "n_ref_nuclei": int(labels.max()),
        "shape": [height, width],
        **extra,
    }


def build_bbbc038(archives: dict[str, Path], out: Path) -> dict:
    fields, excluded = [], []
    overlap_total = 0
    # stage1_train: one PNG per nucleus, (labelled in sorted file-name order)
    labels_csv = pd.read_csv(archives["stage1_train_labels.csv"])
    with zipfile.ZipFile(archives["stage1_train.zip"]) as zipped:
        masks_of: dict[str, list[str]] = {}
        for name in zipped.namelist():
            parts = name.split("/")
            if len(parts) == 3 and parts[1] == "masks" and parts[2]:  # noqa: PLR2004
                masks_of.setdefault(parts[0], []).append(name)
        for image_id in sorted(masks_of):
            image = Image.open(
                io.BytesIO(zipped.read(f"{image_id}/images/{image_id}.png"))
            )
            masks = [
                np.asarray(Image.open(io.BytesIO(zipped.read(n))).convert("L")) > 0
                for n in sorted(masks_of[image_id])
            ]
            labels, overlap = compose(masks)
            overlap_total += overlap
            fields.append(
                _field(
                    "stage1_train",
                    image_id,
                    image,
                    labels,
                    {
                        "n_mask_files": len(masks),
                        "n_csv_rows": int((labels_csv.ImageId == image_id).sum()),
                        "overlap_px": overlap,
                    },
                    out,
                )
            )
    # stage1_test and stage2: RLE rows of the published solution files
    for group, zip_name, csv_name in (
        ("stage1_test", "stage1_test.zip", "stage1_solution.csv"),
        ("stage2_test_final", "stage2_test_final.zip", "stage2_solution_final.csv"),
    ):
        solution = pd.read_csv(archives[csv_name])
        with zipfile.ZipFile(archives[zip_name]) as zipped:
            for image_id, rows in solution.groupby("ImageId", sort=True):
                usage = str(rows.Usage.iloc[0])
                if usage == IGNORED:
                    excluded.append(
                        {
                            "id": image_id,
                            "group": group,
                            "reason": "stage 2 Ignored decoy: not scored, no reference",
                        }
                    )
                    continue
                image = Image.open(
                    io.BytesIO(zipped.read(f"{image_id}/images/{image_id}.png"))
                )
                height, width = int(rows.Height.iloc[0]), int(rows.Width.iloc[0])
                if (image.height, image.width) != (height, width):
                    excluded.append(
                        {
                            "id": image_id,
                            "group": group,
                            "reason": "image and solution size differ",
                        }
                    )
                    continue
                masks = [rle_decode(t, height, width) for t in rows.EncodedPixels]
                labels, overlap = compose(masks)
                overlap_total += overlap
                fields.append(
                    _field(
                        group,
                        str(image_id),
                        image,
                        labels,
                        {
                            "usage": usage,
                            "n_csv_rows": len(masks),
                            "overlap_px": overlap,
                        },
                        out,
                    )
                )
    return {
        "channels": {"nuclei": "mixed: see condition.modality (heuristic)"},
        "groups": dict(Counter(f["group"] for f in fields)),
        "fields": fields,
        "excluded": excluded,
        "overlap_px_total": overlap_total,
        "reference_provenance": {
            "ref_nuclei": "human instance masks (one mask per nucleus); labels follow sorted mask-file names (train) or CSV row order (test)",
            "ref_nuclei_foreground": "derived: ref_nuclei > 0",
        },
        "notes": (
            "Mixed modalities. nuclei_image of dark-on-bright images is 1 - luminance. "
            "Stage 2 keeps only the 106 Private images; 2,913 Ignored decoys have no "
            "reference and are not written. Where annotation masks overlap, the earlier "
            "mask keeps the pixels. No cell stain, cell mask or cytoplasm mask exists."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.out.expanduser()
    archives = fetch("bbbc038", root / "archives")
    folder = root / "bbbc038"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = build_bbbc038(archives, folder)
    manifest.update(
        {
            "dataset": "bbbc038",
            "license": LICENSES["bbbc038"],
            "source_url": SOURCES["bbbc038"],
            "citation": CITATION,
            "pixel_size_um": None,
            "archives_sha256": {
                key: digest for key, (_, digest) in ARCHIVES["bbbc038"].items()
            },
        }
    )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    print(f"bbbc038: {len(manifest['fields'])} fields -> {folder}")


if __name__ == "__main__":
    main()
