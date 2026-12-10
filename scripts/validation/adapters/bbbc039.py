"""Build BBBC039 (U2OS nuclei, Hoechst, 200 fields) for CP Anywhere.

BBBC039 (Caicedo et al. 2019, CC0) has 200 single-channel 520x696 TIFF images
(12-bit data in uint16) of Hoechst-stained U2OS nuclei and one PNG mask per
image with about 23,600 manually annotated nuclei. The PNG is RGBA. Only the
red channel carries data, with values 0 to 3. Value 0 is background. Touching
nuclei always get different values (a graph colouring), so the instances come
back as the connected components of each value, not of the whole foreground.
This is the published recipe (skimage.morphology.label, which is
8-connected). The instances are therefore *derived*, not stored.

Each field becomes ``<id>.npz`` with ``nuclei_image`` (float32; raw / 4095,
the 12-bit maximum), ``ref_nuclei`` (int32, derived instances) and
``ref_nuclei_foreground`` (uint8, red channel > 0), plus ``manifest.json``.
The published training / validation / test lists are kept as ``group``.
There is no cell stain and no whole-cell annotation, so ``cell_image`` and
``ref_cells`` are never written.

    uv run --no-sync python build_bbbc039.py --out <folder>

Archives go to ``<out>/archives`` and are checked against the pinned SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import tifffile
from PIL import Image

BASE = "https://data.broadinstitute.org/bbbc/BBBC039"
ARCHIVES = {
    "bbbc039": {
        "images.zip": (
            f"{BASE}/images.zip",
            "6f30a5d4fe38c928ded972704f085975f8dc0d65d9aa366df00e5a9d449fddd7",
        ),
        "masks.zip": (
            f"{BASE}/masks.zip",
            "f9e6043d8ca56344a4886f96a700d804d6ee982f31e2b2cd3194af2a053c2710",
        ),
        "metadata.zip": (
            f"{BASE}/metadata.zip",
            "a2c1f900bed9ba92a99553efd4c2ae98598433691c7401d818653ab61110deb2",
        ),
    }
}
LICENSES = {"bbbc039": "CC0 1.0 (public domain dedication)"}
SOURCES = {"bbbc039": "https://bbbc.broadinstitute.org/BBBC039"}
CITATION = (
    "Caicedo JC et al. Evaluation of deep learning strategies for nucleus "
    "segmentation in fluorescence images. Cytometry A 95:952 (2019). "
    "Ljosa V, Sokolnicki KL, Carpenter AE. Nature Methods 9:637 (2012)."
)
BIT_MAX = 4095  # 12-bit camera data stored in uint16; verified against every image
SPLIT_FILES = {
    "training": "metadata/training.txt",
    "validation": "metadata/validation.txt",
    "test": "metadata/test.txt",
}
NEIGHBOURS_8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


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


def label_by_value(mask: np.ndarray, connectivity: int = 8) -> np.ndarray:
    """Label connected pixels that share one non-zero value (int32, 1..n).

    BBBC039 gives touching nuclei different values, so this separates them.
    """
    rows, cols = mask.shape
    out = np.zeros(mask.shape, dtype=np.int32)
    offsets = NEIGHBOURS_8 if connectivity == 8 else NEIGHBOURS_8[:4]  # noqa: PLR2004
    next_label = 0
    for start in zip(*np.nonzero(mask), strict=True):
        if out[start]:
            continue
        next_label += 1
        value = mask[start]
        out[start] = next_label
        stack = [start]
        while stack:
            y, x = stack.pop()
            for dy, dx in offsets:
                ny, nx = y + dy, x + dx
                if (
                    0 <= ny < rows
                    and 0 <= nx < cols
                    and not out[ny, nx]
                    and mask[ny, nx] == value
                ):
                    out[ny, nx] = next_label
                    stack.append((ny, nx))
    return out


def _lines(text: str) -> list[str]:
    return [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]


def _plates(text: str) -> dict[str, int]:
    out = {}
    for line in _lines(text):
        name, plate = line.rsplit(",", 1)
        out[name] = int(plate)
    return out


def build_bbbc039(archives: dict[str, Path], out: Path) -> dict:
    fields, excluded = [], []
    with (
        zipfile.ZipFile(archives["images.zip"]) as images,
        zipfile.ZipFile(archives["masks.zip"]) as masks,
        zipfile.ZipFile(archives["metadata.zip"]) as meta,
    ):
        splits = {
            group: _lines(meta.read(path).decode())
            for group, path in SPLIT_FILES.items()
        }
        plates = _plates(meta.read("metadata/filenames_and_plates.csv").decode())
        group_of = {name: group for group, names in splits.items() for name in names}
        stems = sorted(
            Path(n).stem
            for n in images.namelist()
            if n.endswith(".tif") and "__MACOSX" not in n
        )
        for stem in stems:
            png = f"{stem}.png"
            if png not in group_of:
                excluded.append({"id": stem, "reason": "not in any published split"})
                continue
            image = tifffile.imread(io.BytesIO(images.read(f"images/{stem}.tif")))
            rgba = np.asarray(
                Image.open(io.BytesIO(masks.read(f"masks/{png}"))).convert("RGBA")
            )
            if image.shape != rgba.shape[:2] or image.max() > BIT_MAX:
                excluded.append({"id": stem, "reason": "shape or bit-depth mismatch"})
                continue
            colour = rgba[..., 0]
            labels = label_by_value(colour)
            area = np.bincount(labels.ravel())[1:]
            name_match = re.match(r"IXMtest_([A-P]\d\d)_s(\d)_w1", stem)
            if name_match is None:
                raise ValueError(f"unexpected image name {stem}")
            well, site = name_match.groups()
            np.savez_compressed(
                out / f"{stem}.npz",
                nuclei_image=(image.astype(np.float64) / BIT_MAX).astype(np.float32),
                ref_nuclei=labels,
                ref_nuclei_foreground=(colour > 0).astype(np.uint8),
            )
            fields.append(
                {
                    "id": stem,
                    "group": group_of[png],
                    "condition": {
                        "well": well,
                        "row": well[0],
                        "column": int(well[1:]),
                        "site": int(site),
                        "bbbc022_plate": plates.get(png),
                        "stain": "Hoechst",
                        "modality": "fluorescence",
                        "cell_line": "U2OS",
                        "bit_depth": 12,
                        "shape": list(image.shape),
                    },
                    "n_ref_nuclei": int(labels.max()),
                    "median_area_px": float(np.median(area)) if area.size else 0.0,
                    "shape": list(image.shape),
                }
            )
    return {
        "channels": {"nuclei": "Hoechst (DNA), 12-bit in uint16"},
        "splits": {g: len(v) for g, v in splits.items()},
        "fields": fields,
        "excluded": excluded,
        "reference_provenance": {
            "ref_nuclei": "derived: 8-connected components of each mask value",
            "ref_nuclei_foreground": "human mask, red channel > 0",
        },
        "notes": (
            "nuclei_image = raw / 4095 (12-bit maximum), not raw / 65535. Instances "
            "are derived: the PNG red channel is a 3-colour code in which touching "
            "nuclei differ, so same-colour 8-connected pixels form one nucleus. "
            "The compound is not in the package: the metadata only gives well, site "
            "and BBBC022 plate. No cell stain, cell mask or cytoplasm mask exists."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.out.expanduser()
    archives = fetch("bbbc039", root / "archives")
    folder = root / "bbbc039"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = build_bbbc039(archives, folder)
    manifest.update(
        {
            "dataset": "bbbc039",
            "license": LICENSES["bbbc039"],
            "source_url": SOURCES["bbbc039"],
            "citation": CITATION,
            "pixel_size_um": None,
            "archives_sha256": {
                key: digest for key, (_, digest) in ARCHIVES["bbbc039"].items()
            },
        }
    )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    print(f"bbbc039: {len(manifest['fields'])} fields -> {folder}")


if __name__ == "__main__":
    main()
