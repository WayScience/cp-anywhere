"""Build a single-cell report from a table of image files.

Usage: python build_report.py SAMPLES.csv --output dist/report [options]

SAMPLES.csv has one row per image set and these columns (paths are relative to
the CSV):

    image_id       a unique name for the image set
    labels         the label image for the objects to show (.npy, .tif, .png)
    image:<name>   one column per channel, for example image:DNA, image:Actin
    meta:<name>    any number of columns of metadata, for example meta:well

Each image set is measured with cp-anywhere, then the report is written. Copy
this file next to your data and change what you need: it is a starting point,
not a fixed interface.
"""

import argparse
import csv
import sys
from pathlib import Path

import cp_anywhere as cp
from cp_anywhere.api import FAMILIES as KNOWN_FAMILIES

FAMILIES = ("image_intensity", "object_intensity", "object_size_shape")


def read_fields(
    table: Path, scope: str, families: tuple[str, ...]
) -> list[cp.ReportField]:
    """Measure every row of ``table`` and pair it with its files."""
    fields = []
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit(f"{table} has no rows")
    for number, row in enumerate(rows, start=2):
        try:
            image_id, labels = row["image_id"], row["labels"]
        except KeyError as error:
            raise SystemExit(f"{table}: missing column {error}") from error
        images = {
            key.removeprefix("image:"): table.parent / value
            for key, value in row.items()
            if key.startswith("image:") and value
        }
        if not images:
            raise SystemExit(f"{table} line {number}: no image:<channel> columns")
        objects = {scope: table.parent / labels}
        loaded = {name: cp.load_array(path) for name, path in images.items()}
        result = cp.measure(
            loaded,
            {scope: cp.load_array(objects[scope])},
            image_id=image_id,
            families=families,
        )
        metadata = {
            key.removeprefix("meta:"): value
            for key, value in row.items()
            if key.startswith("meta:")
        }
        fields.append(cp.ReportField(result, images, objects, metadata))
    return fields


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, build the report and print where it is."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("samples", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Single-cell report")
    parser.add_argument("--scope", default="Nuclei", help="name of the object set")
    parser.add_argument("--family", action="append", choices=KNOWN_FAMILIES)
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--max-objects", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--projection", choices=("pca", "umap"), default="pca")
    parser.add_argument(
        "--setting",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a setting used to make the data, shown on the page (repeatable)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    settings = dict(item.split("=", 1) for item in args.setting if "=" in item)
    if len(settings) != len(args.setting):
        parser.error("--setting needs NAME=VALUE")
    families = tuple(args.family) if args.family else FAMILIES
    options = cp.ReportOptions(
        title=args.title,
        scope=args.scope,
        crop_size=args.crop_size,
        max_objects=args.max_objects,
        seed=args.seed,
        projection=args.projection,
        overwrite=args.overwrite,
        settings={"Measurements": "cp-anywhere " + ", ".join(families), **settings},
    )
    try:
        built = cp.build_single_cell_report(
            read_fields(args.samples, args.scope, families), args.output, options
        )
    except (ValueError, ImportError) as error:
        print(f"Report not built: {error}", file=sys.stderr)
        return 1
    print(f"{built.objects} objects from {built.images} images, {built.bytes} bytes")
    print(built.path.resolve() / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
