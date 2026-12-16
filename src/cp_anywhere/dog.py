"""Optional whole-image DoG quality features, run through the external dogscope package.

`DoGScope <https://github.com/WayScience/DoGScope>`_ finds blob-like
structures with the difference-of-Gaussians extrema search of the
Scale-Invariant Feature Transform (SIFT) and summarizes them into
whole-image columns: how many bright and dark blobs were found, how
dense they are, their mean response and scale, and how evenly they
spread across the image. That makes it a whole-image feature family for
image quality assessment -- it needs no object labels and runs on plain
2D channel images, before or instead of segmentation.

This module is a thin adapter. It sends each channel to dogscope and
packs the returned columns into a
:class:`cp_anywhere.MeasurementResult` under the ``"Image"`` scope, so
the DoG family lands in the same tables as every other family --
:meth:`to_sqlite`, :meth:`to_duckdb`, :meth:`to_parquet`, and
:meth:`rows` all work unchanged. To combine it with other families,
update the image features of an existing result::

    dog = measure_dog(images, image_id="PLATE01_A01_f1")
    result.features.setdefault("Image", {}).update(dog.features["Image"])

The package is an optional dependency. Install it with the extra
``pip install "cp-anywhere[dogscope]"``; without it, :func:`measure_dog`
raises an ``ImportError`` that names the extra. These features are
dogscope's own, not CellProfiler measurements, and carry no
CellProfiler-parity claim. Column names keep dogscope's own
convention (``DoG_<Measure>_<ImageName>``, such as
``DoG_BrightBlobCount_DNA``) unchanged.

The blob detector is SIFT's: D. G. Lowe, "Distinctive image features
from scale-invariant keypoints", International Journal of Computer
Vision 60(2), 91-110, 2004, doi:10.1023/B:VISI.0000029664.99615.94,
and D. G. Lowe, "Object recognition from local scale-invariant
features", ICCV 1999, doi:10.1109/ICCV.1999.790410 -- cite them when
you use these features.

Python only: this family calls the external package directly and has no
Rust core or WASM port. It is a named exception to the project's
cross-compatibility rule, chosen because the feature source is itself
a separate Python package.

Usage::

    from cp_anywhere import measure_dog

    dog = measure_dog({"DNA": dna_image, "Actin": actin_image})
    count = dog.features["Image"]["DoG_BrightBlobCount_DNA"]
    dog.to_sqlite("quality.sqlite")
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .api import MeasurementResult

if TYPE_CHECKING:
    from collections.abc import Mapping

    import dogscope

__all__ = ["measure_dog"]

_INSTALL_HINT = (
    "measure_dog needs the external dogscope package, an optional "
    "dependency. Install it with \"pip install 'cp-anywhere[dogscope]'\" "
    '(or "uv sync --group extras" inside a checkout).'
)


def measure_dog(
    images: Mapping[str, object],
    settings: dogscope.Settings | None = None,
    references: Mapping[str, dogscope.Reference] | None = None,
    *,
    scale_columns: bool = False,
    image_id: str = "",
) -> MeasurementResult:
    """Measure dogscope's whole-image DoG quality features for one field.

    ``images`` maps channel names to 2D arrays. ``settings`` is an
    optional :class:`dogscope.Settings`; ``references`` optionally maps
    channel names to :class:`dogscope.Reference` spectra fit from
    acceptable images, which adds Jensen-Shannon distance columns.
    ``scale_columns`` additionally reports one blob count per scale.
    Every other input rule (2D shape, minimum image side for the
    octave count, finite values) is dogscope's own and raises its own
    errors.

    The result's ``"Image"`` scope holds the ``DoG_<Measure>_<ImageName>``
    columns as plain floats; there are no per-object scopes.
    """
    if not images:
        raise ValueError("images must name at least one channel")

    try:
        import dogscope
    except ImportError as error:
        raise ImportError(_INSTALL_HINT) from error

    columns = dogscope.measure(
        {name: np.asarray(value) for name, value in images.items()},
        settings=settings,
        references=references,
        scale_columns=scale_columns,
    )
    return MeasurementResult(
        image_id=image_id,
        features={"Image": dict(columns)},
        object_ids={},
        relationships=[],
    )
