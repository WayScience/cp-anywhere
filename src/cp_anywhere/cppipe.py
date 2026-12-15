"""Import real CellProfiler ``.cppipe`` pipeline files, translating the
settings of every module ``cp_anywhere`` implements
(``IdentifyPrimaryObjects``, ``MeasureImageIntensity``,
``MeasureObjectIntensity``, ``MeasureObjectNeighbors``) into this
project's own configuration -- not a full pipeline execution engine.

The ``.cppipe`` text format (header lines, then one block per module:
``ModuleName:[attr:'val'|...]`` followed by indented, strictly
*positional* ``Label:Value`` setting lines -- the label text is
decorative and discarded, exactly as real CellProfiler's own loader
discards it) was reverse-engineered **from the real serializer**
(``cellprofiler_core.pipeline.io._v5.dump``, the pinned 4.2.8 source),
not guessed: every field order, separator, and value encoding below
was confirmed by generating real pipeline files with the pinned
CellProfiler oracle and reading their literal text. See
``spec/cppipe-compatibility.md`` for the full settings-mapping table
and every explicit gap.

This module has **no CellProfiler dependency** -- replicating that
would require re-implementing CellProfiler's own per-module
``upgrade_settings`` version-migration chains (years of legacy-format
branches per module), which is explicitly out of scope. Instead, this
importer accepts only the *current* ``variable_revision_number`` for
each supported module (the one the pinned 4.2.8 oracle itself writes)
and raises a clear, explicit error naming the unsupported revision
otherwise -- asking the user to re-open and re-save the pipeline in a
current CellProfiler first, rather than silently mis-translating an
older settings layout.

Pipeline input/organization modules (``Images``, ``Metadata``,
``NamesAndTypes``, ``Groups``, and anything else this module does not
explicitly translate) are recognized and skipped, not silently
dropped: see :attr:`Pipeline.skipped_modules`. This importer does not
replicate CellProfiler's own file-matching/grouping logic; the caller
supplies already-loaded image arrays by the same names the pipeline's
``IdentifyPrimaryObjects``/``Measure*`` modules reference.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from os.path import splitext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cp_anywhere import _native
from cp_anywhere.api import (
    _MAX_NEIGHBOR_DISTANCE,
    MeasurementResult,
    _label_array,
    measure,
)
from cp_anywhere.colocalization import measure_colocalization
from cp_anywhere.flag_rules import (
    classes_hit,
    closest_measurement_name,
    parse_rules,
    score_rules,
)
from cp_anywhere.granularity import measure_granularity
from cp_anywhere.illumination import apply_illumination, calculate_illumination
from cp_anywhere.intensity_distribution import (
    _measure_intensity_distribution,
    _ZernikeOption,
)
from cp_anywhere.outline_overlay import (
    REVISION as _OVERLAY_REVISION,
)
from cp_anywhere.outline_overlay import (
    OverlayStep,
    translate_overlay,
    validate_overlay_order,
)
from cp_anywhere.save_images import (
    BIT_DEPTH_8,
    BIT_DEPTH_16,
    BIT_DEPTH_FLOAT,
    BIT_DEPTH_RAW,
    save_array,
)
from cp_anywhere.segment import (
    SecondaryObjectsResult,
    identify_primary_objects,
    identify_secondary_objects,
    identify_tertiary_objects,
)
from cp_anywhere.texture import measure_texture
from cp_anywhere.watershed import VOLUME_NDIM, marker_watershed

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Literal

    from cp_anywhere.segment import (
        SegmentationResult,
        TertiaryObjectsResult,
    )

# `IdentifyPrimaryObjects.variable_revision_number` and the embedded
# `Threshold` sub-module's own `threshold_setting_version`, as written by
# the pinned CellProfiler 4.2.8 oracle (cellprofiler/modules/identifyprimaryobjects.py,
# cellprofiler/modules/threshold.py). A real `.cppipe` with either value
# different from this was saved by a different CellProfiler version and
# needs an upgrade chain this importer deliberately does not replicate.
_IPO_REVISION = 15
_THRESHOLD_SETTING_VERSION = 12
_MEASURE_OBJECT_INTENSITY_REVISION = 4
_MEASURE_IMAGE_INTENSITY_REVISION = 4
_MEASURE_OBJECT_NEIGHBORS_REVISION = 3
_NAMES_AND_TYPES_REVISION = 8
_NAMES_AND_TYPES_SPACING_START = 9
_NAMES_AND_TYPES_SPACING_STOP = 13
_ISO_REVISION = 10
_ITO_REVISION = 3
_MOSS_REVISION = 3
_MOSS_FIELDS = ("objects", "zernikes", "advanced")
_ITO_FIELDS = ("secondary", "primary", "output", "shrink")
_MG_REVISION = 4
_MG_FIELDS = (
    "images",
    "wants_objects",
    "objects",
    "subsample_size",
    "image_sample_size",
    "element_size",
    "granular_spectrum_length",
)
_MOID_REVISION = 6
_MOID_FIXED_FIELDS = 6
_MOID_GROUP_WIDTH = 3
_INTENSITY_DISTRIBUTION_ZERNIKES: dict[str, _ZernikeOption] = {
    "None": "none",
    "Magnitudes only": "magnitudes",
    "Magnitudes and phase": "magnitudes_and_phase",
}
_MT_REVISION = 7
# MeasureTexture's own fixed leading settings; the scale count (the
# "Hidden" setting) tells us how many trailing "Texture scale to
# measure" settings follow, one per configured scale group.
_MT_FIELDS = (
    "images",
    "objects",
    "gray_levels",
    "scale_count",
    "images_or_objects",
)
_MT_IMAGES_OR_OBJECTS = {
    "Images": (True, False),
    "Objects": (False, True),
    "Both": (True, True),
}
_MC_REVISION = 5
_MC_FIELDS = (
    "images",
    "threshold_percent",
    "images_or_objects",
    "objects",
    "do_all",
    "do_corr_and_slope",
    "do_manders",
    "do_rwc",
    "do_overlap",
    "do_costes",
    "fast_costes",
)
# "Run all metrics?" is UI-only -- real CellProfiler's own run() never
# reads it, only the five do_* flags it toggles, which are what this
# translator reads directly (see MeasureColocalization.run()).
_MC_IMAGES_OR_OBJECTS = {
    "Across entire image": (True, False),
    "Within objects": (False, True),
    "Both": (True, True),
}
_MC_FAST_COSTES = {
    "Faster": "faster",
    "Fast": "fast",
    "Accurate": "accurate",
}
_MIN_COLOCALIZATION_IMAGES = 2
_ICALC_REVISION = 2
# CorrectIlluminationCalculate's own fixed settings (confirmed against
# a real pipeline.dump() of the pinned oracle -- see
# scripts/reference/generate_illumination_calculate.py). The four
# save_average_image/average_image_name/save_dilated_image/
# dilated_image_name settings are consumed positionally but never
# read (this project has no "retain an intermediate image" concept);
# the six spline_* settings are likewise consumed positionally, only
# read far enough to raise a clear error when Splines is requested.
_ICALC_FIELDS = (
    "input_image",
    "output_image",
    "intensity_choice",
    "dilate_objects",
    "object_dilation_radius",
    "block_size",
    "rescale_option",
    "each_or_all",
    "smoothing_method",
    "automatic_object_width",
    "object_width",
    "size_of_smoothing_filter",
    "save_average_image",
    "average_image_name",
    "save_dilated_image",
    "dilated_image_name",
    "automatic_splines",
    "spline_mode",
    "spline_points",
    "spline_threshold",
    "spline_rescale",
    "spline_maxiter",
    "spline_convergence",
)
_ICALC_EACH_OR_ALL = {"Each", "All: First cycle", "All: Across cycles"}
_IAPPLY_REVISION = 5
_IAPPLY_SETTINGS_PER_IMAGE = 4
_IAPPLY_TRAILING_SETTINGS = 2
_ETD_REVISION = 28
# ExportToDatabase's own fixed leading settings (indices 0-38, confirmed
# against a real pipeline.dump() of the pinned oracle -- see
# scripts/reference/generate_export_to_database.py). The four
# "Hidden:" counts (image_group_count, group_field_count,
# filter_field_count, workspace_measurement_count) tell us how many
# trailing CellProfiler-Analyst-properties/workspace-file settings
# follow; this project implements none of that (see ExportToDatabaseStep's
# own docstring), so they are only used to validate the settings count,
# never read.
_ETD_FIELDS = (
    "db_type",
    "db_name",
    "want_table_prefix",
    "table_prefix",
    "directory",
    "save_cpa_properties",
    "db_host",
    "db_user",
    "db_password",
    "sqlite_file",
    "wants_agg_mean",
    "wants_agg_median",
    "wants_agg_std_dev",
    "wants_agg_mean_well",
    "wants_agg_median_well",
    "wants_agg_std_dev_well",
    "objects_choice",
    "objects_list",
    "max_column_size",
    "separate_object_tables",
    "properties_image_url_prepend",
    "want_image_thumbnails",
    "thumbnail_image_names",
    "auto_scale_thumbnail_intensities",
    "properties_plate_type",
    "properties_plate_metadata",
    "properties_well_metadata",
    "properties_export_all_image_defaults",
    "image_group_count",
    "group_field_count",
    "filter_field_count",
    "workspace_measurement_count",
    "experiment_name",
    "location_object",
    "properties_class_table_name",
    "wants_relationship_table_setting",
    "allow_overwrite",
    "wants_properties_image_url_prepend",
    "properties_classification_type",
)
_ETD_IMAGE_GROUP_SETTING_COUNT = 4
_ETD_GROUP_FIELD_SETTING_COUNT = 2
_ETD_FILTER_FIELD_SETTING_COUNT = 2
_ETD_WORKSPACE_MEASUREMENT_SETTING_COUNT = 9
_ETD_DB_TYPE_SQLITE = "SQLite"
_ETD_SEPARATE_OBJECT_TABLES_PER_OBJECT = "One table per object type"
_ETD_OBJECTS_CHOICE = {"All": "all", "None": "none", "Select...": "select"}
_ETD_OVERWRITE_TO_IF_EXISTS = {
    "Data and schema": "replace",
    # Real CellProfiler distinguishes "keep tables, overwrite the
    # data" from "ask before dropping tables (error if headless)" --
    # cp_anywhere's to_sqlite/to_duckdb have only "append"/"replace",
    # and neither prompts or errors on existing tables, so both
    # non-schema-dropping choices map to the same "append" here. A
    # documented simplification, not a faithful behavioral match.
    "Data only": "append",
    "Never": "append",
}


# Display-string -> cp_anywhere vocabulary, taken verbatim from the real
# module constants (cellprofiler/modules/identifyprimaryobjects.py's
# UN_*/WA_*/FH_*/LIMIT_* and cellprofiler/modules/threshold.py's
# TS_*/TM_*/O_*/RB_*), not guessed.
_UNCLUMP = {"None": "none", "Intensity": "intensity", "Shape": "shape"}
_WATERSHED = {
    "None": "none",
    "Intensity": "intensity",
    "Shape": "shape",
    "Propagate": "propagate",
}
_FILL_HOLES = {
    "Never": "never",
    "After declumping only": "after_declump_only",
    "After both thresholding and declumping": "after_thresholding_and_declump",
}
_THRESHOLD_SCOPE = {"Global": "global", "Adaptive": "adaptive"}
_THRESHOLD_OPERATION = {
    "Manual": "manual",
    "Otsu": "otsu",  # refined to "otsu_three_class" below via two_class_otsu
    "Minimum Cross-Entropy": "li",
    "Robust Background": "robust_background",
    "Sauvola": "sauvola",
}
_AVERAGING = {"Mean": "mean", "Median": "median", "Mode": "mode"}
_VARIANCE = {"Standard deviation": "sd", "Median absolute deviation": "mad"}
_YES_NO = {"Yes": True, "No": False}
# The thresholding methods `MeasureImageQuality` offers. "Manual" and
# "Measurement" exist in CellProfiler but only make sense with per-object
# thresholds, which the pipeline runner does not support here.
_THRESHOLD_METHODS = (
    "Otsu",
    "MoG",
    "Background",
    "RobustBackground",
    "RidlerCalvard",
    "Kapur",
    "MCT",
)

# Positional settings() order for IdentifyPrimaryObjects at
# variable_revision_number=15 -- ImageSegmentation.settings() (x_name,
# y_name) + the module's own 14 settings + threshold_setting_version +
# Threshold.settings()[2:] (17 settings), 34 total. Confirmed against a
# real pipeline.dump() of the pinned oracle, not derived from reading
# settings() alone.
_IPO_FIELDS = (
    "x_name",
    "y_name",
    "size_range",
    "exclude_size",
    "exclude_border_objects",
    "unclump_method",
    "watershed_method",
    "smoothing_filter_size",
    "maxima_suppression_size",
    "low_res_maxima",
    "fill_holes",
    "automatic_smoothing",
    "automatic_suppression",
    "limit_choice",
    "maximum_object_count",
    "use_advanced",
    "threshold_setting_version",
    "threshold_scope",
    "global_operation",
    "threshold_smoothing_scale",
    "threshold_correction_factor",
    "threshold_range",
    "manual_threshold",
    "thresholding_measurement",
    "two_class_otsu",
    "log_transform",
    "assign_middle_to_foreground",
    "adaptive_window_size",
    "lower_outlier_fraction",
    "upper_outlier_fraction",
    "averaging_method",
    "variance_method",
    "number_of_deviations",
    "local_operation",
)

# Positional settings() order for IdentifySecondaryObjects at
# variable_revision_number=10 -- ImageSegmentation.settings() (x_name,
# y_name) + the module's own 8 settings + threshold_setting_version +
# Threshold.settings()[2:] (the same 18-field tail as _IPO_FIELDS[16:]),
# 28 total. Confirmed against a real pipeline.dump() of the pinned
# oracle, not derived from reading settings() alone.
_ISO_FIELDS = (
    "x_name",
    "y_name",
    "method",
    "image_name",
    "distance_to_dilate",
    "regularization_factor",
    "wants_discard_edge",
    "wants_discard_primary",
    "new_primary_objects_name",
    "fill_holes",
    *_IPO_FIELDS[16:],
)

# M_PROPAGATION/M_WATERSHED_G/M_WATERSHED_I/M_DISTANCE_N/M_DISTANCE_B,
# taken verbatim from cellprofiler/modules/identifysecondaryobjects.py.
_SECONDARY_METHOD = {
    "Propagation": "propagation",
    "Distance - N": "distance_n",
    "Watershed - Image": "watershed_image",
    "Watershed - Gradient": "watershed_gradient",
}


class CppipeError(ValueError):
    """An explicit, named incompatibility (not a parse failure) --
    e.g. an unsupported module revision, an out-of-scope setting value,
    or a settings combination outside ``spec/cppipe-compatibility.md``'s
    declared scope. Always names the offending module/setting/value;
    never a silent fallback."""


@dataclass(frozen=True)
class _RawModule:
    name: str
    variable_revision_number: int
    settings: tuple[str, ...]
    enabled: bool = True


def _parse_text(text: str) -> list[_RawModule]:
    """Parse the real ``.cppipe`` text format into raw, untranslated
    module blocks (generic: no per-module field knowledge here)."""
    lines = text.splitlines()
    if not lines or not lines[0].startswith("CellProfiler Pipeline:"):
        msg = "not a CellProfiler .cppipe file (missing header line)"
        raise CppipeError(msg)
    i = 1
    module_count = None
    while i < len(lines):
        line = lines[i]
        i += 1
        if line.strip() == "":
            break
        key, _, value = line.partition(":")
        if key == "ModuleCount":
            module_count = int(value)
    modules: list[_RawModule] = []
    while i < len(lines) and (module_count is None or len(modules) < module_count):
        if lines[i].strip() == "":
            i += 1
            continue
        header = lines[i]
        i += 1
        name, _, attribute_string = header.partition(":")
        name = name.strip()
        match = re.search(r"variable_revision_number:(\d+)", attribute_string)
        if match is None:
            msg = f"module {name!r} is missing variable_revision_number"
            raise CppipeError(msg)
        revision = int(match.group(1))
        settings = []
        while i < len(lines) and lines[i].strip() != "":
            _, _, value = lines[i].partition(":")
            settings.append(value)
            i += 1
        enabled = (
            re.search(r"(?:\[|\|)enabled:False(?:\||\])", attribute_string) is None
        )
        modules.append(_RawModule(name, revision, tuple(settings), enabled))
    return modules


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CppipeError(message)


def _parse_range(text: str) -> tuple[float, float]:
    low, _, high = text.partition(",")
    return float(low), float(high)


@dataclass(frozen=True)
class SegmentationStep:
    """One translated ``IdentifyPrimaryObjects`` module: an input image
    name, the object name it writes, and the ``identify_primary_objects``
    kwargs (matching :func:`cp_anywhere.identify_primary_objects`'s own
    parameter names exactly, so ``**step.config`` works directly)."""

    input_image: str
    output_object: str
    config: dict[str, object]


@dataclass(frozen=True)
class WatershedStep:
    """Distance or marker-controlled Watershed on a named volume."""

    input_image: str
    output_object: str
    markers_image: str | None = None
    mask_image: str | None = None
    connectivity: int = 1
    compactness: float = 0.0
    watershed_line: bool = False
    distance_footprint: int | None = None
    downsample: int = 1
    declump: dict[str, object] | None = None

    def _declump_inputs(
        self, images: Mapping[str, np.ndarray], shape: tuple[int, ...]
    ) -> tuple[int, str, tuple[np.ndarray, bool] | None] | None:
        if self.declump is None:
            return None
        reference = None
        name = self.declump.get("reference_image")
        if isinstance(name, str):
            _require(name in images, f"Watershed needs reference image {name!r}")
            image = images[name]
            _require(
                image.shape == shape,
                "Watershed reference image must have the surface shape",
            )
            reference = (_cp_converted_pixels(image).ravel(), image.dtype != np.bool_)
        return self.connectivity, json.dumps(self.declump), reference

    def run(self, images: Mapping[str, np.ndarray]) -> np.ndarray:
        for name in (self.input_image, self.markers_image, self.mask_image):
            _require(name is None or name in images, f"Watershed needs image {name!r}")
        pixels = _cp_converted_pixels(images[self.input_image])
        declump = self._declump_inputs(images, pixels.shape)
        if self.distance_footprint is not None:
            _require(pixels.ndim == VOLUME_NDIM, "Watershed requires a 3D ZYX surface")
            try:
                return _native.distance_watershed_volume(
                    pixels.ravel(),
                    pixels.shape,
                    self.distance_footprint,
                    self.downsample,
                    images[self.input_image].dtype != np.bool_,
                    declump,
                ).reshape(pixels.shape)
            except ValueError as error:
                raise CppipeError(f"Watershed: {error}") from error
        assert self.markers_image is not None
        markers = images[self.markers_image]
        _require(
            markers.dtype.kind == "u"
            and markers.dtype.itemsize <= np.dtype(np.uint32).itemsize,
            "Watershed requires a uint8, uint16 or uint32 marker image",
        )
        try:
            first = marker_watershed(
                pixels,
                markers,
                mask=None if self.mask_image is None else images[self.mask_image] != 0,
                connectivity=self.connectivity,
                compactness=self.compactness,
                watershed_line=self.watershed_line,
            )
            if declump is None:
                return first
            return _native.refine_watershed_markers(
                pixels.ravel(),
                first.ravel(),
                pixels.shape,
                declump,
            ).reshape(first.shape)
        except ValueError as error:
            raise CppipeError(f"Watershed: {error}") from error


@dataclass(frozen=True)
class SecondaryObjectsStep:
    """One translated ``IdentifySecondaryObjects`` module: the input
    (secondary stain) image name, the primary object name it grows
    around, the object name it writes, and the
    ``identify_secondary_objects`` kwargs (matching
    :func:`cp_anywhere.segment.identify_secondary_objects`'s own
    parameter names exactly, so ``**step.config`` works directly)."""

    input_image: str
    primary_object: str
    output_object: str
    config: dict[str, object]


@dataclass(frozen=True)
class TertiaryObjectsStep:
    """Subtract smaller objects from larger objects on the same grid."""

    primary_object: str
    secondary_object: str
    output_object: str
    shrink_primary: bool


@dataclass(frozen=True)
class GranularityStep:
    """One translated ``MeasureGranularity`` module: every requested
    image name (each measured independently, matching real
    CellProfiler), the object sets to also measure per-object spectra
    on, and ``cp_anywhere.measure_granularity``'s own keyword settings."""

    images: tuple[str, ...]
    objects: tuple[str, ...]
    subsample_size: float
    image_sample_size: float
    element_size: int
    granular_spectrum_length: int


@dataclass(frozen=True)
class RadialBinGroup:
    """One saved radial bin group, in pipeline order."""

    bin_count: int
    wants_scaled: bool
    maximum_radius: float


@dataclass(frozen=True)
class IntensityDistributionStep:
    """One revision 6 radial module with ordered object and bin groups.

    The original scalar bin settings describe the first group. Each object
    group uses its own objects as centers.
    """

    images: tuple[str, ...]
    objects: tuple[str, ...]
    bin_count: int
    wants_scaled: bool
    maximum_radius: float
    zernikes: _ZernikeOption
    zernike_degree: int
    additional_bin_groups: tuple[RadialBinGroup, ...] = ()


@dataclass(frozen=True)
class TextureStep:
    """One translated ``MeasureTexture`` module: every requested image and
    object name (each image measured against every object set, matching
    real CellProfiler's own full cross-product of feature columns), and
    ``cp_anywhere.measure_texture``'s own keyword settings. 2D only --
    real CellProfiler's 3D volumetric correspondence vectors (13
    directions instead of 4) are an explicit, documented gap."""

    images: tuple[str, ...]
    objects: tuple[str, ...]
    gray_levels: int
    scales: tuple[int, ...]
    wants_image_measurements: bool
    wants_object_measurements: bool


@dataclass(frozen=True)
class ColocalizationStep:
    """One translated ``MeasureColocalization`` module: every requested
    image (every ``i < j`` pair is measured, matching real
    CellProfiler's own ``get_image_pairs()``), at most one object set,
    and ``cp_anywhere.measure_colocalization``'s own keyword settings.
    2D only -- real CellProfiler's 3D volumetric case is an explicit,
    documented gap. "Run all metrics?" is UI-only and not represented
    here; the five ``do_*`` flags are read directly, matching real
    CellProfiler's own ``run()``."""

    images: tuple[str, ...]
    objects: tuple[str, ...]
    threshold_percent: float
    fast_costes: str
    do_corr_and_slope: bool
    do_manders: bool
    do_rwc: bool
    do_overlap: bool
    do_costes: bool
    wants_image_measurements: bool
    wants_object_measurements: bool


@dataclass(frozen=True)
class IlluminationCalculateStep:
    """One translated ``CorrectIlluminationCalculate`` module, ``"Each"``
    mode only: ``"All: First cycle"``/``"All: Across cycles"`` need the
    full image set list (every cycle's own image, not just one), which
    does not fit :meth:`Pipeline.run`'s single-image-set signature --
    an explicit, documented gap (use
    :func:`cp_anywhere.calculate_illumination_across` directly on your
    own loaded image sequence instead). ``Convex Hull`` and ``Splines``
    smoothing methods are separate, not-yet-implemented gaps (see
    :func:`cp_anywhere.calculate_illumination`); "Retain the
    averaged/dilated image?" has no equivalent here (this project has
    no "intermediate image" concept) and is silently not represented
    -- CellProfiler's own `SaveImages` module would be needed to save
    those, not this translator.
    """

    input_image: str
    output_image: str
    intensity_choice: str
    dilate_objects: bool
    object_dilation_radius: int
    block_size: int
    rescale_option: str
    smoothing_method: str
    automatic_object_width: str
    object_width: float
    size_of_smoothing_filter: float


@dataclass(frozen=True)
class ImageMathStep:
    """A single-input, unmasked ImageMath None operation."""

    input_image: str
    output_image: str
    input_factor: float
    output_factor: float
    addend: float
    truncate_low: bool
    truncate_high: bool
    replace_nan: bool


@dataclass(frozen=True)
class IlluminationApplyImage:
    """One of ``CorrectIlluminationApply``'s repeated image groups."""

    input_image: str
    output_image: str
    illumination_function_image: str
    divide_or_subtract: str


@dataclass(frozen=True)
class IlluminationApplyStep:
    """One translated ``CorrectIlluminationApply`` module: every
    configured image group (CellProfiler lets one module instance
    apply correction to several images at once, sharing the same
    truncate settings)."""

    images: tuple[IlluminationApplyImage, ...]
    truncate_low: bool
    truncate_high: bool


_SAVE_IMAGES_REVISION = 16
# SaveImages' own fixed 18-setting positional layout (confirmed against
# a real pipeline.dump() of the pinned oracle -- see
# scripts/cppipe/generate_save_images_pipeline.py). Settings not listed
# as a SaveImagesStep field below are consumed positionally to validate
# the settings count and reject unsupported active settings. The caller
# chooses the directory; the pipeline's Directory setting never resolves.
_SAVE_IMAGES_FIELDS = (
    "save_image_or_figure",
    "image_name",
    "file_name_method",
    "file_image_name",
    "single_file_name",
    "number_of_digits",
    "wants_file_name_suffix",
    "file_name_suffix",
    "file_format",
    "pathname",
    "bit_depth",
    "overwrite",
    "when_to_save",
    "update_file_names",
    "create_subdirectories",
    "root_dir",
    "stack_axis",
    "tiff_compress",
)
_SAVE_IMAGES_FILE_FORMATS = {"tiff", "png", "jpeg", "npy"}
_SAVE_IMAGES_FROM_SOURCE = "From image filename"
_SAVE_IMAGES_SINGLE_NAME = "Single name"
_SAVE_IMAGES_BIT_DEPTHS = {BIT_DEPTH_8, BIT_DEPTH_16, BIT_DEPTH_FLOAT, BIT_DEPTH_RAW}


def _require_save_basename(value: object, description: str) -> None:
    _require(
        isinstance(value, str)
        and bool(value)
        and value not in {".", ".."}
        and not any(c in value for c in "/\\:\0"),
        f"SaveImages: {description} must be a file basename, got {value!r}",
    )


@dataclass(frozen=True)
class SaveImagesStep:
    """Explicit image output. ``Pipeline.run()`` does not write files.

    :meth:`write_to_directory` applies the naming settings in a directory
    supplied by the caller. For ``From image filename``, supply the original
    basename for ``file_image_name``, which can differ from ``image_name``.
    :meth:`write` instead uses an explicit destination without resolving
    the name. See ``spec/cppipe-compatibility.md`` for supported settings.
    """

    image_name: str
    file_name: str
    file_format: str
    bit_depth: str
    overwrite: bool
    file_name_method: str = _SAVE_IMAGES_SINGLE_NAME
    file_image_name: str | None = None
    file_name_suffix: str | None = None
    tiff_compress: bool = False
    pathname: str | None = None

    @property
    def source_file_name_feature(self) -> str | None:
        """CellProfiler image measurement that supplies this step's basename."""
        if self.file_image_name is None:
            return None
        return f"FileName_{self.file_image_name}"

    def resolve_filename(
        self, source_filenames: Mapping[str, str] | None = None
    ) -> str:
        """Return a basename, using the caller's original filenames by image name."""
        if self.file_name_method == _SAVE_IMAGES_FROM_SOURCE:
            feature = self.source_file_name_feature
            if (
                self.file_image_name is None
                or source_filenames is None
                or self.file_image_name not in source_filenames
            ):
                msg = (
                    "SaveImages: missing original filename for "
                    f"{feature or 'file_image_name'}"
                )
                raise CppipeError(msg)
            source = source_filenames[self.file_image_name]
            _require_save_basename(source, feature or self.file_image_name)
            stem = splitext(source)[0] + (self.file_name_suffix or "")
        else:
            _require(
                self.file_name_method == _SAVE_IMAGES_SINGLE_NAME,
                f"SaveImages: unsupported file_name_method={self.file_name_method!r}",
            )
            stem = self.file_name
        basename = f"{stem}.{self.file_format}"
        _require_save_basename(basename, "resolved name")
        return basename

    def write_to_directory(
        self,
        image: np.ndarray,
        directory: str | Path,
        *,
        source_filenames: Mapping[str, str] | None = None,
    ) -> Path:
        """Resolve the filename, write the array, and return the destination."""
        destination = Path(directory) / self.resolve_filename(source_filenames)
        self.write(image, destination)
        return destination

    @property
    def effective_bit_depth(self) -> str:
        """The bit depth real CellProfiler would actually apply --
        ``bit_depth`` is only honored for TIFF; every other supported
        format (PNG/JPEG/NPY) is always forced to 8-bit integer (NPY's
        own writer then ignores bit depth entirely regardless)."""
        if self.file_format == "tiff":
            return self.bit_depth
        return BIT_DEPTH_8

    def write(
        self, image: np.ndarray, path: str | Path, *, bit_depth: str | None = None
    ) -> None:
        """Write ``image`` to ``path`` via
        :func:`cp_anywhere.save_images.save_array`, using
        :attr:`effective_bit_depth` unless ``bit_depth`` overrides it.
        Honors this step's own ``overwrite`` setting."""
        destination = Path(path)
        if not self.overwrite and destination.exists():
            msg = (
                f"SaveImages: {destination} already exists and this "
                "module's Overwrite setting is No"
            )
            raise CppipeError(msg)
        save_array(
            image,
            destination,
            bit_depth=bit_depth or self.effective_bit_depth,
            tiff_compress=self.tiff_compress,
        )


@dataclass(frozen=True)
class ExportToDatabaseStep:
    """One translated ``ExportToDatabase`` module. Only SQLite output is
    supported (no MySQL server connection of any kind), and only "one
    table per object type" (``separate_object_tables``'s own
    ``OT_PER_OBJECT`` -- real CellProfiler's default, "Single object
    table", combines every selected object's measurements into one row
    per object and is an explicit, documented gap here; use
    :meth:`MeasurementResult.to_parquet(mode="joined")
    <cp_anywhere.MeasurementResult.to_parquet>` instead if you want that
    shape). Table prefixes (``want_table_prefix``), the CellProfiler
    Analyst properties file, the object-relationship table, and the
    per-image aggregate (mean/median/std-dev) columns are also explicit,
    documented gaps -- none of ``to_sqlite``/``to_duckdb`` generate them.

    ``sqlite_file`` is the bare filename from the module's own setting:
    like every other translated step, this project never resolves a
    CellProfiler ``Directory`` setting's "Default Output/Input Folder"
    choice to an absolute path -- the caller supplies ``path`` to
    :meth:`write`, exactly as the caller supplies every image array to
    :meth:`Pipeline.run`.
    """

    sqlite_file: str
    objects_choice: str  # "all" | "none" | "select"
    objects: tuple[str, ...]
    if_exists: str  # "append" | "replace"

    def selected_scopes(self, result: MeasurementResult) -> tuple[str, ...]:
        """The ``result.features`` scopes this step would write."""
        if self.objects_choice == "none":
            return ("Image",) if "Image" in result.features else ()
        if self.objects_choice == "all":
            return tuple(result.features)
        return tuple(
            scope
            for scope in result.features
            if scope == "Image" or scope in self.objects
        )

    def write(self, result: MeasurementResult, path: str | Path) -> None:
        """Write ``result``'s selected scopes to a SQLite file at
        ``path`` via :meth:`MeasurementResult.to_sqlite`, honoring this
        step's ``objects_choice``/``objects`` selection and
        ``if_exists`` overwrite policy."""
        selected = result.select_scopes(self.selected_scopes(result))
        selected.to_sqlite(path, if_exists=self.if_exists)


@dataclass(frozen=True)
class MeasurementStep:
    """One translated ``Measure*`` module's requested image/object
    names and which ``cp_anywhere.measure`` family it activates."""

    module_name: str
    family: str
    images: tuple[str, ...]
    objects: tuple[str, ...]
    calculate_zernikes: bool = True
    calculate_advanced: bool = False
    wants_excluded_objects: bool = False
    """Whether neighbor geometry uses the object's small-removed layer.

    This matches CellProfiler's excluded-objects setting. Layer contents
    depend on the upstream segmentation module, not only this flag.
    """
    wants_expand: bool = False
    """Whether this ``neighbors`` step uses CellProfiler's "Expand until
    adjacent" distance method (``measure(..., neighbors_expand=...)``)
    instead of the default "Adjacent". Only meaningful when
    ``family == "neighbors"``.
    """
    neighbors_distance: int | None = None
    """Pixel distance for a "Within a specified distance" neighbors step."""
    skeleton_max_hole: int | None = None
    overlap_emd: tuple[str, int, int, bool] | None = None
    skeleton_branchpoint_name: str | None = None
    skeleton_graph_intensity: str | None = None


def _translate_threshold_tail(values: dict[str, str]) -> dict[str, object]:
    """Shared ``Threshold.settings()[2:]`` translation, reused by both
    ``IdentifyPrimaryObjects`` and ``IdentifySecondaryObjects`` (the
    same sub-module, same 18-field positional tail in both -- see
    ``_IPO_FIELDS``/``_ISO_FIELDS``). Returns
    ``identify_primary_objects``/``identify_secondary_objects``'s own
    shared keyword names (``threshold``, not ``threshold_method`` --
    both Python wrappers expose a single polymorphic ``threshold``
    parameter, not the raw CellProfiler setting name)."""
    _require(
        int(values["threshold_setting_version"]) == _THRESHOLD_SETTING_VERSION,
        "The embedded Threshold setting version="
        f"{values['threshold_setting_version']} is not supported (only "
        f"{_THRESHOLD_SETTING_VERSION} is)",
    )
    threshold_scope_cp = values["threshold_scope"]
    _require(
        threshold_scope_cp in _THRESHOLD_SCOPE,
        f"unsupported threshold_scope: {threshold_scope_cp!r}",
    )
    operation_text = (
        values["global_operation"]
        if threshold_scope_cp == "Global"
        else values["local_operation"]
    )
    _require(
        operation_text in _THRESHOLD_OPERATION,
        f"unsupported threshold operation: {operation_text!r} (e.g. "
        "'Measurement' is an explicit, documented gap)",
    )
    threshold_method = _THRESHOLD_OPERATION[operation_text]
    if threshold_method == "otsu" and values["two_class_otsu"] == "Three classes":
        threshold_method = "otsu_three_class"
    _require(
        values["averaging_method"] in _AVERAGING,
        f"unsupported averaging_method: {values['averaging_method']!r}",
    )
    _require(
        values["variance_method"] in _VARIANCE,
        f"unsupported variance_method: {values['variance_method']!r}",
    )

    config: dict[str, object] = {
        "threshold_correction_factor": float(values["threshold_correction_factor"]),
        "threshold_range": _parse_range(values["threshold_range"]),
        "threshold_smoothing_scale": float(values["threshold_smoothing_scale"]),
        "log_transform": _YES_NO[values["log_transform"]],
        "threshold_scope": _THRESHOLD_SCOPE[threshold_scope_cp],
        "adaptive_window_size": int(values["adaptive_window_size"]),
    }
    if threshold_method == "manual":
        config["threshold"] = float(values["manual_threshold"])
    else:
        config["threshold"] = threshold_method
    if threshold_method == "otsu_three_class":
        config["assign_middle_to_foreground"] = (
            values["assign_middle_to_foreground"] == "Foreground"
        )
    if threshold_method == "robust_background":
        config["robust_background_lower_outlier_fraction"] = float(
            values["lower_outlier_fraction"]
        )
        config["robust_background_upper_outlier_fraction"] = float(
            values["upper_outlier_fraction"]
        )
        config["robust_background_averaging_method"] = _AVERAGING[
            values["averaging_method"]
        ]
        config["robust_background_variance_method"] = _VARIANCE[
            values["variance_method"]
        ]
        config["robust_background_number_of_deviations"] = float(
            values["number_of_deviations"]
        )
    return config


def _translate_watershed(raw: _RawModule) -> WatershedStep:
    revision, settings = 3, 19
    _require(
        raw.variable_revision_number == revision,
        f"Watershed requires variable_revision_number={revision}",
    )
    _require(len(raw.settings) == settings, f"Watershed requires {settings} settings")
    (
        source,
        output,
        advanced,
        mode,
        markers,
        mask,
        conn,
        compact,
        footprint,
        downsample,
        line,
        *declump,
    ) = raw.settings
    _require(
        advanced in _YES_NO and mode in ("Distance", "Markers"),
        "Watershed supports only Distance and Markers modes",
    )
    _require(
        all(name and name != "None" for name in (source, output)),
        "Watershed requires named input and output",
    )
    if mode == "Distance":
        step = _translate_distance_watershed(source, output, footprint, downsample)
        if advanced == "Yes":
            return replace(
                step,
                connectivity=_watershed_connectivity(conn),
                declump=_translate_watershed_declump(declump),
            )
        return step
    _require(
        all(name and name != "None" for name in (source, output, markers)),
        "Watershed requires named input, output, and markers",
    )
    try:
        compactness = float(compact)
    except ValueError as error:
        raise CppipeError("Watershed requires numeric compactness") from error
    connectivity = _watershed_connectivity(conn)
    _require(
        np.isfinite(compactness) and compactness >= 0,
        "Watershed compactness must be finite and nonnegative",
    )
    _require(line in _YES_NO, "Watershed Separate watershed labels requires Yes or No")
    return WatershedStep(
        source,
        output,
        markers,
        None if mask == "Leave blank" else mask,
        connectivity,
        compactness,
        _YES_NO[line],
        declump=_translate_watershed_declump(declump) if advanced == "Yes" else None,
    )


def _watershed_connectivity(value: str) -> int:
    try:
        connectivity = int(value)
    except ValueError as error:
        raise CppipeError("Watershed requires integer connectivity") from error
    _require(connectivity in (1, 2, 3), "Watershed connectivity must be 1, 2 or 3")
    return connectivity


def _translate_watershed_declump(settings: list[str]) -> dict[str, object]:
    method, reference, sigma, spacing, threshold, border, limit, strel = settings
    _require(
        method in ("Shape", "Intensity"),
        "Advanced Watershed requires Shape or Intensity declumping",
    )
    if method == "Intensity":
        _require(
            reference not in ("", "None", "Leave blank"),
            "Intensity declumping requires a named reference image",
        )
    footprint, _, width = strel.partition(",")
    footprint = footprint.lower()
    _require(
        footprint in ("ball", "cube", "octahedron"),
        "Watershed requires Ball, Cube or Octahedron for advanced seed dilation",
    )
    try:
        blur, relative = float(sigma), float(threshold)
        distance, margin, count, size = map(int, (spacing, border, limit, width))
    except ValueError as error:
        raise CppipeError("Watershed requires numeric advanced settings") from error
    max_int = np.iinfo(np.int32).max
    _require(
        0 <= blur <= max_int / 4
        and np.isfinite(relative)
        and relative >= 0
        and 0 <= distance <= max_int
        and 0 <= margin <= max_int
        and -1 <= count <= max_int
        and 1 <= size <= max_int,
        "Watershed has invalid advanced settings",
    )
    return {
        "sigma": blur,
        "threshold_rel": relative,
        "min_distance": distance,
        "exclude_border": margin,
        "max_seeds": None if count == -1 else count,
        "footprint": footprint,
        "footprint_size": size,
        "reference_image": reference if method == "Intensity" else None,
    }


def _translate_distance_watershed(
    source: str, output: str, footprint: str, downsample: str
) -> WatershedStep:
    try:
        width, factor = int(footprint), int(downsample)
    except ValueError as error:
        raise CppipeError(
            "Distance Watershed requires integer footprint and downsample"
        ) from error
    _require(
        0 < factor <= np.iinfo(np.int32).max,
        "Distance Watershed requires a positive downsample factor fitting int32",
    )
    _require(
        0 < width <= np.iinfo(np.int32).max,
        "Distance Watershed requires a positive footprint fitting int32",
    )
    return WatershedStep(source, output, distance_footprint=width, downsample=factor)


def _translate_identify_primary_objects(raw: _RawModule) -> SegmentationStep:
    _require(
        raw.variable_revision_number == _IPO_REVISION,
        "IdentifyPrimaryObjects variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_IPO_REVISION} is); re-save the pipeline in a current "
        "CellProfiler first",
    )
    _require(
        len(raw.settings) == len(_IPO_FIELDS),
        f"IdentifyPrimaryObjects has {len(raw.settings)} settings, "
        f"expected {len(_IPO_FIELDS)} for revision {_IPO_REVISION}",
    )
    values = dict(zip(_IPO_FIELDS, raw.settings, strict=True))
    _require(
        _YES_NO[values["use_advanced"]],
        "IdentifyPrimaryObjects with 'Use advanced settings?' = No is not "
        "supported: CellProfiler's own basic mode silently overrides "
        "most of the saved settings at run time (see "
        "spec/cppipe-compatibility.md); toggle it to Yes and re-save",
    )
    _require(
        values["unclump_method"] in _UNCLUMP,
        f"unsupported unclump_method: {values['unclump_method']!r} (e.g. "
        "'Laplacian of Gaussian' is an explicit, documented gap)",
    )
    _require(
        values["fill_holes"] in _FILL_HOLES,
        f"unsupported fill_holes: {values['fill_holes']!r}",
    )
    _require(
        values["limit_choice"] in ("Continue", "Erase"),
        f"unsupported limit_choice: {values['limit_choice']!r}",
    )

    min_diameter, max_diameter = _parse_range(values["size_range"])
    automatic_smoothing = _YES_NO[values["automatic_smoothing"]]
    automatic_suppression = _YES_NO[values["automatic_suppression"]]

    config = _translate_threshold_tail(values)
    config.update(
        {
            "exclude_size": _YES_NO[values["exclude_size"]],
            "min_diameter": min_diameter,
            "max_diameter": max_diameter,
            "exclude_border_objects": _YES_NO[values["exclude_border_objects"]],
            "maximum_object_count": (
                int(values["maximum_object_count"])
                if values["limit_choice"] == "Erase"
                else None
            ),
            "fill_holes": _FILL_HOLES[values["fill_holes"]],
            "unclump_method": _UNCLUMP[values["unclump_method"]],
            "watershed_method": _WATERSHED[values["watershed_method"]],
            "smoothing_filter_size": (
                None if automatic_smoothing else float(values["smoothing_filter_size"])
            ),
            "maxima_suppression_size": (
                None
                if automatic_suppression
                else float(values["maxima_suppression_size"])
            ),
            "low_resolution_maxima": _YES_NO[values["low_res_maxima"]],
        }
    )

    return SegmentationStep(
        input_image=values["x_name"], output_object=values["y_name"], config=config
    )


def _translate_identify_secondary_objects(raw: _RawModule) -> SecondaryObjectsStep:
    _require(
        raw.variable_revision_number == _ISO_REVISION,
        "IdentifySecondaryObjects variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_ISO_REVISION} is); re-save the pipeline in a current "
        "CellProfiler first",
    )
    _require(
        len(raw.settings) == len(_ISO_FIELDS),
        f"IdentifySecondaryObjects has {len(raw.settings)} settings, "
        f"expected {len(_ISO_FIELDS)} for revision {_ISO_REVISION}",
    )
    values = dict(zip(_ISO_FIELDS, raw.settings, strict=True))
    _require(
        values["method"] in _SECONDARY_METHOD,
        f"IdentifySecondaryObjects method {values['method']!r} is an "
        "explicit, not-yet-implemented gap ('Distance - B' is not supported)",
    )
    discard_edge = _YES_NO[values["wants_discard_edge"]]
    discard_primary = _YES_NO[values["wants_discard_primary"]]
    _require(
        not (discard_edge and discard_primary),
        "IdentifySecondaryObjects does not support "
        "'Discard the associated primary objects?' = Yes when discarding edge objects",
    )
    method = _SECONDARY_METHOD[values["method"]]

    config: dict[str, object] = {
        "method": method,
        "fill_holes": _YES_NO[values["fill_holes"]],
    }
    if discard_edge:
        config["discard_edge"] = True
    if method != "distance_n":
        config.update(_translate_threshold_tail(values))
        if method == "propagation":
            config["regularization_factor"] = float(values["regularization_factor"])
    else:
        config["distance_to_dilate"] = float(values["distance_to_dilate"])

    return SecondaryObjectsStep(
        input_image=values["image_name"],
        primary_object=values["x_name"],
        output_object=values["y_name"],
        config=config,
    )


def _translate_identify_tertiary_objects(raw: _RawModule) -> TertiaryObjectsStep:
    # Real revision-3 pipeline.dump(): larger, smaller, output, shrink.
    _require(
        raw.variable_revision_number == _ITO_REVISION,
        "IdentifyTertiaryObjects variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only 3 is)",
    )
    _require(
        len(raw.settings) == len(_ITO_FIELDS),
        f"IdentifyTertiaryObjects has {len(raw.settings)} settings, expected 4",
    )
    secondary, primary, output, shrink = raw.settings
    _require(shrink in _YES_NO, f"unsupported shrink_primary: {shrink!r}")
    return TertiaryObjectsStep(primary, secondary, output, _YES_NO[shrink])


def _translate_measure_object_size_shape(raw: _RawModule) -> MeasurementStep:
    _require(
        raw.variable_revision_number == _MOSS_REVISION,
        "MeasureObjectSizeShape variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only 3 is)",
    )
    _require(
        len(raw.settings) == len(_MOSS_FIELDS),
        f"MeasureObjectSizeShape has {len(raw.settings)} settings, expected 3",
    )
    objects, zernikes, advanced = raw.settings
    _require(
        zernikes in _YES_NO and advanced in _YES_NO,
        "MeasureObjectSizeShape requires Yes/No calculation flags",
    )
    return MeasurementStep(
        module_name="MeasureObjectSizeShape",
        family="object_size_shape",
        images=(),
        objects=_split_list(objects),
        calculate_zernikes=_YES_NO[zernikes],
        calculate_advanced=_YES_NO[advanced],
    )


def _split_list(text: str) -> tuple[str, ...]:
    """CellProfiler's ``ListSubscriber`` settings join multiple selected
    names with ``", "`` (confirmed in
    ``cellprofiler_core/setting/subscriber/list_subscriber/_list_subscriber.py``'s
    ``value.split(", ")``, and in a real saved pipeline's
    ``Select images to measure:DNA, Actin`` line)."""
    return tuple(item for item in text.split(", ") if item)


def _translate_measure_granularity(raw: _RawModule) -> GranularityStep:
    _require(
        raw.variable_revision_number == _MG_REVISION,
        "MeasureGranularity variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_MG_REVISION} is)",
    )
    _require(
        len(raw.settings) == len(_MG_FIELDS),
        f"MeasureGranularity has {len(raw.settings)} settings, "
        f"expected {len(_MG_FIELDS)} for revision {_MG_REVISION}",
    )
    values = dict(zip(_MG_FIELDS, raw.settings, strict=True))
    _require(
        values["wants_objects"] in _YES_NO,
        "MeasureGranularity requires a Yes/No 'Measure within objects?' flag",
    )
    objects = _split_list(values["objects"]) if _YES_NO[values["wants_objects"]] else ()
    return GranularityStep(
        images=_split_list(values["images"]),
        objects=objects,
        subsample_size=float(values["subsample_size"]),
        image_sample_size=float(values["image_sample_size"]),
        element_size=int(values["element_size"]),
        granular_spectrum_length=int(values["granular_spectrum_length"]),
    )


def _translate_measure_object_intensity_distribution(
    raw: _RawModule,
) -> IntensityDistributionStep:
    _require(
        raw.variable_revision_number == _MOID_REVISION,
        "MeasureObjectIntensityDistribution variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_MOID_REVISION} is)",
    )
    module = "MeasureObjectIntensityDistribution"
    _require(len(raw.settings) >= _MOID_FIXED_FIELDS, f"{module}: too few settings")
    images, object_count, bin_count, heatmap_count, zernikes, degree = raw.settings[
        :_MOID_FIXED_FIELDS
    ]
    nobjects = _radial_group_count("object", object_count)
    nbins = _radial_group_count("bin", bin_count)
    _require(
        _radial_group_count("heatmap", heatmap_count, minimum=0) == 0,
        f"{module}: heatmap groups are not supported",
    )
    bins_start = _MOID_FIXED_FIELDS + _MOID_GROUP_WIDTH * nobjects
    expected = bins_start + _MOID_GROUP_WIDTH * nbins
    _require(
        len(raw.settings) == expected,
        f"{module} has {len(raw.settings)} settings, expected {expected} for "
        f"{nobjects} object group(s) and {nbins} bin group(s)",
    )
    objects = []
    for offset in range(_MOID_FIXED_FIELDS, bins_start, _MOID_GROUP_WIDTH):
        name, center, _ = raw.settings[offset : offset + _MOID_GROUP_WIDTH]
        _require(
            center == "These objects",
            f"{module}: 'Object to use as center?' = {center!r} for {name!r} "
            "is not supported (only 'These objects' is)",
        )
        _require(name not in objects, f"{module}: duplicate object group {name!r}")
        objects.append(name)
    groups = _parse_radial_bins(raw.settings[bins_start:])
    _require(
        zernikes in _INTENSITY_DISTRIBUTION_ZERNIKES,
        f"{module}: unsupported 'Calculate intensity Zernikes?': {zernikes!r}",
    )
    first, *additional = groups
    return IntensityDistributionStep(
        images=_split_list(images),
        objects=tuple(objects),
        bin_count=first.bin_count,
        wants_scaled=first.wants_scaled,
        maximum_radius=first.maximum_radius,
        zernikes=_INTENSITY_DISTRIBUTION_ZERNIKES[zernikes],
        zernike_degree=int(degree),
        additional_bin_groups=tuple(additional),
    )


def _radial_group_count(name: str, text: str, *, minimum: int = 1) -> int:
    message = (
        f"MeasureObjectIntensityDistribution: {name} group count must be an "
        f"integer >= {minimum}, got {text!r}"
    )
    try:
        count = int(text)
    except ValueError as error:
        raise CppipeError(message) from error
    _require(count >= minimum, message)
    return count


def _parse_radial_bins(settings: tuple[str, ...]) -> list[RadialBinGroup]:
    module = "MeasureObjectIntensityDistribution"
    groups: list[RadialBinGroup] = []
    counts: set[int] = set()
    for offset in range(0, len(settings), _MOID_GROUP_WIDTH):
        scaled, count, radius = settings[offset : offset + _MOID_GROUP_WIDTH]
        _require(scaled in _YES_NO, f"{module}: 'Scale the bins?' requires Yes/No")
        try:
            bins = int(count)
            maximum_radius = float(radius)
        except ValueError as error:
            message = f"{module}: invalid bin count or maximum radius"
            raise CppipeError(message) from error
        _require(bins >= 1, f"{module}: bin count must be positive")
        _require(
            np.isfinite(maximum_radius) and (scaled == "Yes" or maximum_radius > 0),
            f"{module}: maximum radius must be finite and positive for unscaled bins",
        )
        _require(bins not in counts, f"{module}: duplicate bin count {bins}")
        counts.add(bins)
        groups.append(RadialBinGroup(bins, _YES_NO[scaled], maximum_radius))
    return groups


def _translate_measure_texture(raw: _RawModule) -> TextureStep:
    _require(
        raw.variable_revision_number == _MT_REVISION,
        f"MeasureTexture variable_revision_number={raw.variable_revision_number} "
        f"is not supported (only {_MT_REVISION} is)",
    )
    _require(
        len(raw.settings) >= len(_MT_FIELDS),
        f"MeasureTexture has {len(raw.settings)} settings, expected at "
        f"least {len(_MT_FIELDS)} for revision {_MT_REVISION}",
    )
    values = dict(zip(_MT_FIELDS, raw.settings, strict=False))
    scale_count = int(values["scale_count"])
    _require(
        len(raw.settings) == len(_MT_FIELDS) + scale_count,
        f"MeasureTexture has {len(raw.settings)} settings, expected "
        f"{len(_MT_FIELDS)} + {scale_count} scale(s) for revision {_MT_REVISION}",
    )
    _require(
        values["images_or_objects"] in _MT_IMAGES_OR_OBJECTS,
        "unsupported 'Measure whole images or objects?': "
        f"{values['images_or_objects']!r}",
    )
    wants_image, wants_object = _MT_IMAGES_OR_OBJECTS[values["images_or_objects"]]
    scales = tuple(int(s) for s in raw.settings[len(_MT_FIELDS) :])
    return TextureStep(
        images=_split_list(values["images"]),
        objects=_split_list(values["objects"]),
        gray_levels=int(values["gray_levels"]),
        scales=scales,
        wants_image_measurements=wants_image,
        wants_object_measurements=wants_object,
    )


def _translate_measure_colocalization(raw: _RawModule) -> ColocalizationStep:
    _require(
        raw.variable_revision_number == _MC_REVISION,
        f"MeasureColocalization variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_MC_REVISION} is)",
    )
    _require(
        len(raw.settings) == len(_MC_FIELDS),
        f"MeasureColocalization has {len(raw.settings)} settings, "
        f"expected {len(_MC_FIELDS)} for revision {_MC_REVISION}",
    )
    values = dict(zip(_MC_FIELDS, raw.settings, strict=True))
    images = _split_list(values["images"])
    _require(
        len(images) >= _MIN_COLOCALIZATION_IMAGES,
        f"MeasureColocalization needs at least 2 selected images (got {len(images)})",
    )
    _require(
        values["images_or_objects"] in _MC_IMAGES_OR_OBJECTS,
        "unsupported 'Select where to measure correlation': "
        f"{values['images_or_objects']!r}",
    )
    wants_image, wants_object = _MC_IMAGES_OR_OBJECTS[values["images_or_objects"]]
    for flag in (
        "do_corr_and_slope",
        "do_manders",
        "do_rwc",
        "do_overlap",
        "do_costes",
    ):
        _require(
            values[flag] in _YES_NO,
            f"MeasureColocalization requires a Yes/No value for {flag!r}",
        )
    _require(
        values["fast_costes"] in _MC_FAST_COSTES,
        f"unsupported 'Method for Costes thresholding': {values['fast_costes']!r}",
    )
    return ColocalizationStep(
        images=images,
        objects=_split_list(values["objects"]) if wants_object else (),
        threshold_percent=float(values["threshold_percent"]),
        fast_costes=_MC_FAST_COSTES[values["fast_costes"]],
        do_corr_and_slope=_YES_NO[values["do_corr_and_slope"]],
        do_manders=_YES_NO[values["do_manders"]],
        do_rwc=_YES_NO[values["do_rwc"]],
        do_overlap=_YES_NO[values["do_overlap"]],
        do_costes=_YES_NO[values["do_costes"]],
        wants_image_measurements=wants_image,
        wants_object_measurements=wants_object,
    )


def _translate_correct_illumination_calculate(
    raw: _RawModule,
) -> IlluminationCalculateStep:
    _require(
        raw.variable_revision_number == _ICALC_REVISION,
        "CorrectIlluminationCalculate variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_ICALC_REVISION} is)",
    )
    _require(
        len(raw.settings) == len(_ICALC_FIELDS),
        f"CorrectIlluminationCalculate has {len(raw.settings)} settings, "
        f"expected {len(_ICALC_FIELDS)} for revision {_ICALC_REVISION}",
    )
    values = dict(zip(_ICALC_FIELDS, raw.settings, strict=True))
    _require(
        values["each_or_all"] in _ICALC_EACH_OR_ALL,
        f"unknown CorrectIlluminationCalculate each_or_all {values['each_or_all']!r}",
    )
    _require(
        values["each_or_all"] == "Each",
        f"CorrectIlluminationCalculate each_or_all={values['each_or_all']!r} needs "
        "the full image set list (every cycle's own image), which does not fit "
        "load_pipeline's single-image-set Pipeline.run(); call "
        "cp_anywhere.calculate_illumination_across(...) directly on your own "
        "loaded image sequence instead",
    )
    _require(
        values["smoothing_method"]
        in {
            "No smoothing",
            "Median Filter",
            "Gaussian Filter",
            "Fit Polynomial",
            "Smooth to Average",
        },
        f"CorrectIlluminationCalculate smoothing_method={values['smoothing_method']!r} "
        "is an explicit, out-of-scope gap (Convex Hull and Splines are not yet "
        "implemented)",
    )
    _require(
        values["dilate_objects"] in _YES_NO,
        "CorrectIlluminationCalculate requires a Yes/No "
        "'Dilate objects in the final averaged image?' flag",
    )
    return IlluminationCalculateStep(
        input_image=values["input_image"],
        output_image=values["output_image"],
        intensity_choice=values["intensity_choice"],
        dilate_objects=_YES_NO[values["dilate_objects"]],
        object_dilation_radius=int(values["object_dilation_radius"]),
        block_size=int(values["block_size"]),
        rescale_option=values["rescale_option"],
        smoothing_method=values["smoothing_method"],
        automatic_object_width=values["automatic_object_width"],
        object_width=float(values["object_width"]),
        size_of_smoothing_filter=float(values["size_of_smoothing_filter"]),
    )


def _translate_correct_illumination_apply(raw: _RawModule) -> IlluminationApplyStep:
    _require(
        raw.variable_revision_number == _IAPPLY_REVISION,
        "CorrectIlluminationApply variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_IAPPLY_REVISION} is)",
    )
    _require(
        len(raw.settings) % _IAPPLY_SETTINGS_PER_IMAGE == _IAPPLY_TRAILING_SETTINGS,
        f"CorrectIlluminationApply has {len(raw.settings)} settings, which is "
        "not a valid image-group count plus the trailing truncate_low/"
        "truncate_high settings",
    )
    image_count = len(raw.settings) // _IAPPLY_SETTINGS_PER_IMAGE
    images = []
    for i in range(image_count):
        offset = i * _IAPPLY_SETTINGS_PER_IMAGE
        input_image, output_image, illum_image, divide_or_subtract = raw.settings[
            offset : offset + _IAPPLY_SETTINGS_PER_IMAGE
        ]
        _require(
            divide_or_subtract in ("Divide", "Subtract"),
            "unknown CorrectIlluminationApply divide_or_subtract "
            f"{divide_or_subtract!r}",
        )
        images.append(
            IlluminationApplyImage(
                input_image=input_image,
                output_image=output_image,
                illumination_function_image=illum_image,
                divide_or_subtract=divide_or_subtract,
            )
        )
    truncate_low, truncate_high = raw.settings[
        image_count * _IAPPLY_SETTINGS_PER_IMAGE :
    ]
    _require(
        truncate_low in _YES_NO and truncate_high in _YES_NO,
        "CorrectIlluminationApply requires Yes/No truncate_low/truncate_high flags",
    )
    return IlluminationApplyStep(
        images=tuple(images),
        truncate_low=_YES_NO[truncate_low],
        truncate_high=_YES_NO[truncate_high],
    )


def _translate_save_images(raw: _RawModule) -> SaveImagesStep:
    _require(
        raw.variable_revision_number == _SAVE_IMAGES_REVISION,
        f"SaveImages variable_revision_number={raw.variable_revision_number} "
        f"is not supported (only {_SAVE_IMAGES_REVISION} is)",
    )
    _require(
        len(raw.settings) == len(_SAVE_IMAGES_FIELDS),
        f"SaveImages has {len(raw.settings)} settings, expected "
        f"{len(_SAVE_IMAGES_FIELDS)} for revision {_SAVE_IMAGES_REVISION}",
    )
    values = dict(zip(_SAVE_IMAGES_FIELDS, raw.settings, strict=True))
    _require(
        values["save_image_or_figure"] == "Image",
        "SaveImages save_image_or_figure="
        f"{values['save_image_or_figure']!r} is an explicit, out-of-scope "
        'gap (only "Image" is supported, not "Mask"/"Cropping"/'
        '"Movie/Stack")',
    )
    method = values["file_name_method"]
    _require(
        method in {_SAVE_IMAGES_SINGLE_NAME, _SAVE_IMAGES_FROM_SOURCE},
        "SaveImages file_name_method="
        f"{method!r} is out-of-scope "
        "(only Single name and From image filename are supported)",
    )
    _require(
        values["file_format"] in _SAVE_IMAGES_FILE_FORMATS,
        f"SaveImages file_format={values['file_format']!r} is an explicit, "
        f"out-of-scope gap (only {sorted(_SAVE_IMAGES_FILE_FORMATS)!r} are "
        'supported, not "h5")',
    )
    _require(
        values["overwrite"] in _YES_NO,
        "SaveImages requires a Yes/No Overwrite flag",
    )
    _require(
        values["when_to_save"] == "Every cycle",
        "SaveImages: When to save must be Every cycle",
    )
    _require(
        values["update_file_names"] == "No",
        "SaveImages: Record the file and path must be No",
    )
    _require(
        values["create_subdirectories"] == "No",
        "SaveImages: Create subfolders must be No",
    )
    _require(
        values["image_name"].strip() not in {"", "None"},
        "SaveImages: requires a named image_name",
    )
    source = suffix = None
    if method == _SAVE_IMAGES_FROM_SOURCE:
        source = values["file_image_name"]
        _require(
            source.strip() not in {"", "None"},
            "SaveImages: From image filename requires a named file_image_name",
        )
        wants_suffix = values["wants_file_name_suffix"]
        _require(
            wants_suffix in _YES_NO, "SaveImages: Append a suffix must be Yes or No"
        )
        if _YES_NO[wants_suffix]:
            suffix = values["file_name_suffix"]
    naming_text = values["single_file_name"] if source is None else suffix or ""
    _require(
        r"\g<" not in naming_text and "(?<" not in naming_text,
        "SaveImages: filename metadata substitution is not supported",
    )
    compress = False
    if values["file_format"] == "tiff":
        _require(
            values["bit_depth"] in _SAVE_IMAGES_BIT_DEPTHS,
            f"SaveImages: unsupported TIFF bit_depth={values['bit_depth']!r}",
        )
        _require(
            values["tiff_compress"] in _YES_NO,
            "SaveImages: Save with lossless compression must be Yes or No",
        )
        compress = _YES_NO[values["tiff_compress"]]
    return SaveImagesStep(
        image_name=values["image_name"],
        file_name=values["single_file_name"],
        file_format=values["file_format"],
        bit_depth=values["bit_depth"],
        overwrite=_YES_NO[values["overwrite"]],
        file_name_method=method,
        file_image_name=source,
        file_name_suffix=suffix,
        tiff_compress=compress,
        pathname=values["pathname"],
    )


def _translate_export_to_database(raw: _RawModule) -> ExportToDatabaseStep:
    _require(
        raw.variable_revision_number == _ETD_REVISION,
        f"ExportToDatabase variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_ETD_REVISION} is)",
    )
    _require(
        len(raw.settings) >= len(_ETD_FIELDS),
        f"ExportToDatabase has {len(raw.settings)} settings, expected at "
        f"least {len(_ETD_FIELDS)} for revision {_ETD_REVISION}",
    )
    values = dict(zip(_ETD_FIELDS, raw.settings[: len(_ETD_FIELDS)], strict=True))
    expected_total = (
        len(_ETD_FIELDS)
        + _ETD_IMAGE_GROUP_SETTING_COUNT * int(values["image_group_count"])
        + 1  # properties_wants_groups
        + _ETD_GROUP_FIELD_SETTING_COUNT * int(values["group_field_count"])
        + 2  # properties_wants_filters, create_filters_for_plates
        + _ETD_FILTER_FIELD_SETTING_COUNT * int(values["filter_field_count"])
        + 1  # create_workspace_file
        + _ETD_WORKSPACE_MEASUREMENT_SETTING_COUNT
        * int(values["workspace_measurement_count"])
    )
    _require(
        len(raw.settings) == expected_total,
        f"ExportToDatabase has {len(raw.settings)} settings, expected "
        f"{expected_total} for revision {_ETD_REVISION} given its "
        "image/group/filter/workspace-measurement counts",
    )
    _require(
        values["db_type"] == _ETD_DB_TYPE_SQLITE,
        f"ExportToDatabase database type {values['db_type']!r} is an "
        "explicit, out-of-scope gap (only 'SQLite' is supported; this "
        "project never connects to a MySQL server)",
    )
    _require(
        values["separate_object_tables"] == _ETD_SEPARATE_OBJECT_TABLES_PER_OBJECT,
        "ExportToDatabase 'Create one table per object, a single object "
        f"table or a single object view?' = {values['separate_object_tables']!r} "
        "is an explicit, out-of-scope gap (only "
        f"{_ETD_SEPARATE_OBJECT_TABLES_PER_OBJECT!r} is supported; see "
        "ExportToDatabaseStep's own docstring for the "
        'to_parquet(mode="joined") alternative)',
    )
    _require(
        not _YES_NO[values["want_table_prefix"]],
        "ExportToDatabase 'Add a prefix to table names?' = Yes is an "
        "explicit, out-of-scope gap (to_sqlite/to_duckdb always use "
        "CellProfiler's own unprefixed Per_Image/Per_<ObjectName> names)",
    )
    _require(
        values["objects_choice"] in _ETD_OBJECTS_CHOICE,
        "unsupported 'Export measurements for all objects to the "
        f"database?': {values['objects_choice']!r}",
    )
    _require(
        values["allow_overwrite"] in _ETD_OVERWRITE_TO_IF_EXISTS,
        f"unsupported 'Overwrite without warning?': {values['allow_overwrite']!r}",
    )
    objects_choice = _ETD_OBJECTS_CHOICE[values["objects_choice"]]
    return ExportToDatabaseStep(
        sqlite_file=values["sqlite_file"],
        objects_choice=objects_choice,
        objects=(
            _split_list(values["objects_list"]) if objects_choice == "select" else ()
        ),
        if_exists=_ETD_OVERWRITE_TO_IF_EXISTS[values["allow_overwrite"]],
    )


def _translate_measure_object_intensity(raw: _RawModule) -> MeasurementStep:
    _require(
        raw.variable_revision_number == _MEASURE_OBJECT_INTENSITY_REVISION,
        "MeasureObjectIntensity variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_MEASURE_OBJECT_INTENSITY_REVISION} is)",
    )
    images_text, objects_text = raw.settings
    return MeasurementStep(
        module_name="MeasureObjectIntensity",
        family="object_intensity",
        images=_split_list(images_text),
        objects=_split_list(objects_text),
    )


def _translate_measure_image_intensity(raw: _RawModule) -> MeasurementStep:
    _require(
        raw.variable_revision_number == _MEASURE_IMAGE_INTENSITY_REVISION,
        "MeasureImageIntensity variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_MEASURE_IMAGE_INTENSITY_REVISION} is)",
    )
    images_text, wants_objects, _objects_text, _wants_pct, _pct = raw.settings
    _require(
        not _YES_NO[wants_objects],
        "MeasureImageIntensity with 'Measure the intensity only from "
        "areas enclosed by objects?' = Yes is an explicit, out-of-scope "
        "gap (object-restricted MeasureImageIntensity; see "
        "spec/compatibility.md)",
    )
    return MeasurementStep(
        module_name="MeasureImageIntensity",
        family="image_intensity",
        images=_split_list(images_text),
        objects=(),
    )


def _translate_measure_object_neighbors(raw: _RawModule) -> MeasurementStep:
    _require(
        raw.variable_revision_number == _MEASURE_OBJECT_NEIGHBORS_REVISION,
        "MeasureObjectNeighbors variable_revision_number="
        f"{raw.variable_revision_number} is not supported (only "
        f"{_MEASURE_OBJECT_NEIGHBORS_REVISION} is)",
    )
    (
        object_name,
        neighbors_name,
        distance_method,
        distance,
        wants_excluded_objects,
        *_rest,
    ) = raw.settings
    _require(
        object_name == neighbors_name,
        "MeasureObjectNeighbors is only supported for an object set against "
        f"itself (got {object_name!r} against {neighbors_name!r}); "
        "cross-object-set neighbors are an explicit, out-of-scope gap "
        "(see spec/compatibility.md)",
    )
    _require(
        distance_method
        in ("Adjacent", "Expand until adjacent", "Within a specified distance"),
        f"MeasureObjectNeighbors distance method {distance_method!r} is not supported",
    )
    radius = None
    if distance_method == "Within a specified distance":
        _require(
            re.fullmatch(r"\+?[0-9]+", distance) is not None,
            "Neighbor distance must be a positive integer",
        )
        try:
            radius = int(distance)
        except ValueError as exc:
            raise CppipeError("Neighbor distance does not fit in uint32") from exc
        _require(
            1 <= radius <= _MAX_NEIGHBOR_DISTANCE,
            "Neighbor distance must be a positive integer that fits in uint32",
        )
    return MeasurementStep(
        module_name="MeasureObjectNeighbors",
        family="neighbors",
        images=(),
        objects=(object_name,),
        wants_excluded_objects=_YES_NO[wants_excluded_objects],
        wants_expand=distance_method == "Expand until adjacent",
        neighbors_distance=radius,
    )


_IMAGE_MATH_REVISION = 5
_IMAGE_MATH_HEADER = 9
_IMAGE_MATH_OPERAND = 4
_IMAGE_NDIM = 2


def _translate_image_math(raw: _RawModule) -> ImageMathStep:
    _require(
        raw.variable_revision_number == _IMAGE_MATH_REVISION,
        f"ImageMath requires revision {_IMAGE_MATH_REVISION}",
    )
    values = list(raw.settings)
    operand_count, remainder = divmod(
        len(values) - _IMAGE_MATH_HEADER, _IMAGE_MATH_OPERAND
    )
    _require(
        operand_count >= 2 and not remainder,  # noqa: PLR2004 -- CellProfiler pads to two operands.
        "ImageMath revision 5 requires at least two operand blocks",
    )
    _require(
        values[0] == "None" and values[9] == "Image" and float(values[1]) == 1,
        "ImageMath supports only a single image with operation 'None' and exponent 1",
    )
    flags = values[4:8]
    _require(
        all(value in _YES_NO for value in flags), "ImageMath requires Yes/No flags"
    )
    input_factor, output_factor, addend = map(float, (values[11], values[2], values[3]))
    _require(
        all(isfinite(x) for x in (input_factor, output_factor, addend)),
        "ImageMath factors and addend must be finite",
    )
    _require(
        all(name.strip() and name != "None" for name in (values[10], values[8])),
        "ImageMath requires named input and output images",
    )
    return ImageMathStep(
        values[10],
        values[8],
        input_factor,
        output_factor,
        addend,
        _YES_NO[flags[0]],
        _YES_NO[flags[1]],
        _YES_NO[flags[2]],
    )


@dataclass(frozen=True)
class FlagCriterion:
    """One `Flag is based on:` criterion of `FlagImage`.

    ``source`` is one of ``"image"`` (Whole-image measurement),
    ``"average_objects"`` (Average measurement for all objects in each
    image), ``"all_objects"`` (Measurements for all objects in each
    image), or ``"rules"`` (a CellProfiler Analyst rules file). The
    remaining fields only matter for their source.
    """

    measurement: str = ""
    minimum: float | None = None
    maximum: float | None = None
    source: str = "image"
    object_name: str | None = None
    rules_directory: str | None = None
    rules_file: str | None = None
    rules_classes: tuple[int, ...] = ()
    allow_fuzzy: bool = False


@dataclass(frozen=True)
class ImageFlag:
    name: str
    all: bool
    skip: bool
    criteria: tuple[FlagCriterion, ...]


@dataclass(frozen=True)
class FlagImageStep:
    """Thresholds on measurements, in saved flag order.

    A step that runs before segmentation reads image columns only. A
    step that follows measurement modules, or that reads per-object
    measurements, is ``late``: the runner evaluates it once the
    measurement table exists.
    """

    flags: tuple[ImageFlag, ...]
    ignore_on_last: bool = False
    late: bool = False

    def evaluate(
        self,
        measurements: Mapping[str, Any],
        *,
        objects: Mapping[str, Any] | None = None,
        rules: Mapping[str, str] | None = None,
        last_image_set: bool = False,
    ) -> tuple[dict[str, int], bool]:
        """Return named flags (0/1) and whether the field must be skipped."""
        results: dict[str, int] = {}
        skip = False
        for flag in self.flags:
            failed = flag.all
            for criterion in flag.criteria:
                outside = _criterion_fails(
                    criterion,
                    measurements,
                    results,
                    objects or {},
                    rules or {},
                )
                failed = (failed and outside) if flag.all else (failed or outside)
            results[flag.name] = int(failed)
            skip = skip or (failed and flag.skip)
        return results, skip and not (self.ignore_on_last and last_image_set)

    def reads_objects(self) -> bool:
        """True when any criterion reads per-object measurements."""
        return any(
            criterion.source in ("average_objects", "all_objects")
            for flag in self.flags
            for criterion in flag.criteria
        )


def _criterion_fails(  # noqa: C901
    criterion: FlagCriterion,
    measurements: Mapping[str, Any],
    earlier: Mapping[str, Any],
    objects: Mapping[str, Mapping[str, Sequence[float]]],
    rules: Mapping[str, str],
) -> bool:
    def outside(low: float, high: float) -> bool:
        return (criterion.minimum is not None and low < criterion.minimum) or (
            criterion.maximum is not None and high > criterion.maximum
        )

    def image_value(name: str) -> float:
        if name in earlier:
            return float(earlier[name])
        value = measurements.get(name)
        if value is None:
            msg = f"FlagImage needs a prior image measurement {name!r}"
            raise CppipeError(msg)
        return float(value)

    def object_values() -> Sequence[float]:
        name = criterion.object_name or ""
        try:
            return objects[name][criterion.measurement]
        except KeyError as error:
            msg = (
                f"FlagImage needs a prior measurement {name!r} "
                f"{criterion.measurement!r}"
            )
            raise CppipeError(msg) from error

    if criterion.source == "image":
        return outside(
            image_value(criterion.measurement), image_value(criterion.measurement)
        )
    if criterion.source == "average_objects":
        data = object_values()
        if not len(data):
            return True
        mean = float(np.mean(np.asarray(data, dtype=float)))
        return outside(mean, mean)
    if criterion.source == "all_objects":
        data = object_values()
        if not len(data):
            return True
        array = np.asarray(data, dtype=float)
        return outside(float(np.min(array)), float(np.max(array)))
    if criterion.source == "rules":
        return _rules_fail(criterion, measurements, earlier, objects, rules)
    raise CppipeError(f"FlagImage has unsupported flag source {criterion.source!r}")


def _rules_fail(
    criterion: FlagCriterion,
    measurements: Mapping[str, Any],
    earlier: Mapping[str, Any],
    objects: Mapping[str, Mapping[str, Sequence[float]]],
    rules: Mapping[str, str],
) -> bool:
    file = criterion.rules_file or ""
    text = rules.get(file)
    if text is None:
        msg = f"FlagImage needs the text of rules file {file!r}"
        raise CppipeError(msg)
    parsed = parse_rules(text)
    columns: list[tuple[str, str]] = [("Image", name) for name in measurements]
    columns.extend(("Image", name) for name in earlier)
    if any(rule.object_name != "Image" for rule in parsed):
        msg = (
            f"FlagImage: the rules listed in {file!r} describe "
            "objects instead of images"
        )
        raise CppipeError(msg)
    for rule in parsed:
        if not closest_measurement_name(
            columns,
            "Image",
            rule.feature,
            full=True,
            allow_fuzzy=criterion.allow_fuzzy,
        ):
            msg = (
                "FlagImage: the rule described by "
                f"{rule.feature!r} has not been measured earlier in the pipeline"
            )
            raise CppipeError(msg)
    image = {name: float(value) for name, value in {**measurements, **earlier}.items()}
    try:
        scores = score_rules(
            parsed, {"Image": image}, allow_fuzzy=criterion.allow_fuzzy
        )
    except ValueError as error:
        msg = f"FlagImage rules file {file!r}: {error}"
        raise CppipeError(msg) from error
    return classes_hit(scores, criterion.rules_classes)


_FLAG_SOURCE = {
    # `Flag is based on` values and the plan's criterion `source` names.
    "Whole-image measurement": "image",
    "Average measurement for all objects in each image": "average_objects",
    "Measurements for all objects in each image": "all_objects",
    "Rules": "rules",
}
_RULES = "Rules"

_FLAG_IMAGE_REVISION = 5
_FLAG_FIELDS = 5
_FLAG_CRITERION_FIELDS = 11
_QC_MIN_HEADER_FIELDS = 2
_QUALITY_REVISION = 6
_QUALITY_MAX_COUNT = 0xFFFF_FFFF


def _flag_bound(enabled: str, text: str) -> float | None:
    _require(enabled in _YES_NO, "FlagImage requires Yes/No threshold switches")
    if enabled == "No":
        return None
    value = float(text)
    _require(isfinite(value), "FlagImage threshold must be finite")
    return value


_FLAG_DIRECTORY_CHOICES = (
    "Default Input Folder",
    "Default Output Folder",
    "Default Input Folder sub-folder",
    "Default Output Folder sub-folder",
    "Elsewhere...",
)


def _rules_criterion(
    directory: str,
    file: str,
    classes: str,
    fuzzy: str,
    module: str,
) -> FlagCriterion:
    choice, _, _explicit = directory.partition("|")
    _require(
        choice in _FLAG_DIRECTORY_CHOICES,
        f"{module} rules file location {directory!r} is not supported",
    )
    _require(
        bool(file.strip()) and file.strip() not in (".", ".."),
        f"{module} rules file must be a plain file name, got {file!r}",
    )
    _require(
        not any(bad in file for bad in ("/", "\\", ":", "\0")),
        f"{module} rules file must be a plain file name, got {file!r}",
    )
    parsed_classes = []
    for raw_class in classes.split(","):
        class_text = raw_class.strip()
        _require(
            class_text.isascii() and class_text.isdigit() and int(class_text) > 0,
            f"{module} rules class numbers start at 1, got {class_text!r}",
        )
        parsed_classes.append(int(class_text))
    _require(
        fuzzy in _YES_NO,
        f"{module} requires a Yes/No fuzzy matching switch",
    )
    return FlagCriterion(
        source="rules",
        rules_directory=directory,
        rules_file=file,
        rules_classes=tuple(parsed_classes),
        allow_fuzzy=_YES_NO[fuzzy],
    )


def _translate_flag_image(raw: _RawModule) -> FlagImageStep:
    _require(
        raw.variable_revision_number == _FLAG_IMAGE_REVISION,
        "FlagImage requires revision 5",
    )
    values = raw.settings
    _require(
        len(values) >= _QC_MIN_HEADER_FIELDS,
        "FlagImage is missing the flag count or last-cycle setting",
    )
    _require(
        values[-1] in _YES_NO,
        "FlagImage requires a Yes/No 'Ignore flag skips on last cycle?' switch",
    )
    ignore_on_last = _YES_NO[values[-1]]
    flag_count = int(values[0])
    _require(flag_count > 0, "FlagImage needs a positive flag count")
    position = 1
    flags = []
    for _ in range(flag_count):
        end = position + _FLAG_FIELDS
        _require(end < len(values), "FlagImage has an incomplete flag group")
        count, category, name, combination, skip = values[position:end]
        _require(
            bool(category.strip() and name.strip()),
            "FlagImage category and name must not be empty",
        )
        _require(
            combination in ("Flag if all fail", "Flag if any fail"),
            f"FlagImage has unsupported combination {combination!r}",
        )
        _require(skip in _YES_NO, "FlagImage requires a Yes/No skip switch")
        position = end
        criteria_count = int(count)
        _require(criteria_count > 0, "FlagImage needs a positive measurement count")
        criteria = []
        for _ in range(criteria_count):
            end = position + _FLAG_CRITERION_FIELDS
            _require(end < len(values), "FlagImage has an incomplete measurement group")
            (
                source,
                object_name,
                measurement,
                has_min,
                minimum,
                has_max,
                maximum,
                directory,
                file,
                classes,
                fuzzy,
            ) = values[position:end]
            _require(
                source in _FLAG_SOURCE,
                f"FlagImage has unsupported flag source {source!r}",
            )
            _require(
                source != "Classifier",
                "FlagImage does not support the "
                f"{source!r} source: CellProfiler Analyst classifier files "
                "are not supported",
            )
            if source == _RULES:
                criteria.append(
                    _rules_criterion(directory, file, classes, fuzzy, "FlagImage")
                )
            else:
                _require(
                    bool(measurement.strip() and measurement != "None"),
                    "FlagImage requires a named measurement",
                )
                reads = source != "Whole-image measurement"
                _require(
                    not reads or (bool(object_name.strip()) and object_name != "None"),
                    "FlagImage requires a named object",
                )
                criteria.append(
                    FlagCriterion(
                        measurement,
                        _flag_bound(has_min, minimum),
                        _flag_bound(has_max, maximum),
                        _FLAG_SOURCE[source],
                        None if source == "Whole-image measurement" else object_name,
                    )
                )
            position = end
        flags.append(
            ImageFlag(
                f"{category}_{name}",
                combination == "Flag if all fail",
                _YES_NO[skip],
                tuple(criteria),
            )
        )
    _require(
        position == len(values) - 1,
        "FlagImage has unexpected settings after the flag groups",
    )
    return FlagImageStep(tuple(flags), ignore_on_last)


@dataclass(frozen=True)
class QualityGroup:
    images: tuple[str, ...]
    blur_scales: tuple[int, ...]
    saturation: bool
    include_scaling: bool
    intensity: bool = False
    all_thresholds: bool = False
    thresholds: tuple[QualityThresholdGroup, ...] = ()


@dataclass(frozen=True)
class QualityThresholdGroup:
    """One `Select a thresholding method` group of `MeasureImageQuality`."""

    method: str
    object_fraction: float
    two_class: bool
    weighted_variance: bool
    middle_to_foreground: bool


@dataclass(frozen=True)
class ImageQualityStep:
    all_loaded: bool
    groups: tuple[QualityGroup, ...]


def _quality_count(value: str) -> int:
    count = int(value)
    _require(
        0 < count <= _QUALITY_MAX_COUNT,
        "MeasureImageQuality requires positive 32-bit counts and scales",
    )
    return count


def _quality_group(
    values: tuple[str, ...], scale_count: int, all_loaded: bool
) -> QualityGroup:
    names, scaling, blur, *tail = values
    images = (
        ()
        if all_loaded
        else tuple(name.strip() for name in names.split(",") if name.strip())
    )
    saturation, intensity, threshold, use_all, *groups = tail[scale_count:]
    _require(
        all_loaded or bool(images),
        "MeasureImageQuality Select... requires named images",
    )
    _require(
        all(
            value in _YES_NO
            for value in (scaling, blur, saturation, intensity, threshold, use_all)
        ),
        "MeasureImageQuality requires Yes/No switches",
    )
    scales = tuple(map(_quality_count, tail[:scale_count])) if blur == "Yes" else ()
    parsed: list[QualityThresholdGroup] = []
    if threshold == "Yes":
        for start in range(0, len(groups), 5):
            method, fraction, classes, variance, middle = groups[start : start + 5]
            parsed.append(_threshold_group(method, fraction, classes, variance, middle))
    return QualityGroup(
        images,
        scales,
        _YES_NO[saturation],
        _YES_NO[scaling],
        _YES_NO[intensity],
        _YES_NO[use_all],
        tuple(parsed),
    )


def _threshold_group(
    method: str, fraction: str, classes: str, variance: str, middle: str
) -> QualityThresholdGroup:
    if method not in _THRESHOLD_METHODS:
        raise CppipeError(
            f"MeasureImageQuality does not support thresholding method {method!r}"
        )
    try:
        value = float(fraction)
    except ValueError:
        value = float("nan")
    _require(
        0.0 < value < 1.0,
        "MeasureImageQuality requires an object fraction between 0 and 1, "
        f"exclusive, got {fraction!r}",
    )
    _require(
        classes in ("Two classes", "Three classes"),
        "MeasureImageQuality requires 'Two classes' or 'Three classes' "
        f"thresholding, got {classes!r}",
    )
    _require(
        variance in ("Weighted variance", "Entropy"),
        "MeasureImageQuality requires weighted variance or entropy "
        f"minimization, got {variance!r}",
    )
    _require(
        middle in ("Foreground", "Background"),
        "MeasureImageQuality requires assigning the middle intensity class "
        f"to the foreground or background, got {middle!r}",
    )
    return QualityThresholdGroup(
        method,
        value,
        classes == "Two classes",
        variance == "Weighted variance",
        middle == "Foreground",
    )


def _translate_image_quality(raw: _RawModule) -> ImageQualityStep:
    values = raw.settings
    _require(
        raw.variable_revision_number == _QUALITY_REVISION,
        "MeasureImageQuality requires revision 6",
    )
    _require(
        len(values) >= _QC_MIN_HEADER_FIELDS,
        "MeasureImageQuality is missing image group count",
    )
    choice, count_text, *_ = values
    _require(
        choice in ("All loaded images", "Select..."),
        f"MeasureImageQuality unsupported image choice {choice!r}",
    )
    all_loaded = choice == "All loaded images"
    count = _quality_count(count_text)
    position = 2 + 2 * count
    _require(
        position <= len(values), "MeasureImageQuality has incomplete image group counts"
    )
    _require(
        not all_loaded or count == 1,
        "MeasureImageQuality All loaded images requires one image group",
    )
    groups = []
    for i in range(2, position, 2):
        scales, thresholds = map(_quality_count, values[i : i + 2])
        end = position + 7 + scales + 5 * thresholds
        _require(
            end <= len(values),
            "MeasureImageQuality has an incomplete image quality group",
        )
        groups.append(_quality_group(values[position:end], scales, all_loaded))
        position = end
    _require(
        position == len(values),
        "MeasureImageQuality has unexpected settings after the image quality groups",
    )
    # CellProfiler refuses to validate a module that writes a column twice.
    seen: set[str] = set()
    for group in groups:
        if not group.all_thresholds and not group.thresholds:
            continue
        specs: tuple[QualityThresholdGroup, ...] = (
            _ALL_THRESHOLD_SUFFIX_SPECS if group.all_thresholds else group.thresholds
        )
        for spec in specs:
            suffix = _threshold_suffix(spec)
            if suffix in seen:
                raise CppipeError(
                    "MeasureImageQuality writes the column "
                    f"ImageQuality_Threshold{suffix}_<image> twice"
                )
            seen.add(suffix)
    return ImageQualityStep(all_loaded, tuple(groups))


def _threshold_suffix(spec: QualityThresholdGroup) -> str:
    """The per-image name part, matching `MeasureImageQuality`.

    CellProfiler distinguishes Otsu variants by class count, variance
    minimization, and where the middle class goes, and the MoG variants by
    the object fraction truncated to a whole percent.
    """
    if spec.method == "Otsu":
        scale = "3" if not spec.two_class else "2"
        if not spec.two_class:
            scale += "F" if spec.middle_to_foreground else "B"
        return scale + ("W" if spec.weighted_variance else "S")
    if spec.method == "MoG":
        return str(int(spec.object_fraction * 100))
    return spec.method


# The 15 threshold variants `Use all thresholding methods?: Yes` expands to,
# in CellProfiler's own order.
_ALL_THRESHOLD_SUFFIX_SPECS = tuple(
    QualityThresholdGroup(*spec)
    for spec in (
        ("Otsu", 0.1, True, True, True),
        ("Otsu", 0.1, True, False, True),
        ("Otsu", 0.1, False, True, True),
        ("Otsu", 0.1, False, True, False),
        ("Otsu", 0.1, False, False, True),
        ("Otsu", 0.1, False, False, False),
        ("MoG", 0.05, True, True, True),
        ("MoG", 0.25, True, True, True),
        ("MoG", 0.75, True, True, True),
        ("MoG", 0.95, True, True, True),
        ("Background", 0.1, True, True, True),
        ("RobustBackground", 0.1, True, True, True),
        ("RidlerCalvard", 0.1, True, True, True),
        ("Kapur", 0.1, True, True, True),
        ("MCT", 0.1, True, True, True),
    )
)


def _translate_overlay_outlines(raw: _RawModule) -> OverlayStep:
    _require(
        raw.variable_revision_number == _OVERLAY_REVISION,
        f"OverlayOutlines: variable_revision_number={raw.variable_revision_number} "
        f"is not supported (only {_OVERLAY_REVISION} is)",
    )
    try:
        return translate_overlay(raw.settings)
    except ValueError as error:
        msg = f"OverlayOutlines: {error}"
        raise CppipeError(msg) from error


_IMAGE_GEOMETRY = frozenset(
    {
        "image_skeleton",
        "image_area_occupied",
        "image_overlap",
        "object_overlap",
        "object_skeleton",
    }
)


def _measure_object_skeleton(
    step: MeasurementStep,
    images: Mapping[str, np.ndarray],
    objects: Mapping[str, np.ndarray],
    result: MeasurementResult,
) -> tuple[np.ndarray | None, SkeletonGraph | None]:
    (name,) = step.images
    (seed,) = step.objects
    _require(name in images, f"{step.module_name} needs image {name!r}")
    _require(seed in objects, _missing_objects(step.module_name, seed))
    try:
        intensity = step.skeleton_graph_intensity
        if intensity is not None:
            _require(
                intensity in images,
                f"{step.module_name} needs graph intensity image {intensity!r}",
            )
        output = _native.measure_object_skeleton(
            np.ascontiguousarray(images[name], dtype=np.float64),
            objects[seed],
            name,
            (step.skeleton_max_hole, step.skeleton_branchpoint_name is not None),
            np.ascontiguousarray(images[intensity], dtype=np.float64)
            if intensity is not None
            else None,
        )
    except ValueError as error:
        raise CppipeError(f"{step.module_name}: {error}") from error
    cols = output["columns"]
    result.features.setdefault(seed, {}).update(cols)
    result.object_ids.setdefault(
        seed, np.arange(1, len(next(iter(cols.values()))) + 1, dtype=np.int64)
    )
    branchpoints = output["branchpoints"]
    graph = output["graph"]
    return (
        branchpoints.reshape((*images[name].shape, 3)).astype(np.float32)
        if branchpoints is not None
        else None,
        SkeletonGraph(*graph) if graph is not None else None,
    )


def _translate_object_skeleton(raw: _RawModule) -> MeasurementStep:
    revision, count = 3, 11
    _require(
        raw.variable_revision_number == revision and len(raw.settings) == count,
        f"{raw.name} requires revision {revision} and {count} settings",
    )
    seed, skeleton, branch_image, branch_name, fill, hole, graph, intensity, *_ = (
        raw.settings
    )
    _require(
        all(flag in _YES_NO for flag in (branch_image, fill, graph)),
        f"{raw.name} requires Yes or No for its output and fill settings",
    )
    _require(
        branch_image == "No" or branch_name not in ("", "None"),
        f"{raw.name} requires a branchpoint image name",
    )
    _require(
        graph == "No" or intensity not in ("", "None"),
        f"{raw.name} requires a graph intensity image",
    )
    _require(
        all(n not in ("", "None") for n in (seed, skeleton)),
        f"{raw.name} requires a named skeleton and seed object set",
    )
    max_hole = int(hole) if _YES_NO[fill] else None
    if max_hole is not None:
        _require(
            1 <= max_hole <= np.iinfo(np.uint32).max,
            f"{raw.name}: invalid maximum hole size",
        )
    return MeasurementStep(
        raw.name,
        "object_skeleton",
        (skeleton,),
        (seed,),
        skeleton_max_hole=max_hole,
        skeleton_branchpoint_name=branch_name if branch_image == "Yes" else None,
        skeleton_graph_intensity=intensity if graph == "Yes" else None,
    )


def _measure_overlap(
    step: MeasurementStep,
    images: Mapping[str, np.ndarray],
    objects: Mapping[str, np.ndarray],
    masks: Mapping[str, np.ndarray],
) -> dict[str, float]:
    src = objects if step.objects else images
    truth, test = step.objects or step.images
    for name in (truth, test):
        _require(name in src, f"{step.module_name} needs input {name!r}")
    try:
        if step.objects:
            return _native.measure_object_overlap(
                src[truth], src[test], truth, test, step.overlap_emd
            )
        truth_mask = masks.get(truth)
        test_mask = masks.get(test)
        return _native.measure_image_overlap(
            np.ascontiguousarray(src[truth], dtype=np.float64),
            np.ascontiguousarray(src[test], dtype=np.float64),
            test,
            step.overlap_emd,
            None
            if truth_mask is None
            else np.ascontiguousarray(truth_mask, dtype=np.float64),
            None
            if test_mask is None
            else np.ascontiguousarray(test_mask, dtype=np.float64),
        )
    except ValueError as error:
        raise CppipeError(f"{step.module_name}: {error}") from error


def _translate_overlap(raw: _RawModule) -> MeasurementStep:
    is_object = raw.name == "MeasureObjectOverlap"
    revision = 2 if is_object else 5
    setting_count = 7
    _require(
        raw.variable_revision_number == revision and len(raw.settings) == setting_count,
        f"{raw.name} requires revision {revision} and {setting_count} settings",
    )
    truth, test, emd, points, method, distance, penalize = raw.settings
    opts = None
    _require(emd in _YES_NO, f"{raw.name}: Earth Mover's Distance requires Yes or No")
    if _YES_NO[emd]:
        _require(
            method in ("K Means", "Skeleton"),
            f"{raw.name}: unsupported Earth Mover's Distance decimation {method!r}",
        )
        max_points, max_distance = int(points), int(distance)
        max_int = np.iinfo(np.int32).max
        _require(
            1 <= max_points <= max_int
            and 1 <= max_distance <= max_int
            and penalize in _YES_NO,
            f"{raw.name}: invalid Earth Mover's Distance settings",
        )
        opts = (
            "skeleton" if method == "Skeleton" else "kmeans",
            max_points,
            max_distance,
            _YES_NO[penalize],
        )
    _require(
        all(name not in ("", "None") for name in (truth, test)),
        f"{raw.name} requires named ground truth and test inputs",
    )
    return MeasurementStep(
        raw.name,
        "object_overlap" if is_object else "image_overlap",
        () if is_object else (truth, test),
        (truth, test) if is_object else (),
        overlap_emd=opts,
    )


def _measure_area_occupied(
    step: MeasurementStep,
    images: Mapping[str, np.ndarray],
    objects: Mapping[str, np.ndarray],
    spacing: tuple[float, float, float] | None,
) -> dict[str, float]:
    columns = {}
    try:
        for name in step.images:
            _require(name in images, f"{step.module_name} needs image {name!r}")
            area, perimeter, total = _native.measure_binary_area(
                np.ascontiguousarray(images[name], dtype=np.float64), spacing
            )
            columns.update(
                _area_columns(name, images[name].ndim, area, perimeter, total)
            )
        for name in step.objects:
            _require(name in objects, _missing_objects(step.module_name, name))
            area, perimeter, total = _native.measure_object_area(
                np.ascontiguousarray(objects[name], dtype=np.uint32)
            )
            columns.update(
                _area_columns(name, objects[name].ndim, area, perimeter, total)
            )
    except ValueError as error:
        raise CppipeError(f"{step.module_name}: {error}") from error
    return columns


def _area_columns(
    name: str, ndim: int, area: float, perimeter: float, total: float
) -> dict[str, float]:
    keys = (
        ("AreaOccupied", "Perimeter", "TotalArea")
        if ndim == _IMAGE_NDIM
        else ("VolumeOccupied", "SurfaceArea", "TotalVolume")
    )
    return {
        f"AreaOccupied_{key}_{name}": value
        for key, value in zip(keys, (area, perimeter, total), strict=True)
    }


def _measure_image_skeleton(
    step: MeasurementStep, images: Mapping[str, np.ndarray]
) -> dict[str, int]:
    (name,) = step.images
    _require(name in images, f"MeasureImageSkeleton needs image {name!r}, not provided")
    try:
        branches, endpoints = _native.measure_image_skeleton(
            np.ascontiguousarray(images[name], dtype=np.float64)
        )
    except ValueError as error:
        raise CppipeError(f"MeasureImageSkeleton: {error}") from error
    return {
        f"Skeleton_Branches_{name}": branches,
        f"Skeleton_Endpoints_{name}": endpoints,
    }


def _translate_measure_image_skeleton(raw: _RawModule) -> MeasurementStep:
    _require(
        raw.variable_revision_number == 1 and len(raw.settings) == 1,
        "MeasureImageSkeleton requires revision 1 and one image setting",
    )
    (name,) = raw.settings
    _require(name not in ("", "None"), "MeasureImageSkeleton requires a skeleton image")
    return MeasurementStep("MeasureImageSkeleton", "image_skeleton", (name,), ())


def _translate_measure_image_area_occupied(raw: _RawModule) -> MeasurementStep:
    module = "MeasureImageAreaOccupied"
    revision, setting_count = 5, 3
    _require(
        raw.variable_revision_number == revision and len(raw.settings) == setting_count,
        f"{module} requires revision {revision} and {setting_count} settings",
    )
    mode, images_text, objects_text = raw.settings
    wants_images = mode in ("Binary Image", "Both")
    wants_objects = mode in ("Objects", "Both")
    _require(wants_images or wants_objects, f"{module}: unsupported mode {mode!r}")
    images = _split_list(images_text) if wants_images else ()
    objects = _split_list(objects_text) if wants_objects else ()
    for active, names in ((wants_images, images), (wants_objects, objects)):
        _require(
            not active or (bool(names) and len(set(names)) == len(names)),
            f"{module} requires nonempty, unique names in each selected list",
        )
    return MeasurementStep(module, "image_area_occupied", images, objects)


_TRANSLATORS = {
    "Watershed": _translate_watershed,
    "MeasureImageAreaOccupied": _translate_measure_image_area_occupied,
    "MeasureImageSkeleton": _translate_measure_image_skeleton,
    "MeasureImageOverlap": _translate_overlap,
    "MeasureObjectOverlap": _translate_overlap,
    "MeasureObjectSkeleton": _translate_object_skeleton,
    "OverlayOutlines": _translate_overlay_outlines,
    "MeasureImageQuality": _translate_image_quality,
    "FlagImage": _translate_flag_image,
    "ImageMath": _translate_image_math,
    "IdentifyPrimaryObjects": _translate_identify_primary_objects,
    "MeasureObjectSizeShape": _translate_measure_object_size_shape,
    "MeasureGranularity": _translate_measure_granularity,
    "MeasureObjectIntensityDistribution": (
        _translate_measure_object_intensity_distribution
    ),
    "MeasureTexture": _translate_measure_texture,
    "MeasureColocalization": _translate_measure_colocalization,
    "ExportToDatabase": _translate_export_to_database,
    "CorrectIlluminationCalculate": _translate_correct_illumination_calculate,
    "CorrectIlluminationApply": _translate_correct_illumination_apply,
    "SaveImages": _translate_save_images,
    "IdentifySecondaryObjects": _translate_identify_secondary_objects,
    "IdentifyTertiaryObjects": _translate_identify_tertiary_objects,
    "MeasureObjectIntensity": _translate_measure_object_intensity,
    "MeasureImageIntensity": _translate_measure_image_intensity,
    "MeasureObjectNeighbors": _translate_measure_object_neighbors,
}


def _cp_converted_pixels(array: np.ndarray) -> np.ndarray:
    """Replicate real CellProfiler's ``Image(..., convert=True)`` pixel
    conversion exactly (cellprofiler_core ``_image.py``'s ``set_image``):
    unsigned integers are downcast to float32 then divided by their
    dtype's max (2^bits - 1); signed integers additionally shift by the
    dtype minimum and clip to [0, 1]; floats are only downcast to
    float32; booleans pass through unchanged. Returns float64 so the
    measurement cores receive their usual dtype."""
    if array.dtype == np.bool_:
        return np.asarray(array, dtype=np.float64)
    if np.issubdtype(array.dtype, np.floating):
        return array.astype(np.float32).astype(np.float64)
    info = np.iinfo(array.dtype)
    converted = array.astype(np.float32)
    if np.issubdtype(array.dtype, np.signedinteger):
        # Real CP shifts by the dtype minimum, then divides by
        # (2^bits - 1) -- i.e. the full signed range -- and clips.
        converted -= np.float32(info.min)
        converted /= np.float32(info.max - info.min)
        converted = np.clip(converted, 0.0, 1.0)
    else:
        converted /= np.float32(info.max)
    return converted.astype(np.float64)


@dataclass
class Pipeline:
    """A ``.cppipe`` file's translated, ``cp_anywhere``-runnable steps.

    Not a full pipeline executor: file-matching/grouping modules
    (``Images``, ``Metadata``, ``NamesAndTypes``, ``Groups``, ...) are
    listed in :attr:`skipped_modules`, not run -- the caller supplies
    already-loaded image arrays by name via :meth:`run`.
    """

    segmentation_steps: list[SegmentationStep] = field(default_factory=list)
    watershed_steps: list[WatershedStep] = field(default_factory=list)
    secondary_steps: list[SecondaryObjectsStep] = field(default_factory=list)
    tertiary_steps: list[TertiaryObjectsStep] = field(default_factory=list)
    measurement_steps: list[MeasurementStep] = field(default_factory=list)
    granularity_steps: list[GranularityStep] = field(default_factory=list)
    intensity_distribution_steps: list[IntensityDistributionStep] = field(
        default_factory=list
    )
    texture_steps: list[TextureStep] = field(default_factory=list)
    colocalization_steps: list[ColocalizationStep] = field(default_factory=list)
    export_steps: list[ExportToDatabaseStep] = field(default_factory=list)
    illumination_calculate_steps: list[IlluminationCalculateStep] = field(
        default_factory=list
    )
    illumination_apply_steps: list[IlluminationApplyStep] = field(default_factory=list)
    save_images_steps: list[SaveImagesStep] = field(default_factory=list)
    overlay_outlines_steps: list[OverlayStep] = field(default_factory=list)
    skipped_modules: list[str] = field(default_factory=list)
    image_math_steps: list[ImageMathStep] = field(default_factory=list)
    image_step_order: list[str] = field(default_factory=list)
    flag_image_steps: list[FlagImageStep] = field(default_factory=list)
    image_quality_steps: list[ImageQualityStep] = field(default_factory=list)
    voxel_spacing_zyx: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        # Keep validation metadata and the Python-only rules texts out of the
        # declared plan schema.
        self._object_order_error: str | None = None
        self.rules_text: dict[str, str] = {}

    def prepare_images(self, images: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Return inputs and prepared planes without modifying the caller's arrays."""
        return self._prepare_with_quality(images, {})[0]

    def _prepare_with_quality(
        self,
        images: Mapping[str, np.ndarray],
        scaling: Mapping[str, float],
        last_image_set: bool = False,
        masks: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float | int], bool]:
        if any(
            name not in images or not isfinite(value) or value <= 0
            for name, value in scaling.items()
        ):
            raise CppipeError(
                "image scaling must name a supplied image and be finite and positive"
            )
        all_images = dict(images)
        columns: dict[str, float | int] = {}
        quality = iter(self.image_quality_steps)
        flags = iter(self.flag_image_steps)
        groups = {
            "CorrectIlluminationCalculate": iter(self.illumination_calculate_steps),
            "CorrectIlluminationApply": iter(self.illumination_apply_steps),
            "ImageMath": iter(self.image_math_steps),
        }
        order = self.image_step_order or (
            ["CorrectIlluminationCalculate"] * len(self.illumination_calculate_steps)
            + ["CorrectIlluminationApply"] * len(self.illumination_apply_steps)
            + ["ImageMath"] * len(self.image_math_steps)
            + ["MeasureImageQuality"] * len(self.image_quality_steps)
            + ["FlagImage"] * len(self.flag_image_steps)
        )
        for module in order:
            if module == "MeasureImageQuality":
                columns.update(
                    _quality_columns(
                        next(quality), images, all_images, scaling, masks or {}
                    )
                )
            elif module == "FlagImage":
                step = next(flags)
                if step.late:
                    # A late flag reads the measurement table, which does not
                    # exist yet; the runner evaluates it after measurements.
                    continue
                values, skip = step.evaluate(columns, last_image_set=last_image_set)
                columns.update(values)
                if skip:
                    return all_images, columns, True
            else:
                _prepare_image(all_images, module, next(groups[module]))
        return all_images, columns, False

    def render_overlays(
        self, all_images: dict[str, np.ndarray], labels: Mapping[str, np.ndarray]
    ) -> None:
        """Add overlay outputs to the working image dictionary, in file order.

        An overlay can use an earlier overlay as its background. Named label
        planes can also be supplied in the image dictionary.
        """
        for step in self.overlay_outlines_steps:
            try:
                source = (
                    None if step.input_image is None else all_images[step.input_image]
                )
            except KeyError as error:
                msg = f"OverlayOutlines needs image {step.input_image!r}"
                raise CppipeError(msg) from error
            try:
                outlines = {
                    name: labels[name] if name in labels else all_images[name]
                    for name in (group.objects_name for group in step.outlines)
                }
            except KeyError as error:
                msg = f"OverlayOutlines needs object set {error.args[0]!r}"
                raise CppipeError(msg) from error
            try:
                all_images[step.output_image] = step.render(
                    None if source is None else _cp_converted_pixels(source),
                    outlines,
                    float64=source is not None and source.dtype.kind == "b",
                )
            except (TypeError, ValueError) as error:
                msg = f"OverlayOutlines: {error}"
                raise CppipeError(msg) from error

    def run(
        self,
        images: Mapping[str, np.ndarray],
        *,
        objects: Mapping[str, np.ndarray] | None = None,
        object_diagnostics: Mapping[str, np.ndarray] | None = None,
        masks: Mapping[str, np.ndarray] | None = None,
        last_image_set: bool = False,
    ) -> tuple[
        dict[str, SegmentationResult],
        dict[str, SecondaryObjectsResult | TertiaryObjectsResult],
        MeasurementResult | None,
    ]:
        """Prepare images, identify primary/secondary/tertiary objects, and measure."""
        result = self.run_detailed(
            images,
            objects=objects,
            object_diagnostics=object_diagnostics,
            masks=masks,
            last_image_set=last_image_set,
        )
        return result.primary, result.secondary, result.measurements

    def run_detailed(  # noqa: C901, PLR0913 -- keep run and skip ordering explicit
        self,
        images: Mapping[str, np.ndarray],
        *,
        scaling: Mapping[str, float] | None = None,
        objects: Mapping[str, np.ndarray] | None = None,
        object_diagnostics: Mapping[str, np.ndarray] | None = None,
        masks: Mapping[str, np.ndarray] | None = None,
        last_image_set: bool = False,
    ) -> PipelineRunResult:
        """Run a field and return derived images, QC measurements and skip status.

        ``masks`` supplies optional boolean masks keyed by input image
        name. MeasureImageOverlap intersects the ground-truth and test
        masks like CellProfiler's own image masks; mismatched shapes
        raise the same no-crop-mask error that ``crop_image_similarly``
        raises without Crop-module metadata.
        """
        supplied, diagnostics = _validate_external_objects(
            objects or {}, object_diagnostics or {}
        )
        all_images, columns, skipped = self._prepare_with_quality(
            images, scaling or {}, last_image_set, masks
        )
        prepared_masks: dict[str, np.ndarray] = {}
        if not skipped:
            for name, mask in (masks or {}).items():
                _require(
                    name in all_images,
                    f"mask {name!r}: no image with that name",
                )
                plane = np.asarray(mask)
                _require(
                    plane.shape == all_images[name].shape,
                    f"mask {name!r}: shape {plane.shape} does not match the image",
                )
                prepared_masks[name] = plane != 0
        primary, secondary, measured = {}, {}, None
        skeleton_graphs: list[SkeletonGraph] = []
        watershed_labels: dict[str, np.ndarray] = {}
        if not skipped:
            if self._object_order_error is not None:
                raise CppipeError(self._object_order_error)
            self._check_object_dependencies(all_images, supplied, diagnostics)
            for step in self.watershed_steps:
                watershed_labels[step.output_object] = step.run(all_images)
            primary, secondary, measured = self._run_prepared(
                all_images,
                supplied | watershed_labels,
                diagnostics,
                skeleton_graphs,
                prepared_masks,
            )
        if watershed_labels:
            measured = _watershed_measurements(watershed_labels, measured)
        if columns:
            if measured is None:
                measured = MeasurementResult("Image", {}, {}, [])
            measured.features.setdefault("Image", {}).update(columns)
        if not skipped and any(step.late for step in self.flag_image_steps):
            holder = measured or MeasurementResult("Image", {}, {}, [])
            image_table = dict(holder.features.get("Image", {}))
            objects_view = {
                scope: dict(scope_features)
                for scope, scope_features in holder.features.items()
                if scope != "Image"
            }
            for step in (s for s in self.flag_image_steps if s.late):
                values, flag_skip = step.evaluate(
                    image_table,
                    objects=objects_view,
                    rules=self.rules_text,
                    last_image_set=last_image_set,
                )
                image_table.update(values)
                holder.features.setdefault("Image", {}).update(values)
                skipped = skipped or flag_skip
        return PipelineRunResult(
            primary,
            secondary,
            measured,
            {
                name: plane
                for name, plane in all_images.items()
                if plane is not images.get(name)
            },
            skipped,
            skeleton_graphs,
            watershed_labels,
        )

    def _check_object_dependencies(
        self,
        images: Mapping[str, np.ndarray],
        objects: Mapping[str, np.ndarray],
        diagnostics: Mapping[str, np.ndarray],
    ) -> None:
        producers = (
            *self.segmentation_steps,
            *self.watershed_steps,
            *self.secondary_steps,
            *self.tertiary_steps,
        )
        seen = set(objects)
        for step in producers:
            if step.output_object in seen and (
                step.output_object in objects
                or any(
                    w.output_object == step.output_object for w in self.watershed_steps
                )
            ):
                raise CppipeError(
                    f"Object set {step.output_object!r} is already produced "
                    "by the pipeline"
                )
            seen.add(step.output_object)
        available = set(objects) | {step.output_object for step in self.watershed_steps}
        full = set(diagnostics)
        for step in self.segmentation_steps:
            available.add(step.output_object)
            full.add(step.output_object)
        for step in self.secondary_steps:
            _require(
                step.primary_object in available,
                _missing_objects("IdentifySecondaryObjects", step.primary_object),
            )
        for step in self.secondary_steps:
            available.add(step.output_object)
            full.add(step.output_object)
        for step in self.tertiary_steps:
            for name in (step.primary_object, step.secondary_object):
                _require(
                    name in available or name in images,
                    _missing_objects("IdentifyTertiaryObjects", name),
                )
                # Tertiary execution retains each legacy label plane it reads.
                available.add(name)
            available.add(step.output_object)
            full.add(step.output_object)
        self._check_measurement_dependencies(images, available, full)

    def _check_measurement_dependencies(
        self, images: Mapping[str, np.ndarray], available: set[str], full: set[str]
    ) -> None:
        groups = (
            ("MeasureGranularity", self.granularity_steps),
            ("MeasureObjectIntensityDistribution", self.intensity_distribution_steps),
            ("MeasureTexture", self.texture_steps),
            ("MeasureColocalization", self.colocalization_steps),
        )
        for step in self.measurement_steps:
            for name in step.objects:
                _require(
                    name in available or name in images,
                    _missing_objects(step.module_name, name),
                )
                if step.wants_excluded_objects and name not in full:
                    raise CppipeError(_missing_diagnostics(step.module_name, name))
        for module, steps in groups:
            for step in steps:
                for name in step.objects:
                    _require(name in available, _missing_objects(module, name))
        for overlay in self.overlay_outlines_steps:
            for group in overlay.outlines:
                name = group.objects_name
                _require(
                    name in available or name in images,
                    _missing_objects("OverlayOutlines", name),
                )

    # Keep the execution stages together so label provenance remains visible.
    def _run_prepared(  # noqa: C901, PLR0912, PLR0915
        self,
        all_images: dict[str, np.ndarray],
        supplied: dict[str, np.ndarray],
        diagnostics: dict[str, np.ndarray],
        skeleton_graphs: list[SkeletonGraph],
        masks: dict[str, np.ndarray],
    ) -> tuple[
        dict[str, SegmentationResult],
        dict[str, SecondaryObjectsResult | TertiaryObjectsResult],
        MeasurementResult | None,
    ]:
        segmentations: dict[str, SegmentationResult] = {}
        # Real CellProfiler's ImageSet holds every image converted by
        # Image(convert=True): integer pixels rescaled to [0, 1] float32,
        # float pixels downcast to float32 (see cellprofiler_core's
        # _image.py set_image). Measurement modules read THAT data, so
        # run() hands them this converted view; segmentation keeps the
        # raw arrays because identify_primary_objects applies the same
        # integer rescale itself while thresholding (its own
        # oracle-verified numerics). Corrected images (above) are
        # already in that converted domain, so re-converting them here
        # is a no-op.
        measurement_images = {
            name: _cp_converted_pixels(array) for name, array in all_images.items()
        }
        for step in self.segmentation_steps:
            if step.input_image not in all_images:
                msg = (
                    f"IdentifyPrimaryObjects needs image {step.input_image!r}, "
                    "not provided to run()"
                )
                raise CppipeError(msg)
            result = identify_primary_objects(
                all_images[step.input_image],
                **step.config,  # ty: ignore[invalid-argument-type]
            )
            segmentations[step.output_object] = result

        secondary_results: dict[
            str, SecondaryObjectsResult | TertiaryObjectsResult
        ] = {}
        for step in self.secondary_steps:
            if step.input_image not in all_images:
                msg = (
                    f"IdentifySecondaryObjects needs image {step.input_image!r}, "
                    "not provided to run()"
                )
                raise CppipeError(msg)
            primary = segmentations.get(step.primary_object)
            result = identify_secondary_objects(
                all_images[step.input_image],
                supplied[step.primary_object] if primary is None else primary.labels,
                primary_labels_in=None if primary is None else primary.unedited_labels,
                **step.config,  # ty: ignore[invalid-argument-type]
            )
            secondary_results[step.output_object] = result

        all_object_labels = dict(supplied)
        all_object_labels.update(
            {name: result.labels for name, result in segmentations.items()}
        )
        all_object_labels.update(
            {name: result.labels for name, result in secondary_results.items()}
        )

        for tertiary_step in self.tertiary_steps:
            for name in (tertiary_step.primary_object, tertiary_step.secondary_object):
                if name not in all_object_labels:
                    if name not in all_images:
                        raise CppipeError(
                            f"IdentifyTertiaryObjects needs object set {name!r}, "
                            "not produced or provided to run()"
                        )
                    all_object_labels[name] = all_images[name]
            tertiary_result = identify_tertiary_objects(
                all_object_labels[tertiary_step.primary_object],
                all_object_labels[tertiary_step.secondary_object],
                shrink_primary=tertiary_step.shrink_primary,
            )
            secondary_results[tertiary_step.output_object] = tertiary_result
            all_object_labels[tertiary_step.output_object] = tertiary_result.labels

        if (
            not self.measurement_steps
            and not self.granularity_steps
            and not self.intensity_distribution_steps
            and not self.texture_steps
            and not self.colocalization_steps
        ):
            self.render_overlays(all_images, all_object_labels)
            return segmentations, secondary_results, None

        geometry_steps = [
            step for step in self.measurement_steps if step.family in _IMAGE_GEOMETRY
        ]
        basic_steps = [
            step
            for step in self.measurement_steps
            if step.family not in _IMAGE_GEOMETRY
        ]
        families = sorted(
            {
                step.family
                for step in basic_steps
                if step.family not in ("neighbors", "object_size_shape")
            }
        )
        measure_images: dict[str, np.ndarray] = {}
        measure_objects: dict[str, np.ndarray] = {}
        for step in basic_steps:
            for name in step.images:
                if name not in all_images:
                    msg = f"{step.module_name} needs image {name!r}, not provided"
                    raise CppipeError(msg)
                measure_images[name] = measurement_images[name]
            for name in step.objects:
                if name in all_object_labels:
                    measure_objects[name] = all_object_labels[name]
                elif name in all_images:
                    # A caller-supplied object set entered via the images
                    # dict is a raw label array, not ImageSet pixel data
                    # -- real CP never converts it, so neither do we.
                    measure_objects[name] = all_images[name]
                else:
                    msg = (
                        f"{step.module_name} needs object set {name!r}, not "
                        "produced by a translated IdentifyPrimaryObjects/"
                        "IdentifySecondaryObjects step or provided to run()"
                    )
                    raise CppipeError(msg)
        if not measure_images and measure_objects:
            # Geometry-only measurements need a shape, not intensity pixels.
            labels = next(iter(measure_objects.values()))
            measure_images = {"_unused": np.broadcast_to(np.float32(0), labels.shape)}
        measured = (
            measure(measure_images, measure_objects, families=families)
            if families
            else None
        )
        masked_diagnostics: dict[str, np.ndarray] = {}
        fixed_scopes = {
            name
            for step in self.measurement_steps
            if step.family == "neighbors" and step.neighbors_distance is not None
            for name in step.objects
        }
        for step in self.measurement_steps:
            if step.family != "neighbors":
                continue
            for name in step.objects:
                diagnostic = diagnostics.get(name)
                if name in segmentations:
                    diagnostic = segmentations[name].small_removed_labels
                elif name in secondary_results:
                    derived = secondary_results[name]
                    diagnostic = (
                        derived.small_removed_labels
                        if isinstance(derived, SecondaryObjectsResult)
                        else derived.labels
                    )
                kept = measure_objects[name]
                if (
                    not step.wants_excluded_objects
                    and name in fixed_scopes
                    and diagnostic is not None
                    and name not in masked_diagnostics
                ):
                    # CP mutates its diagnostic layer; carry that state only
                    # between neighbor steps and leave segmentation outputs intact.
                    masked_diagnostics[name] = np.where(kept, diagnostic, 0)
                if step.wants_excluded_objects or step.neighbors_distance is not None:
                    diagnostic = masked_diagnostics.get(name, diagnostic)
                else:
                    diagnostic = None
                if step.wants_excluded_objects and diagnostic is None:
                    raise CppipeError(_missing_diagnostics(step.module_name, name))
                result = measure(
                    measure_images,
                    {name: kept},
                    families=["neighbors"],
                    neighbors_scopes=[name],
                    neighbors_expand=[name] if step.wants_expand else None,
                    neighbors_distances={name: step.neighbors_distance}
                    if step.neighbors_distance is not None
                    else None,
                    neighbors_full_objects={name: diagnostic}
                    if diagnostic is not None
                    else None,
                )
                if measured is None:
                    measured = result
                else:
                    for scope, columns in result.features.items():
                        measured.features.setdefault(scope, {}).update(columns)
                    measured.object_ids.update(result.object_ids)
                    measured.relationships.extend(result.relationships)
        # Keep each module's calculation flags and object selection independent.
        # Repeated modules overwrite the same named feature as in CellProfiler.
        for shape_step in self.measurement_steps:
            if shape_step.family != "object_size_shape":
                continue
            shape_result = measure(
                measure_images,
                {name: measure_objects[name] for name in shape_step.objects},
                families=["object_size_shape"],
                size_shape_calculate_zernikes=shape_step.calculate_zernikes,
                size_shape_calculate_advanced=shape_step.calculate_advanced,
            )
            if measured is None:
                measured = shape_result
            else:
                for scope, columns in shape_result.features.items():
                    measured.features.setdefault(scope, {}).update(columns)
                measured.object_ids.update(shape_result.object_ids)
        for geometry_step in geometry_steps:
            if measured is None:
                measured = MeasurementResult("Image", {}, {}, [])
            if geometry_step.family == "object_skeleton":
                branchpoints, graph = _measure_object_skeleton(
                    geometry_step, measurement_images, all_object_labels, measured
                )
                if (
                    branchpoints is not None
                    and geometry_step.skeleton_branchpoint_name is not None
                ):
                    name = geometry_step.skeleton_branchpoint_name
                    _require(
                        name not in all_images,
                        f"{geometry_step.module_name}: output {name!r} already exists",
                    )
                    all_images[name] = branchpoints
                if graph is not None:
                    skeleton_graphs.append(graph)
                continue
            image_geometry: dict[str, int] | dict[str, float]
            if geometry_step.family == "image_skeleton":
                image_geometry = _measure_image_skeleton(
                    geometry_step, measurement_images
                )
            elif geometry_step.family == "image_area_occupied":
                image_geometry = _measure_area_occupied(
                    geometry_step,
                    measurement_images,
                    all_object_labels,
                    self.voxel_spacing_zyx,
                )
            else:
                image_geometry = _measure_overlap(
                    geometry_step, measurement_images, all_object_labels, masks
                )
            measured.features.setdefault("Image", {}).update(image_geometry)
        for granularity_step in self.granularity_steps:
            for image_name in granularity_step.images:
                if image_name not in all_images:
                    msg = (
                        f"MeasureGranularity needs image {image_name!r}, "
                        "not provided to run()"
                    )
                    raise CppipeError(msg)
                object_arrays: dict[str, np.ndarray] = {}
                for obj_name in granularity_step.objects:
                    if obj_name in all_object_labels:
                        object_arrays[obj_name] = all_object_labels[obj_name]
                    else:
                        msg = (
                            f"MeasureGranularity needs object set {obj_name!r}, "
                            "not produced by a translated IdentifyPrimaryObjects/"
                            "IdentifySecondaryObjects/IdentifyTertiaryObjects step"
                        )
                        raise CppipeError(msg)
                granularity_result = measure_granularity(
                    measurement_images[image_name],
                    objects=object_arrays,
                    subsample_size=granularity_step.subsample_size,
                    image_sample_size=granularity_step.image_sample_size,
                    element_size=granularity_step.element_size,
                    granular_spectrum_length=granularity_step.granular_spectrum_length,
                    _float32=True,
                )
                if measured is None:
                    measured = MeasurementResult(
                        image_id="Image", features={}, object_ids={}, relationships=[]
                    )
                image_features = measured.features.setdefault("Image", {})
                for scale_index, value in enumerate(granularity_result.image):
                    image_features[f"Granularity_{scale_index + 1}_{image_name}"] = (
                        float(value)
                    )
                for obj_name, scales in granularity_result.objects.items():
                    obj_features = measured.features.setdefault(obj_name, {})
                    for scale_index, values in enumerate(scales):
                        obj_features[f"Granularity_{scale_index + 1}_{image_name}"] = (
                            values
                        )
                    if obj_name not in measured.object_ids:
                        nobjects = len(scales[0]) if len(scales) else 0
                        measured.object_ids[obj_name] = np.arange(
                            1, nobjects + 1, dtype=np.uint32
                        )
        for intensity_step in self.intensity_distribution_steps:
            for image_name in intensity_step.images:
                if image_name not in all_images:
                    msg = (
                        "MeasureObjectIntensityDistribution needs image "
                        f"{image_name!r}, not provided to run()"
                    )
                    raise CppipeError(msg)
                for obj_name in intensity_step.objects:
                    if obj_name not in all_object_labels:
                        msg = (
                            "MeasureObjectIntensityDistribution needs "
                            f"object set {obj_name!r}, not produced by a "
                            "translated IdentifyPrimaryObjects/"
                            "IdentifySecondaryObjects/"
                            "IdentifyTertiaryObjects step"
                        )
                        raise CppipeError(msg)
                    columns = _run_radial_groups(
                        intensity_step,
                        image_name,
                        measurement_images[image_name],
                        all_object_labels[obj_name],
                        float32=True,
                    )
                    if measured is None:
                        measured = MeasurementResult(
                            image_id="Image",
                            features={},
                            object_ids={},
                            relationships=[],
                        )
                    obj_features = measured.features.setdefault(obj_name, {})
                    nobjects = 0
                    for column, values in columns.items():
                        obj_features[column] = values
                        nobjects = max(nobjects, len(values))
                    if obj_name not in measured.object_ids:
                        measured.object_ids[obj_name] = np.arange(
                            1, nobjects + 1, dtype=np.uint32
                        )
        for texture_step in self.texture_steps:
            scales = list(texture_step.scales)
            for image_name in texture_step.images:
                if image_name not in all_images:
                    msg = (
                        f"MeasureTexture needs image {image_name!r}, not "
                        "provided to run()"
                    )
                    raise CppipeError(msg)
                image = measurement_images[image_name].astype(np.float32)
                wrote_image = False
                for obj_name in texture_step.objects:
                    if obj_name not in all_object_labels:
                        msg = (
                            f"MeasureTexture needs object set {obj_name!r}, "
                            "not produced by a translated "
                            "IdentifyPrimaryObjects/IdentifySecondaryObjects/"
                            "IdentifyTertiaryObjects step"
                        )
                        raise CppipeError(msg)
                    wants_image_now = (
                        texture_step.wants_image_measurements and not wrote_image
                    )
                    texture_result = measure_texture(
                        image,
                        all_object_labels[obj_name],
                        image_name=image_name,
                        gray_levels=texture_step.gray_levels,
                        scales=scales,
                        wants_image_measurements=wants_image_now,
                        wants_object_measurements=(
                            texture_step.wants_object_measurements
                        ),
                    )
                    if measured is None:
                        measured = MeasurementResult(
                            image_id="Image",
                            features={},
                            object_ids={},
                            relationships=[],
                        )
                    if wants_image_now:
                        image_features = measured.features.setdefault("Image", {})
                        for column, value in texture_result.image.items():
                            image_features[column] = float(value)
                        wrote_image = True
                    if texture_step.wants_object_measurements:
                        obj_features = measured.features.setdefault(obj_name, {})
                        nobjects = 0
                        for column, values in texture_result.objects.items():
                            obj_features[column] = values
                            nobjects = max(nobjects, len(values))
                        if obj_name not in measured.object_ids:
                            measured.object_ids[obj_name] = np.arange(
                                1, nobjects + 1, dtype=np.uint32
                            )
                if texture_step.wants_image_measurements and not wrote_image:
                    # No object set paired this image (either "Images" with
                    # an empty objects_list, or "Both"/"Objects" with no
                    # configured objects): still measure the whole image.
                    dummy_labels = np.zeros(image.shape, dtype=np.uint32)
                    texture_result = measure_texture(
                        image,
                        dummy_labels,
                        image_name=image_name,
                        gray_levels=texture_step.gray_levels,
                        scales=scales,
                        wants_image_measurements=True,
                        wants_object_measurements=False,
                    )
                    if measured is None:
                        measured = MeasurementResult(
                            image_id="Image",
                            features={},
                            object_ids={},
                            relationships=[],
                        )
                    image_features = measured.features.setdefault("Image", {})
                    for column, value in texture_result.image.items():
                        image_features[column] = float(value)
        for colocalization_step in self.colocalization_steps:
            step_images = {}
            for image_name in colocalization_step.images:
                if image_name not in all_images:
                    msg = (
                        f"MeasureColocalization needs image {image_name!r}, "
                        "not provided to run()"
                    )
                    raise CppipeError(msg)
                step_images[image_name] = measurement_images[image_name]
            wrote_image = False
            for obj_name in colocalization_step.objects:
                if obj_name not in all_object_labels:
                    msg = (
                        f"MeasureColocalization needs object set {obj_name!r}, "
                        "not produced by a translated "
                        "IdentifyPrimaryObjects/IdentifySecondaryObjects/"
                        "IdentifyTertiaryObjects step"
                    )
                    raise CppipeError(msg)
                # Whole-image columns are identical for every object set,
                # so request them only once per step (the first call).
                wants_image_now = (
                    colocalization_step.wants_image_measurements and not wrote_image
                )
                fast_costes = colocalization_step.fast_costes
                colocalization_result = measure_colocalization(
                    step_images,
                    objects=all_object_labels[obj_name],
                    threshold_percent=colocalization_step.threshold_percent,
                    fast_costes=fast_costes,  # ty: ignore[invalid-argument-type]
                    do_corr_and_slope=colocalization_step.do_corr_and_slope,
                    do_manders=colocalization_step.do_manders,
                    do_rwc=colocalization_step.do_rwc,
                    do_overlap=colocalization_step.do_overlap,
                    do_costes=colocalization_step.do_costes,
                    wants_image_measurements=wants_image_now,
                    wants_object_measurements=True,
                    _float32=True,
                )
                if measured is None:
                    measured = MeasurementResult(
                        image_id="Image",
                        features={},
                        object_ids={},
                        relationships=[],
                    )
                if wants_image_now:
                    image_features = measured.features.setdefault("Image", {})
                    for column, value in colocalization_result.image.items():
                        image_features[column] = value
                    wrote_image = True
                obj_features = measured.features.setdefault(obj_name, {})
                nobjects = 0
                for column, values in colocalization_result.objects.items():
                    obj_features[column] = values
                    nobjects = max(nobjects, len(values))
                if obj_name not in measured.object_ids:
                    measured.object_ids[obj_name] = np.arange(
                        1, nobjects + 1, dtype=np.uint32
                    )
            if colocalization_step.wants_image_measurements and not wrote_image:
                # "Across entire image" with no object set (or one whose
                # step had no objects at all): still measure whole images.
                fast_costes = colocalization_step.fast_costes
                colocalization_result = measure_colocalization(
                    step_images,
                    threshold_percent=colocalization_step.threshold_percent,
                    fast_costes=fast_costes,  # ty: ignore[invalid-argument-type]
                    do_corr_and_slope=colocalization_step.do_corr_and_slope,
                    do_manders=colocalization_step.do_manders,
                    do_rwc=colocalization_step.do_rwc,
                    do_overlap=colocalization_step.do_overlap,
                    do_costes=colocalization_step.do_costes,
                    wants_image_measurements=True,
                    wants_object_measurements=False,
                    _float32=True,
                )
                if measured is None:
                    measured = MeasurementResult(
                        image_id="Image",
                        features={},
                        object_ids={},
                        relationships=[],
                    )
                image_features = measured.features.setdefault("Image", {})
                for column, value in colocalization_result.image.items():
                    image_features[column] = value
        self.render_overlays(all_images, all_object_labels)
        return segmentations, secondary_results, measured


@dataclass(frozen=True)
class SkeletonGraph:
    """One field's CellProfiler-style vertex and edge CSV tables."""

    vertices_csv: str
    edges_csv: str

    def write(self, vertices: str | Path, edges: str | Path) -> None:
        """Write to two explicit, distinct paths. Do not overwrite files."""
        vertex_path, edge_path = Path(vertices), Path(edges)
        if vertex_path.resolve() == edge_path.resolve():
            raise ValueError("vertex and edge paths must be distinct")
        with vertex_path.open("x", encoding="utf-8", newline="") as vertex_file:
            try:
                edge_file = edge_path.open("x", encoding="utf-8", newline="")
            except OSError:
                vertex_file.close()
                vertex_path.unlink()
                raise
            with edge_file:
                vertex_file.write(self.vertices_csv)
                edge_file.write(self.edges_csv)


@dataclass(frozen=True)
class PipelineRunResult:
    primary: dict[str, SegmentationResult]
    secondary: dict[str, SecondaryObjectsResult | TertiaryObjectsResult]
    measurements: MeasurementResult | None
    derived_images: dict[str, np.ndarray]
    skipped: bool
    skeleton_graphs: list[SkeletonGraph] = field(default_factory=list)
    watershed: dict[str, np.ndarray] = field(default_factory=dict)


def _watershed_measurements(
    objects: Mapping[str, np.ndarray], measured: MeasurementResult | None
) -> MeasurementResult:
    table = measured if measured is not None else MeasurementResult("Image", {}, {}, [])
    counts = table.features.setdefault("Image", {})
    for name, labels in objects.items():
        z, y, x = np.nonzero(labels)
        selected = labels[z, y, x]
        sizes = np.bincount(selected, minlength=1)[1:]
        ids = np.arange(1, len(sizes) + 1, dtype=np.int64)
        columns = table.features.setdefault(name, {})
        for axis, coords in zip("ZYX", (z, y, x), strict=True):
            moments = np.bincount(selected, weights=coords, minlength=1)[1:]
            columns[f"Location_Center_{axis}"] = moments / sizes
        columns["Number_Object_Number"] = ids
        table.object_ids[name] = ids
        counts[f"Count_{name}"] = float(len(ids))
    return table


def _missing_objects(module: str, name: str) -> str:
    return (
        f"{module} needs object set {name!r}; supply its labels in objects "
        "or enable a supported producer"
    )


def _missing_diagnostics(module: str, name: str) -> str:
    return (
        f"{module} on {name!r} requires its small-removed plane in object_diagnostics"
    )


def _external_labels(
    name: str, array: np.ndarray, shape: tuple[int, ...]
) -> np.ndarray:
    _require(bool(name), "object names must not be empty")
    if array.ndim not in (2, 3) or not array.size:
        raise CppipeError(
            f"Object set {name!r} requires a nonempty 2D or 3D label plane"
        )
    try:
        return _label_array(array, shape)
    except (TypeError, ValueError) as error:
        raise CppipeError(f"Object set {name!r}: {error}") from error


def _validate_external_objects(
    objects: Mapping[str, np.ndarray],
    diagnostics: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    if orphaned := diagnostics.keys() - objects.keys():
        raise CppipeError(
            f"object_diagnostics requires supplied objects for {sorted(orphaned)!r}"
        )
    return (
        {
            name: _external_labels(name, plane, plane.shape)
            for name, plane in objects.items()
        },
        {
            name: _external_labels(name, plane, objects[name].shape)
            for name, plane in diagnostics.items()
        },
    )


def _quality_columns(
    step: ImageQualityStep,
    loaded: Mapping[str, np.ndarray],
    images: Mapping[str, np.ndarray],
    scaling: Mapping[str, float],
    masks: Mapping[str, np.ndarray],
) -> dict[str, float]:
    columns = {}
    for group in step.groups:
        for name in sorted(loaded) if step.all_loaded else group.images:
            if name not in images:
                raise CppipeError(
                    f"MeasureImageQuality needs image {name!r}, not provided to run()"
                )
            plane = images[name]
            try:
                columns.update(
                    _native.measure_image_quality(
                        np.ascontiguousarray(
                            _cp_converted_pixels(plane), dtype=np.float64
                        ),
                        name,
                        list(group.blur_scales),
                        group.saturation,
                        group.include_scaling,
                        scaling.get(name) if plane is loaded.get(name) else None,
                        plane.dtype.kind != "b",
                        group.intensity,
                        [
                            (
                                group_.method,
                                group_.object_fraction,
                                group_.two_class,
                                group_.weighted_variance,
                                group_.middle_to_foreground,
                            )
                            for group_ in group.thresholds
                        ]
                        or None,
                        group.all_thresholds,
                        mask=(
                            np.ascontiguousarray(np.asarray(masks[name]) != 0)
                            if name in masks
                            else None
                        ),
                    )
                )
            except ValueError as error:
                raise CppipeError(f"MeasureImageQuality: {error}") from error
    return columns


def _prepare_image(
    images: dict[str, np.ndarray],
    module: str,
    step: IlluminationCalculateStep | IlluminationApplyStep | ImageMathStep,
) -> None:
    def pixels(name: str) -> np.ndarray:
        if name not in images:
            msg = f"{module} needs image {name!r}, not provided to run()"
            raise CppipeError(msg)
        return _cp_converted_pixels(images[name])

    if isinstance(step, IlluminationCalculateStep):
        images[step.output_image] = calculate_illumination(
            pixels(step.input_image),
            intensity_choice=step.intensity_choice,
            block_size=step.block_size,
            dilate_objects=step.dilate_objects,
            object_dilation_radius=step.object_dilation_radius,
            smoothing_method=step.smoothing_method,
            automatic_object_width=step.automatic_object_width,
            object_width=step.object_width,
            size_of_smoothing_filter=step.size_of_smoothing_filter,
            rescale_option=step.rescale_option,
        )
    elif isinstance(step, IlluminationApplyStep):
        for entry in step.images:
            images[entry.output_image] = apply_illumination(
                pixels(entry.input_image),
                pixels(entry.illumination_function_image),
                divide_or_subtract=entry.divide_or_subtract,
                truncate_low=step.truncate_low,
                truncate_high=step.truncate_high,
            )
    else:
        images[step.output_image] = _image_math(pixels(step.input_image), step)


def _image_math(pixels: np.ndarray, step: ImageMathStep) -> np.ndarray:
    if pixels.ndim != _IMAGE_NDIM or not pixels.size:
        msg = "ImageMath expects a nonempty 2D image"
        raise CppipeError(msg)
    result = pixels.astype(np.float32, copy=True)
    with np.errstate(over="ignore", invalid="ignore"):
        if step.input_factor != 1:
            result *= np.float32(step.input_factor)
        if step.output_factor != 1:
            result *= np.float32(step.output_factor)
        if step.addend != 0:
            result += np.float32(step.addend)
    if step.truncate_low:
        result[result < 0] = 0
    if step.truncate_high:
        result[result > 1] = 1
    if step.replace_nan:
        result[np.isnan(result)] = 0
    return result


def _append_step(  # noqa: C901 -- explicit routing by translated step type
    pipeline: Pipeline,
    step: (
        SegmentationStep
        | WatershedStep
        | SecondaryObjectsStep
        | TertiaryObjectsStep
        | GranularityStep
        | IntensityDistributionStep
        | TextureStep
        | ColocalizationStep
        | ExportToDatabaseStep
        | IlluminationCalculateStep
        | IlluminationApplyStep
        | ImageMathStep
        | OverlayStep
        | SaveImagesStep
        | FlagImageStep
        | ImageQualityStep
        | MeasurementStep
    ),
) -> None:
    """Route one translated step onto its matching :class:`Pipeline`
    list, by type -- a plain ``Measure*`` translation (anything not one
    of the dedicated step types) falls through to ``measurement_steps``."""
    if isinstance(
        step,
        (
            IlluminationCalculateStep,
            IlluminationApplyStep,
            ImageMathStep,
            OverlayStep,
            SaveImagesStep,
            FlagImageStep,
            ImageQualityStep,
        ),
    ):
        _append_output_step(pipeline, step)
    elif isinstance(step, SegmentationStep):
        pipeline.segmentation_steps.append(step)
    elif isinstance(step, WatershedStep):
        pipeline.watershed_steps.append(step)
    elif isinstance(step, SecondaryObjectsStep):
        pipeline.secondary_steps.append(step)
    elif isinstance(step, TertiaryObjectsStep):
        pipeline.tertiary_steps.append(step)
    elif isinstance(step, GranularityStep):
        pipeline.granularity_steps.append(step)
    elif isinstance(step, IntensityDistributionStep):
        pipeline.intensity_distribution_steps.append(step)
    elif isinstance(step, TextureStep):
        pipeline.texture_steps.append(step)
    elif isinstance(step, ColocalizationStep):
        pipeline.colocalization_steps.append(step)
    elif isinstance(step, ExportToDatabaseStep):
        pipeline.export_steps.append(step)
    else:
        pipeline.measurement_steps.append(step)


def _append_output_step(
    pipeline: Pipeline,
    step: IlluminationCalculateStep
    | IlluminationApplyStep
    | ImageMathStep
    | OverlayStep
    | SaveImagesStep
    | FlagImageStep
    | ImageQualityStep,
) -> None:
    """The ``CorrectIlluminationCalculate``/``CorrectIlluminationApply``/
    ``SaveImages`` half of :func:`_append_step`'s dispatch, split out to
    keep that function's own branch count under the complexity-lint
    threshold."""
    if isinstance(step, IlluminationCalculateStep):
        pipeline.illumination_calculate_steps.append(step)
        pipeline.image_step_order.append("CorrectIlluminationCalculate")
    elif isinstance(step, IlluminationApplyStep):
        pipeline.illumination_apply_steps.append(step)
        pipeline.image_step_order.append("CorrectIlluminationApply")
    elif isinstance(step, ImageMathStep):
        pipeline.image_math_steps.append(step)
        pipeline.image_step_order.append("ImageMath")
    elif isinstance(step, OverlayStep):
        pipeline.overlay_outlines_steps.append(step)
    elif isinstance(step, FlagImageStep):
        pipeline.flag_image_steps.append(step)
        pipeline.image_step_order.append("FlagImage")
    elif isinstance(step, ImageQualityStep):
        pipeline.image_quality_steps.append(step)
        pipeline.image_step_order.append("MeasureImageQuality")
    else:
        pipeline.save_images_steps.append(step)


_CALLER_MANAGED_MODULES = frozenset(
    {
        "Images",
        "Metadata",
        "NamesAndTypes",
        "Groups",
        "LoadData",
        "CreateBatchFiles",
        "SaveImages",
        "ExportToDatabase",
        "ExportToSpreadsheet",
    }
)

if TYPE_CHECKING:
    _ModuleStatus = Literal[
        "disabled",
        "caller_managed",
        "unsupported_module",
        "unsupported_settings",
        "missing_dependency",
        "supported",
    ]


@dataclass(frozen=True)
class PipelineModuleCheck:
    """Preflight result for one module block, in one-based file order."""

    position: int
    name: str
    status: _ModuleStatus
    detail: str


def _inspect_module(position: int, raw: _RawModule) -> PipelineModuleCheck:
    def result(status: _ModuleStatus, detail: str) -> PipelineModuleCheck:
        return PipelineModuleCheck(position, raw.name, status, detail)

    if not raw.enabled:
        return result("disabled", "Disabled in the source file.")
    translator = _TRANSLATORS.get(raw.name)
    if translator is not None:
        try:
            translator(raw)
        except ValueError as error:
            return result("unsupported_settings", str(error))
    if raw.name in _CALLER_MANAGED_MODULES:
        return result(
            "caller_managed", "The caller handles input, grouping, or output."
        )
    if translator is None:
        return result(
            "unsupported_module", "No translator or executor for this module."
        )
    return result("supported", "Settings translated; execution was not checked.")


def inspect_pipeline(
    path: str | Path,
    *,
    available_objects: Iterable[str] | None = (),
    available_object_diagnostics: Iterable[str] = (),
) -> tuple[PipelineModuleCheck, ...]:
    """Report module compatibility and required object sets without executing.

    Declare external object names in ``available_objects`` and names with
    small-removed planes in ``available_object_diagnostics``. Pass ``None``
    for ``available_objects`` to check settings only.
    """
    raw_modules = _parse_text(Path(path).read_text(encoding="utf-8-sig"))
    entries = [_inspect_module(i, raw) for i, raw in enumerate(raw_modules, 1)]
    if available_objects is not None:
        external = set(available_objects)
        available = external.copy()
        non_seeds: set[str] = set()
        full = set(available_object_diagnostics)
        _require(
            full <= available,
            "available_object_diagnostics requires matching available_objects",
        )
        for i, (entry, raw) in enumerate(zip(entries, raw_modules, strict=True)):
            if entry.status != "supported":
                continue
            step = _TRANSLATORS[raw.name](raw)
            detail = _inspect_object_dependency(
                raw.name, step, available, full, non_seeds
            )
            if detail is None and isinstance(
                step,
                (
                    SegmentationStep,
                    WatershedStep,
                    SecondaryObjectsStep,
                    TertiaryObjectsStep,
                ),
            ):
                name = step.output_object
                if name in external:
                    detail = f"Object set {name!r} is already produced by {raw.name}"
                else:
                    available.add(name)
                    if not isinstance(step, WatershedStep):
                        full.add(name)
                    if isinstance(step, (SegmentationStep, WatershedStep)):
                        non_seeds.discard(name)
                    else:
                        non_seeds.add(name)
            if detail is not None:
                entries[i] = replace(entry, status="missing_dependency", detail=detail)
    return tuple(entries)


def _object_references(step: object) -> tuple[str, ...]:
    if isinstance(step, SecondaryObjectsStep):
        return (step.primary_object,)
    if isinstance(step, TertiaryObjectsStep):
        return (step.primary_object, step.secondary_object)
    if isinstance(
        step,
        (
            MeasurementStep,
            GranularityStep,
            IntensityDistributionStep,
            TextureStep,
            ColocalizationStep,
        ),
    ):
        return step.objects
    if isinstance(step, OverlayStep):
        return tuple(group.objects_name for group in step.outlines)
    return ()


def _inspect_object_dependency(
    module: str,
    step: object,
    available: set[str],
    full: set[str],
    non_seeds: set[str],
) -> str | None:
    for name in _object_references(step):
        if name not in available:
            return _missing_objects(module, name)
        if isinstance(step, SecondaryObjectsStep) and name in non_seeds:
            return f"{module} needs primary or caller-supplied seeds, not {name!r}"
        if (
            isinstance(step, MeasurementStep)
            and step.wants_excluded_objects
            and name not in full
        ):
            return _missing_diagnostics(module, name)
    return None


def _read_flag_rules(
    pipeline: Pipeline, folder: Path, uses_pipeline_folder: bool
) -> None:
    """Read each named rules file and record its text on the pipeline."""
    for step in pipeline.flag_image_steps:
        for criterion in (
            criterion
            for flag in step.flags
            for criterion in flag.criteria
            if criterion.source == "rules"
        ):
            file = criterion.rules_file or ""
            if uses_pipeline_folder:
                place = (criterion.rules_directory or "").partition("|")[0]
                _require(
                    place in ("Default Input Folder", "Default Output Folder"),
                    "FlagImage: the pipeline asks for rules in "
                    f"{criterion.rules_directory!r}; pass rules_directory to "
                    "read rules from another directory",
                )
            try:
                text = (folder / file).read_text(encoding="utf-8")
            except OSError as error:
                msg = f"FlagImage: no such rules file: {file!r}"
                raise CppipeError(msg) from error
            pipeline.rules_text[file] = text


def _forward_object_reference(translated: Iterable[tuple[str, object]]) -> str | None:
    steps = tuple(translated)
    positions: dict[str, int] = {}
    for position, (_, step) in enumerate(steps):
        if isinstance(
            step,
            (
                SegmentationStep,
                WatershedStep,
                SecondaryObjectsStep,
                TertiaryObjectsStep,
            ),
        ):
            positions.setdefault(step.output_object, position)
    for position, (module, step) in enumerate(steps):
        for name in _object_references(step):
            if positions.get(name, position) > position:
                return f"{module} needs object set {name!r}, which is produced later"
    return None


def _run_radial_groups(
    step: IntensityDistributionStep,
    image_name: str,
    image: np.ndarray,
    labels: np.ndarray,
    *,
    float32: bool = False,
) -> dict[str, np.ndarray]:
    first = RadialBinGroup(step.bin_count, step.wants_scaled, step.maximum_radius)
    columns: dict[str, np.ndarray] = {}
    for index, group in enumerate((first, *step.additional_bin_groups)):
        # CellProfiler caches normalized distances from the first bin group.
        # Each group still controls whether it writes the shared Overflow columns.
        result = _measure_intensity_distribution(
            image,
            labels,
            image_name=image_name,
            bin_count=group.bin_count,
            wants_scaled=first.wants_scaled,
            maximum_radius=first.maximum_radius,
            zernikes=step.zernikes if index == 0 else "none",
            zernike_degree=step.zernike_degree,
            emit_overflow=not group.wants_scaled,
            _float32=float32,
        )
        columns.update(result.columns)
    return columns


def _names_and_types_spacing(raw: _RawModule) -> tuple[float, float, float] | None:
    fields = raw.settings[_NAMES_AND_TYPES_SPACING_START:_NAMES_AND_TYPES_SPACING_STOP]
    if len(fields) != _NAMES_AND_TYPES_SPACING_STOP - _NAMES_AND_TYPES_SPACING_START:
        return None
    enabled, *xyz = fields
    if enabled != "Yes":
        return None
    try:
        x, y, z = map(float, xyz)
        # CP 4.2.8 passes (Z, X, Y) to Image; Image normalizes by X.
        spacing = z / x, 1.0, y / x
    except (ValueError, ZeroDivisionError) as error:
        raise CppipeError(
            "NamesAndTypes: voxel spacing must be finite and positive"
        ) from error
    _require(
        isfinite(x) and x > 0 and all(isfinite(v) and v > 0 for v in spacing),
        "NamesAndTypes: voxel spacing must be finite and positive",
    )
    return spacing


def load_pipeline(
    path: str | Path, *, rules_directory: str | Path | None = None
) -> Pipeline:
    """Parse a real CellProfiler ``.cppipe`` text file into a
    :class:`Pipeline`. Raises :class:`CppipeError` for any module
    setting outside ``spec/cppipe-compatibility.md``'s declared scope
    -- never a silent fallback or approximation.

    ``rules_directory`` names the folder that holds the rules files a
    ``FlagImage`` step refers to. Without it, rules files are read
    from the folder that holds the pipeline itself. Text rules files
    are supported; CellProfiler Analyst classifier files are not.
    ``pipeline.rules_text`` maps each rules file name to its text, and
    a browser has no filesystem, so callers there pass the text at run
    time instead. This file reading only exists in Python.
    """
    base = Path(path).resolve().parent
    folder = base if rules_directory is None else Path(rules_directory)
    text = Path(path).read_text(encoding="utf-8-sig")
    pipeline = Pipeline()
    translated = []
    analysis_started = False
    late_started = False
    for raw in _parse_text(text):
        module = raw.name
        if (
            raw.enabled
            and module == "NamesAndTypes"
            and raw.variable_revision_number == _NAMES_AND_TYPES_REVISION
        ):
            pipeline.voxel_spacing_zyx = _names_and_types_spacing(raw)
        translator = _TRANSLATORS.get(raw.name)
        if translator is None or not raw.enabled:
            pipeline.skipped_modules.append(module)
            continue
        step = translator(raw)
        if late_started and not isinstance(
            step, (FlagImageStep, SaveImagesStep, ExportToDatabaseStep)
        ):
            raise CppipeError(
                f"{module} cannot follow a FlagImage that runs after "
                "measurements; move it before that FlagImage"
            )
        if isinstance(step, FlagImageStep):
            late = analysis_started or late_started or step.reads_objects()
            step = replace(step, late=late)
            late_started |= late
        analysis_started |= isinstance(
            step,
            (
                SegmentationStep,
                WatershedStep,
                SecondaryObjectsStep,
                TertiaryObjectsStep,
                MeasurementStep,
                GranularityStep,
                IntensityDistributionStep,
                TextureStep,
                ColocalizationStep,
                OverlayStep,
            ),
        )
        translated.append((raw.name, step))
        _append_step(pipeline, step)
    pipeline._object_order_error = _forward_object_reference(translated)
    _read_flag_rules(pipeline, folder, rules_directory is None)
    if pipeline.overlay_outlines_steps:
        try:
            validate_overlay_order([(name, asdict(step)) for name, step in translated])
        except ValueError as error:
            raise CppipeError(str(error)) from error
    return pipeline
