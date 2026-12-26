"""Type stub for the NumPy native measurement binding."""

from typing import Any

import numpy as np

def encode_apr(image: np.ndarray, tolerance: int) -> bytes: ...
def inspect_apr(data: bytes) -> tuple[list[int], int, int]: ...
def decode_apr(data: bytes) -> tuple[list[int], np.ndarray]: ...
def segment_apr(data: bytes, threshold: int) -> tuple[list[int], np.ndarray]: ...
def project_features(
    matrix: np.ndarray,
    method: str,
    n_neighbors: int,
    min_dist: float,
    n_epochs: int,
    seed: int,
) -> tuple[
    np.ndarray,
    list[int],
    list[int],
    tuple[float, float] | None,
    tuple[float, float] | None,
    int | None,
    int | None,
]: ...
def rank_features_by_axes(matrix: np.ndarray, coords: np.ndarray) -> list[int]: ...
def search_classical(request_json: str) -> str: ...
def cell_field_checks(
    cells: np.ndarray,  # type: ignore[name-defined]
    nuclei: np.ndarray,  # type: ignore[name-defined]
    image: np.ndarray,  # type: ignore[name-defined]
    reach_px: int,
    spacing: float,
) -> str: ...
def cell_reference_matches(
    predicted: np.ndarray,  # type: ignore[name-defined]
    reference: np.ndarray,  # type: ignore[name-defined]
) -> str: ...
def assemble_cell_comparison(request_json: str) -> str: ...
def export_object_crops(
    request_json: str,
    pixels: bytes,
    labels: np.ndarray,  # type: ignore[name-defined]
) -> tuple[str, list[bytes], list[bytes]]: ...
def compare_cell_candidates(request_json: str) -> str: ...
def auto_classical(request_json: str) -> str: ...
def plan_classical(request_json: str) -> str: ...
def apply_classical(request_json: str) -> str: ...
def sample_parameters(space_json: str, seed_words: list[int]) -> str: ...
def render_report(evidence_json: str, review_json: str) -> str: ...
def review_apply(review_json: str, op_json: str) -> str: ...
def new_review(mode: str, status: str) -> str: ...
def segmentation_config_json(payload_json: str) -> str: ...
def segmentation_config_json_for(payload_json: str, configuration_json: str) -> str: ...
def export_cppipe(configuration_json: str) -> str: ...
def capability_ladder(request_json: str) -> str: ...
def assess_quality(
    channels: list[tuple[str, np.ndarray, bool, float]], profile: str
) -> tuple[str, dict[str, float], dict[str, bool], list[tuple[str, str]]]: ...
def evaluate_candidate(
    pixels: np.ndarray,  # type: ignore[name-defined]
    rows: int,
    cols: int,
    config_json: str,
    typical_diameter_px: float | None = None,
) -> dict[str, np.ndarray | float | int | list[str] | None]: ...
def instance_f1(
    predicted: np.ndarray,  # type: ignore[name-defined]
    reference: np.ndarray,  # type: ignore[name-defined]
    iou_threshold: float = 0.5,
) -> float: ...
def foreground_dice(predicted: np.ndarray, reference: np.ndarray) -> float: ...
def measure_image_overlap(
    truth: np.ndarray,
    test: np.ndarray,
    test_name: str,
    emd: tuple[str, int, int, bool] | None = None,
    truth_mask: np.ndarray | None = None,
    test_mask: np.ndarray | None = None,
) -> dict[str, float]: ...
def measure_object_overlap(
    truth: np.ndarray,
    test: np.ndarray,
    truth_name: str,
    test_name: str,
    emd: tuple[str, int, int, bool] | None = None,
) -> dict[str, float]: ...
def measure_object_skeleton(
    pixels: np.ndarray,
    labels: np.ndarray,
    name: str,
    options: tuple[int | None, bool],
    intensity: np.ndarray | None,
) -> dict[str, Any]: ...
def measure_image_skeleton(pixels: np.ndarray) -> tuple[int, int]: ...
def measure_binary_area(pixels: np.ndarray) -> tuple[float, float, float]: ...
def measure_object_area(labels: np.ndarray) -> tuple[float, float, float]: ...

# Only present in native builds that enable the stardist-model feature.
def stardist_segment(
    image: np.ndarray,
    rows: int,
    cols: int,
    model_bytes: bytes,
    n_rays: int,
    grid_rows: int,
    grid_cols: int,
    prob_thresh: float,
    nms_thresh: float,
    border: int = 2,
) -> dict[str, Any]: ...

# Only present in native builds that enable the instanseg-model feature.
def instanseg_segment(
    image: np.ndarray,
    rows: int,
    cols: int,
    fcn_bytes: bytes,
    classifier_bytes: bytes,
    mask_threshold: float = 0.53,
    peak_distance: int = 5,
    seed_threshold: float = 0.1,
    overlap_threshold: float = 0.5,
    window_size: int = 32,
    min_size: int = 20,
    cleanup_fragments: bool = True,
) -> dict[str, Any]: ...

# Only present in native builds that enable the morphem-model feature.
def measure_morphem(
    images: dict[str, np.ndarray],
    objects: dict[str, np.ndarray],
    model_bytes: bytes,
    crop_size: int,
    seed: int,
    image_id: str = "",
) -> dict[str, Any]: ...

# Only present in native builds that enable the sammed3d-model feature.
def measure_sammed3d(
    volumes: dict[str, np.ndarray],
    objects: dict[str, np.ndarray],
    model_bytes: bytes,
    crop_size: int,
    seed: int,
    image_id: str = "",
) -> dict[str, Any]: ...

# Only present in native builds that enable the cellpose-model feature.
class ModelRegistry:
    def __init__(
        self,
        max_models: int | None = None,
        max_pixels: int | None = None,
        max_artifact_bytes: int | None = None,
    ) -> None: ...
    def register(self, manifest_json: str, artifacts: dict[str, bytes]) -> str: ...
    def register_builtin_nuclei(self, onnx: bytes) -> str: ...
    def models_json(self) -> str: ...
    def get_json(self, model_id: str, digest: str | None = None) -> str: ...
    def segment(
        self,
        settings_json: str,
        primary: np.ndarray,
        secondary: np.ndarray | None = None,
    ) -> dict[str, Any]: ...
    def check_reference(
        self,
        settings_json: str,
        primary: np.ndarray,
        expected: np.ndarray,
        secondary: np.ndarray | None = None,
    ) -> str: ...

def cellpose_segment(
    image: np.ndarray,
    rows: int,
    cols: int,
    onnx_bytes: bytes,
    diameter: float = 17.0,
    diam_mean: float = 17.0,
    cellprob_threshold: float = 0.0,
    flow_threshold: float | None = 0.4,
    min_size: int = 15,
    max_size_fraction: float = 0.4,
    niter: int | None = None,
) -> dict[str, Any]: ...

# Only present in native builds that enable the splinedist-model feature.
def splinedist_segment(
    image: np.ndarray,
    rows: int,
    cols: int,
    model_bytes: bytes,
    phi_bytes: bytes,
    real_rows: int | None = None,
    real_cols: int | None = None,
) -> dict[str, Any]: ...
def render_outline_overlay(
    background: np.ndarray | None,
    outlines: list[tuple[np.ndarray, tuple[int, int, int]]],
    options: tuple[str, str, str],
    float64: bool,
) -> tuple[list[int], np.ndarray]: ...
def measure(
    shape: tuple[int, ...],
    images: dict[str, np.ndarray],
    objects: dict[str, np.ndarray],
    mask: np.ndarray | None,
    image_id: str,
    families: tuple[str, ...],
    neighbors_scopes: list[str] | None = None,
    neighbors_expand: list[str] | None = None,
    neighbors_full_objects: dict[str, np.ndarray] | None = None,
    size_shape_calculate_zernikes: bool = ...,
    size_shape_calculate_advanced: bool = ...,
    neighbors_distances: dict[str, int] | None = None,
    float32_images: list[str] | None = None,
) -> dict[str, Any]: ...
def identify_primary_objects(
    pixels: np.ndarray,
    rows: int,
    cols: int,
    threshold_method: str,
    threshold_value: float | None = ...,
    integer_pixels: np.ndarray | None = ...,
    mask: np.ndarray | None = ...,
    threshold_correction_factor: float = ...,
    threshold_range_min: float = ...,
    threshold_range_max: float = ...,
    exclude_size: bool = ...,
    min_diameter: float = ...,
    max_diameter: float = ...,
    exclude_border_objects: bool = ...,
    maximum_object_count: int | None = ...,
    fill_holes: str | None = ...,
    threshold_smoothing_scale: float = ...,
    assign_middle_to_foreground: bool | None = ...,
    robust_background_lower_outlier_fraction: float = ...,
    robust_background_upper_outlier_fraction: float = ...,
    robust_background_averaging_method: str | None = ...,
    robust_background_variance_method: str | None = ...,
    robust_background_number_of_deviations: float = ...,
    log_transform: bool = ...,
    threshold_scope: str | None = ...,
    adaptive_window_size: int = ...,
    unclump_method: str | None = ...,
    watershed_method: str | None = ...,
    smoothing_filter_size: float | None = ...,
    maxima_suppression_size: float | None = ...,
    low_resolution_maxima: bool = ...,
    intensity_scale: str | None = ...,
    intensity_dtype_max: float | None = ...,
    intensity_percentile_low: float = ...,
    intensity_percentile_high: float = ...,
    size_auto: bool = ...,
    typical_diameter_px: float | None = ...,
    typical_diameter_um: float | None = ...,
    pixel_size_um: float | None = ...,
    nucleus_min_um: float = ...,
    nucleus_max_um: float = ...,
    typical_nucleus_um: float = ...,
) -> dict[str, Any]: ...
def estimate_object_diameter(
    mask: np.ndarray, rows: int, cols: int
) -> float | None: ...
def evaluate_thresholds(
    pixels: np.ndarray,
    rows: int,
    cols: int,
    mask: np.ndarray | None = ...,
    configs: list[dict[str, Any]] = ...,
) -> list[dict[str, Any]]: ...
def identify_secondary_objects(
    image: np.ndarray,
    rows: int,
    cols: int,
    primary_labels_in: np.ndarray,
    primary_kept_labels: np.ndarray,
    method: str,
    threshold_method: str,
    threshold_value: float | None = ...,
    integer_pixels: np.ndarray | None = ...,
    mask: np.ndarray | None = ...,
    threshold_correction_factor: float = ...,
    threshold_range_min: float = ...,
    threshold_range_max: float = ...,
    threshold_smoothing_scale: float = ...,
    log_transform: bool = ...,
    threshold_scope: str | None = ...,
    adaptive_window_size: int = ...,
    assign_middle_to_foreground: bool | None = ...,
    robust_background_lower_outlier_fraction: float = ...,
    robust_background_upper_outlier_fraction: float = ...,
    robust_background_averaging_method: str | None = ...,
    robust_background_variance_method: str | None = ...,
    robust_background_number_of_deviations: float = ...,
    regularization_factor: float = ...,
    distance_to_dilate: float = ...,
    fill_holes: bool = ...,
    discard_edge: bool = ...,
) -> dict[str, Any]: ...
def identify_tertiary_objects(
    primary_labels: np.ndarray,
    secondary_labels: np.ndarray,
    rows: int,
    cols: int,
    shrink_primary: bool = ...,
) -> np.ndarray: ...
def measure_granularity(
    pixels: np.ndarray,
    rows: int,
    cols: int,
    objects: dict[str, np.ndarray],
    mask: np.ndarray | None = ...,
    subsample_size: float = ...,
    image_sample_size: float = ...,
    element_size: int = ...,
    granular_spectrum_length: int = ...,
    *,
    float32: bool = ...,
) -> dict[str, Any]: ...
def measure_intensity_distribution(
    pixels: np.ndarray,
    labels: np.ndarray,
    rows: int,
    cols: int,
    image_name: str,
    bin_count: int = ...,
    wants_scaled: bool = ...,
    maximum_radius: float = ...,
    zernikes: str = ...,
    zernike_degree: int = ...,
    *,
    emit_overflow: bool | None = ...,
    float32: bool = ...,
) -> dict[str, np.ndarray]: ...
def measure_intensity_distribution_channels(
    channels: list[tuple[str, np.ndarray, bool]],
    labels: np.ndarray,
    rows: int,
    cols: int,
    bin_count: int,
    wants_scaled: bool,
    maximum_radius: float,
    zernikes: str,
    zernike_degree: int,
    emit_overflow: bool,
) -> dict[str, dict[str, np.ndarray]]: ...
def measure_texture(
    pixels: np.ndarray,
    labels: np.ndarray,
    rows: int,
    cols: int,
    image_name: str,
    gray_levels: int,
    scales: list[int],
    wants_image_measurements: bool,
    wants_object_measurements: bool,
    float32: bool = ...,
) -> tuple[dict[str, float], dict[str, np.ndarray]]: ...
def measure_colocalization(
    images: dict[str, np.ndarray],
    rows: int,
    cols: int,
    masks: dict[str, np.ndarray] | None = ...,
    labels: np.ndarray | None = ...,
    threshold_percent: float = ...,
    fast_costes: str = ...,
    costes_scale_max: float = ...,
    do_corr_and_slope: bool = ...,
    do_manders: bool = ...,
    do_rwc: bool = ...,
    do_overlap: bool = ...,
    do_costes: bool = ...,
    wants_image_measurements: bool = ...,
    wants_object_measurements: bool = ...,
    *,
    float32: bool = ...,
) -> tuple[dict[str, float], dict[str, np.ndarray]]: ...
def calculate_illumination_each(
    pixels: np.ndarray,
    rows: int,
    cols: int,
    mask: np.ndarray | None = ...,
    intensity_choice: str = ...,
    block_size: int = ...,
    dilate_objects: bool = ...,
    object_dilation_radius: int = ...,
    smoothing_method: str = ...,
    automatic_object_width: str = ...,
    object_width: float = ...,
    size_of_smoothing_filter: float = ...,
    rescale_option: str = ...,
) -> np.ndarray: ...
def calculate_illumination_across(
    images: list[tuple[np.ndarray, np.ndarray | None]],
    rows: int,
    cols: int,
    intensity_choice: str = ...,
    block_size: int = ...,
    dilate_objects: bool = ...,
    object_dilation_radius: int = ...,
    smoothing_method: str = ...,
    automatic_object_width: str = ...,
    object_width: float = ...,
    size_of_smoothing_filter: float = ...,
    rescale_option: str = ...,
) -> np.ndarray: ...
def summarize_image_quality_thresholds(
    columns: dict[str, list[float]],
) -> dict[str, float]: ...
def measure_image_quality(
    pixels: np.ndarray,
    name: str,
    blur_scales: list[int],
    saturation: bool,
    include_scaling: bool,
    scaling: float | None,
    float32: bool,
    intensity: bool = ...,
    thresholds: list[tuple[str, float, bool, bool, bool]] | None = ...,
    all_thresholds: bool = ...,
    mask: np.ndarray | None = ...,
) -> dict[str, float]: ...
