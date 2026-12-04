"""Read and patch a CellProfiler pipeline without translating unrelated modules."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from cp_anywhere.cppipe import (
    _AVERAGING,
    _FILL_HOLES,
    _IPO_FIELDS,
    _IPO_REVISION,
    _ISO_FIELDS,
    _ISO_REVISION,
    _ITO_FIELDS,
    _ITO_REVISION,
    _SECONDARY_METHOD,
    _THRESHOLD_OPERATION,
    _THRESHOLD_SCOPE,
    _THRESHOLD_SETTING_VERSION,
    _UNCLUMP,
    _VARIANCE,
    _WATERSHED,
    _YES_NO,
    CppipeError,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


_IPO = "IdentifyPrimaryObjects"
_ISO = "IdentifySecondaryObjects"
_ITO = "IdentifyTertiaryObjects"
_MODULE = re.compile(r"([^\s:]+):\[(.*)\][ \t]*")
_MIDDLE = {"Foreground": True, "Background": False}
_OTSU_CLASSES = {"Two classes": "otsu", "Three classes": "otsu_three_class"}
_RANGE_LENGTH = 2
_NONNEGATIVE = (0.0, math.inf)
_POSITIVE_INTEGER = (1.0, math.inf)
_UNIT_RANGE = (0.0, 1.0)
_T = TypeVar("_T")
_GLOBAL_OPERATIONS = {
    label: name for label, name in _THRESHOLD_OPERATION.items() if name != "sauvola"
} | {"Measurement": "measurement"}
_LOCAL_OPERATIONS = {
    label: name for label, name in _THRESHOLD_OPERATION.items() if name != "manual"
}


@dataclass(frozen=True)
class _Module:
    name: str
    offset: int
    fields: tuple[str, ...]
    values: dict[str, str]


@dataclass(frozen=True)
class CppipeSeed:
    """Input image names and keyword settings from a linked Identify pair."""

    nuclei_image: str
    cells_image: str
    primary: dict[str, object]
    secondary: dict[str, object]
    _lines: tuple[str, ...] = field(repr=False)
    _ipo: _Module = field(repr=False)
    _iso: _Module = field(repr=False)
    shrink_primary: bool = False


def _choose(choices: Mapping[str, _T], value: str, setting: str) -> _T:
    if value not in choices:
        msg = f"unsupported {setting}: {value!r}"
        raise CppipeError(msg)
    return choices[value]


def _display(choices: Mapping[str, object], value: object, setting: str) -> str:
    for label, option in choices.items():
        if type(value) is type(option) and value == option:
            return label
    msg = f"unsupported {setting}: {value!r}"
    raise CppipeError(msg)


def _number(
    value: object,
    setting: str,
    *,
    integer: bool = False,
    bounds: tuple[float, float] = (-math.inf, math.inf),
) -> int | float:
    minimum, maximum = bounds
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and minimum <= value <= maximum
        and math.isfinite(value)
    ):
        if not integer:
            return float(value)
        if value == int(value):
            return int(value)
    kind = "an integer" if integer else "a number"
    msg = f"{setting} must be {kind} in [{minimum}, {maximum}]; got {value!r}"
    raise CppipeError(msg)


def _range(
    value: object, setting: str, *, integer: bool = False
) -> tuple[int | float, int | float]:
    if isinstance(value, (tuple, list)) and len(value) == _RANGE_LENGTH:
        bounds = _POSITIVE_INTEGER if integer else _UNIT_RANGE
        low, high = (_number(v, setting, integer=integer, bounds=bounds) for v in value)
        if low <= high:
            return low, high
    msg = f"{setting} must be an ordered (minimum, maximum) pair; got {value!r}"
    raise CppipeError(msg)


def _parse_number(raw: str, name: str, *, integer: bool = False) -> int | float:
    try:
        return int(raw) if integer else float(raw)
    except ValueError as exc:
        msg = f"invalid {name}: {raw!r}"
        raise CppipeError(msg) from exc


class _Patch:
    def __init__(self, module: _Module, changes: Mapping[str, object]) -> None:
        self.raw = module.values
        self.values = module.values.copy()
        self.changes = changes
        self.config: dict[str, object] = {}

    def get(self, key: str, default: object) -> object:
        value = self.changes.get(key, default)
        self.config[key] = value
        return value

    def choice(
        self, key: str, choices: Mapping[str, _T], *, name: str | None = None
    ) -> _T:
        name = name or key
        original = _choose(choices, self.raw[name], name)
        label = _display(choices, self.get(key, original), key)
        self.values[name] = label
        return choices[label]

    def numeric(
        self,
        key: str,
        *,
        name: str | None = None,
        integer: bool = False,
        bounds: tuple[float, float] = (-math.inf, math.inf),
        auto: str | None = None,
    ) -> None:
        name = name or key
        original = _parse_number(self.raw[name], name, integer=integer)
        automatic = auto is not None and _choose(_YES_NO, self.raw[auto], auto)
        value = self.get(key, None if automatic else original)
        if auto is not None:
            self.values[auto] = "Yes" if value is None else "No"
            if value is None:
                return
        number = _number(value, key, integer=integer, bounds=bounds)
        if number != original:
            self.values[name] = str(number)

    def range(self, name: str, *, diameter: bool = False) -> None:
        original = tuple(
            _parse_number(v, name, integer=diameter) for v in self.raw[name].split(",")
        )
        if diameter:
            low, high = _range(original, name, integer=True)
            value = self.get("min_diameter", low), self.get("max_diameter", high)
        else:
            value = self.get(name, original)
        bounds = _range(value, name, integer=diameter)
        if bounds != original:
            self.values[name] = ",".join(map(str, bounds))
        if not diameter:
            self.config[name] = bounds

    def _threshold_method(self, original_method: str) -> str:
        raw = self.raw
        scope = self.choice("threshold_scope", _THRESHOLD_SCOPE)
        methods = _GLOBAL_OPERATIONS if scope == "global" else _LOCAL_OPERATIONS
        slot = "global_operation" if scope == "global" else "local_operation"
        classes = _choose(_OTSU_CLASSES, raw["two_class_otsu"], "Otsu classes")
        original: str | float = original_method
        if original_method == "manual":
            original = _parse_number(raw["manual_threshold"], "manual_threshold")
        elif original_method == "otsu":
            original = classes
        value = self.get("threshold", original)
        if isinstance(value, str):
            if value in _OTSU_CLASSES.values():
                self.values["two_class_otsu"] = _display(
                    _OTSU_CLASSES, value, "Otsu classes"
                )
                method = "otsu"
            elif value in ("manual", "measurement"):
                msg = f"unsupported threshold: {value!r}; Manual requires a number"
                raise CppipeError(msg)
            else:
                method = value
        else:
            number = _number(value, "manual_threshold", bounds=_UNIT_RANGE)
            if number != _parse_number(raw["manual_threshold"], "manual_threshold"):
                self.values["manual_threshold"] = str(number)
            method = "manual"
        self.values[slot] = _display(methods, method, f"{scope} threshold method")
        return method

    def threshold(self, *, used: bool = True) -> None:
        raw = self.raw
        version = raw["threshold_setting_version"]
        if version != str(_THRESHOLD_SETTING_VERSION):
            msg = f"unsupported Threshold setting version: {version!r}"
            raise CppipeError(msg)
        global_method = _choose(
            _GLOBAL_OPERATIONS, raw["global_operation"], "global threshold method"
        )
        local_method = _choose(
            _LOCAL_OPERATIONS, raw["local_operation"], "adaptive threshold method"
        )
        original_scope = _choose(
            _THRESHOLD_SCOPE, raw["threshold_scope"], "threshold_scope"
        )
        original_method = global_method if original_scope == "global" else local_method
        if original_method == "measurement":
            # Distance - N does not threshold. Preserve the dormant block
            # without claiming we can use it after a switch.
            if not used:
                return
            msg = "Measurement thresholding is not supported"
            raise CppipeError(msg)
        method = self._threshold_method(original_method)
        self.numeric("threshold_correction_factor")
        self.numeric("threshold_smoothing_scale", bounds=_NONNEGATIVE)
        self.range("threshold_range")
        self.choice("log_transform", _YES_NO)
        self.choice("assign_middle_to_foreground", _MIDDLE)
        self.numeric("adaptive_window_size", integer=True, bounds=_POSITIVE_INTEGER)
        for name in ("lower_outlier_fraction", "upper_outlier_fraction"):
            self.numeric(f"robust_background_{name}", name=name, bounds=_UNIT_RANGE)
        self.choice(
            "robust_background_averaging_method", _AVERAGING, name="averaging_method"
        )
        self.choice(
            "robust_background_variance_method", _VARIANCE, name="variance_method"
        )
        self.numeric(
            "robust_background_number_of_deviations", name="number_of_deviations"
        )
        if (
            method == "robust_background"
            and sum(
                float(self.values[name])
                for name in ("lower_outlier_fraction", "upper_outlier_fraction")
            )
            >= 1
        ):
            msg = "Robust Background outlier fractions must sum to less than one"
            raise CppipeError(msg)


def _translate(module: _Module, changes: Mapping[str, object]) -> _Patch:
    patch = _Patch(module, changes)
    try:
        if module.name == _IPO:
            _primary(patch)
        else:
            _secondary(patch)
        if extra := changes.keys() - patch.config.keys():
            msg = f"settings cannot be exported: {', '.join(sorted(extra))}"
            raise CppipeError(msg)
    except (ValueError, OverflowError) as exc:
        msg = f"{module.name}: {exc}"
        raise CppipeError(msg) from exc
    return patch


def _primary(patch: _Patch) -> None:
    if not _choose(_YES_NO, patch.raw["use_advanced"], "Use advanced settings?"):
        msg = "basic mode is not supported; enable 'Use advanced settings?' and re-save"
        raise CppipeError(msg)
    patch.range("size_range", diameter=True)
    patch.choice("exclude_size", _YES_NO)
    patch.choice("exclude_border_objects", _YES_NO)
    patch.choice("unclump_method", _UNCLUMP)
    patch.choice("watershed_method", _WATERSHED)
    patch.choice("fill_holes", _FILL_HOLES)
    patch.choice("low_resolution_maxima", _YES_NO, name="low_res_maxima")
    patch.numeric("smoothing_filter_size", auto="automatic_smoothing", integer=True)
    patch.numeric(
        "maxima_suppression_size", auto="automatic_suppression", bounds=_NONNEGATIVE
    )
    limit = _choose(
        {"Continue": False, "Erase": True},
        patch.raw["limit_choice"],
        "object count handling",
    )
    original = _parse_number(
        patch.raw["maximum_object_count"], "maximum_object_count", integer=True
    )
    maximum = patch.get("maximum_object_count", original if limit else None)
    patch.values["limit_choice"] = "Continue" if maximum is None else "Erase"
    if maximum is not None:
        count = _number(
            maximum, "maximum_object_count", integer=True, bounds=(2, math.inf)
        )
        if count != original:
            patch.values["maximum_object_count"] = str(count)
    patch.threshold()


def _secondary(patch: _Patch) -> None:
    method = patch.choice("method", _SECONDARY_METHOD)
    patch.choice("fill_holes", _YES_NO)
    discard = patch.choice("discard_edge", _YES_NO, name="wants_discard_edge")
    discard_primary = _choose(
        _YES_NO,
        patch.raw["wants_discard_primary"],
        "Discard the associated primary objects?",
    )
    if discard and discard_primary:
        msg = (
            "discarding associated primary objects with border-touching secondary "
            "objects is not supported"
        )
        raise CppipeError(msg)
    patch.numeric("regularization_factor", bounds=_NONNEGATIVE)
    patch.numeric("distance_to_dilate", integer=True, bounds=_POSITIVE_INTEGER)
    patch.threshold(used=method != "distance_n")


def _read_module(
    lines: tuple[str, ...],
    offset: int,
    name: str,
    revision: int,
    fields: tuple[str, ...],
) -> _Module:
    header = lines[offset].rstrip("\r\n")
    if re.search(rf"[\[|]variable_revision_number:{revision}[|\]]", header) is None:
        msg = (
            f"{name}: unsupported module revision (expected {revision}); "
            "re-save in CellProfiler 4.2.8"
        )
        raise CppipeError(msg)
    saved = []
    for line in lines[offset + 1 :]:
        if not line.strip() or _MODULE.fullmatch(line.rstrip("\r\n")):
            break
        label, separator, value = line.rstrip("\r\n").partition(":")
        if not label.startswith((" ", "\t")) or not separator:
            msg = f"{name}: malformed setting line {line.rstrip()!r}"
            raise CppipeError(msg)
        saved.append(value)
    if len(saved) != len(fields):
        msg = f"{name}: expected {len(fields)} settings, found {len(saved)}"
        raise CppipeError(msg)
    return _Module(name, offset, fields, dict(zip(fields, saved, strict=True)))


def _enabled_modules(lines: tuple[str, ...]) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {_IPO: [], _ISO: [], _ITO: []}
    for index, line in enumerate(lines):
        match = _MODULE.fullmatch(line.rstrip("\r\n"))
        if (
            match
            and match[1] in found
            and not re.search(r"(?:^|\|)enabled:False(?:\||$)", match[2])
        ):
            found[match[1]].append(index)
    return found


def _shrink_primary(
    lines: tuple[str, ...], offsets: list[int], ipo: _Module, iso: _Module
) -> bool:
    value = None
    for offset in offsets:
        if offset <= iso.offset:
            continue
        # Inspect the two subscribers only; unrelated ITOs remain opaque.
        subscribers = [
            line.rstrip("\r\n").partition(":")[2]
            for line in lines[offset + 1 : offset + 3]
        ]
        if subscribers != [iso.values["y_name"], ipo.values["y_name"]]:
            continue
        if value is not None:
            msg = "multiple IdentifyTertiaryObjects modules linked to the Identify pair"
            raise CppipeError(msg)
        module = _read_module(lines, offset, _ITO, _ITO_REVISION, _ITO_FIELDS)
        value = _choose(
            _YES_NO, module.values["shrink"], "IdentifyTertiaryObjects shrink setting"
        )
    return bool(value)


def load_seed(path: str | Path) -> CppipeSeed:
    """Load one enabled, linked primary/secondary pair from a saved pipeline.

    A linked tertiary module can supply the shrink policy. Other modules
    are not imported; callers supply the already-prepared Identify images.
    Distance - N seeds with a dormant Measurement threshold have no
    ``secondary['threshold']`` and cannot switch methods.
    """
    with Path(path).open(encoding="utf-8", newline="") as stream:
        lines = tuple(stream)
    if not lines or not lines[0].startswith("CellProfiler Pipeline:"):
        msg = "not a CellProfiler .cppipe file (missing header line)"
        raise CppipeError(msg)
    modules = _enabled_modules(lines)
    if len(modules[_IPO]) != 1 or len(modules[_ISO]) != 1:
        msg = (
            "expected exactly one enabled IdentifyPrimaryObjects and one enabled "
            "IdentifySecondaryObjects"
        )
        raise CppipeError(msg)
    ipo = _read_module(lines, modules[_IPO][0], _IPO, _IPO_REVISION, _IPO_FIELDS)
    iso = _read_module(lines, modules[_ISO][0], _ISO, _ISO_REVISION, _ISO_FIELDS)
    if ipo.offset >= iso.offset or ipo.values["y_name"] != iso.values["x_name"]:
        msg = (
            "IdentifySecondaryObjects must follow and consume the objects from "
            "IdentifyPrimaryObjects"
        )
        raise CppipeError(msg)
    primary, secondary = _translate(ipo, {}).config, _translate(iso, {}).config
    return CppipeSeed(
        nuclei_image=ipo.values["x_name"],
        cells_image=iso.values["image_name"],
        primary=primary,
        secondary=secondary,
        _lines=lines,
        _ipo=ipo,
        _iso=iso,
        shrink_primary=_shrink_primary(lines, modules[_ITO], ipo, iso),
    )


def write_cppipe(
    path: str | Path,
    seed: CppipeSeed,
    primary: Mapping[str, object],
    secondary: Mapping[str, object],
) -> None:
    """Apply selected kwargs to the source pipeline and write a CellProfiler file.

    Unspecified settings, inactive threshold slots, and unrelated modules
    keep their original text. Nonrepresentable kwargs (such as fractional
    pixel diameters or expansion distances) raise rather than rounding.
    """
    lines = list(seed._lines)
    for module, changes in ((seed._ipo, primary), (seed._iso, secondary)):
        patch = _translate(module, changes)
        for index, name in enumerate(module.fields, module.offset + 1):
            value = patch.values[name]
            if value != module.values[name]:
                line = lines[index]
                label = line.partition(":")[0]
                ending = line[len(line.rstrip("\r\n")) :]
                lines[index] = f"{label}:{value}{ending}"
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        stream.writelines(lines)
