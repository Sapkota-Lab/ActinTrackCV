"""Saved manual-measurement inputs, independent of result snapshots.

Spacing has no scientific default. Restriction defaults on only when the
analysis region is currently valid and the researcher has not saved a choice.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actintrack_app.manual_tracks import _require_safe_id
from actintrack_app.metadata import get_sample_annotation, save_sample_crop_annotation
from actintrack_app.schema_compat import manual_measurement_settings_path
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR

ANNOTATION_FIELD_MANUAL_MEASUREMENT_SETTINGS = "manual_measurement_settings"
SETTINGS_SCHEMA_VERSION = 1
SETTINGS_KIND = "manual_measurement_settings"
SPACING_UNIT_PX = "px"
SPACING_UNIT_UM = "um"
SPACING_UNITS = frozenset({SPACING_UNIT_PX, SPACING_UNIT_UM})

REASON_SPACING = "Set a positive manual measurement spacing before Run Metrics."
REASON_SPACING_UNIT = "Choose px or µm for manual measurement spacing."
REASON_CALIBRATION = "µm spacing requires a positive microns-per-pixel calibration."
REASON_NUCLEUS = "Confirm a fixed nucleus before manual measurement."
REASON_NUCLEUS_REVIEW = "Nucleus is pending review."
REASON_REGION = "Restrict measurements to analysis region requires a valid region."
REASON_TRACKS = "Confirm at least one manual filament before measurement."


class ManualMeasurementSettingsError(ValueError):
    """Raised when saved manual-measurement settings cannot be trusted."""


@dataclass(frozen=True)
class ManualMeasurementSettings:
    spacing_value: float | None = None
    spacing_unit: str | None = None
    restrict_to_analysis_region: bool | None = None

    @property
    def has_explicit_spacing(self) -> bool:
        return (
            self.spacing_value is not None
            and self.spacing_unit in SPACING_UNITS
            and math.isfinite(self.spacing_value)
            and self.spacing_value > 0.0
        )


def load_manual_measurement_settings(
    root: Path,
    sample_id: str,
) -> ManualMeasurementSettings:
    """Load saved settings. Missing files mean the researcher has not chosen yet."""
    sid = _safe_sample_id(sample_id)
    annotation = get_sample_annotation(root, sid) or {}
    payload = annotation.get(ANNOTATION_FIELD_MANUAL_MEASUREMENT_SETTINGS)
    if payload in (None, ""):
        path = manual_measurement_settings_path(root, sid)
        if not path.is_file():
            return ManualMeasurementSettings()
        payload = _read_json(path)
    return _settings_from_dict(payload)


def save_manual_measurement_settings(
    root: Path,
    sample_id: str,
    settings: ManualMeasurementSettings,
) -> ManualMeasurementSettings:
    """Persist settings with annotations when present, otherwise beside them."""
    sid = _safe_sample_id(sample_id)
    cleaned = _validated_settings(settings)
    payload = _settings_to_dict(cleaned)
    annotation = get_sample_annotation(root, sid)
    if annotation is not None:
        updated = dict(annotation)
        updated[ANNOTATION_FIELD_MANUAL_MEASUREMENT_SETTINGS] = payload
        save_sample_crop_annotation(
            Path(root) / METADATA_DIR / CROP_METADATA_JSON,
            sid,
            updated,
        )
    _atomic_write_json(manual_measurement_settings_path(root, sid), payload)
    return cleaned


def preserve_manual_measurement_settings(
    annotation: dict[str, Any],
    previous: dict[str, Any] | None,
) -> dict[str, Any]:
    """Keep saved measurement settings when another annotation rebuild occurs."""
    if previous and ANNOTATION_FIELD_MANUAL_MEASUREMENT_SETTINGS in previous:
        annotation[ANNOTATION_FIELD_MANUAL_MEASUREMENT_SETTINGS] = previous[
            ANNOTATION_FIELD_MANUAL_MEASUREMENT_SETTINGS
        ]
    return annotation


def resolved_restrict_to_analysis_region(
    settings: ManualMeasurementSettings,
    *,
    region_valid: bool,
) -> bool:
    if settings.restrict_to_analysis_region is None:
        return bool(region_valid)
    return bool(settings.restrict_to_analysis_region)


def _validated_settings(settings: ManualMeasurementSettings) -> ManualMeasurementSettings:
    spacing = settings.spacing_value
    unit = settings.spacing_unit
    restrict = settings.restrict_to_analysis_region
    if spacing is not None:
        spacing = float(spacing)
        if not math.isfinite(spacing) or spacing <= 0.0:
            raise ManualMeasurementSettingsError(
                "Manual measurement spacing must be positive and finite."
            )
    if unit is not None:
        unit = str(unit)
        if unit not in SPACING_UNITS:
            raise ManualMeasurementSettingsError("Spacing unit must be px or um.")
    if restrict is not None:
        restrict = bool(restrict)
    return ManualMeasurementSettings(
        spacing_value=spacing,
        spacing_unit=unit,
        restrict_to_analysis_region=restrict,
    )


def _settings_to_dict(settings: ManualMeasurementSettings) -> dict[str, Any]:
    return {
        "schema_version": SETTINGS_SCHEMA_VERSION,
        "kind": SETTINGS_KIND,
        "spacing_value": settings.spacing_value,
        "spacing_unit": settings.spacing_unit,
        "restrict_to_analysis_region": settings.restrict_to_analysis_region,
    }


def _settings_from_dict(payload: Any) -> ManualMeasurementSettings:
    if not isinstance(payload, dict):
        raise ManualMeasurementSettingsError("Manual measurement settings must be an object.")
    version = payload.get("schema_version", SETTINGS_SCHEMA_VERSION)
    kind = payload.get("kind", SETTINGS_KIND)
    if version != SETTINGS_SCHEMA_VERSION or kind != SETTINGS_KIND:
        raise ManualMeasurementSettingsError("Manual measurement settings schema is unsupported.")
    spacing = payload.get("spacing_value")
    unit = payload.get("spacing_unit")
    restrict = payload.get("restrict_to_analysis_region")
    return _validated_settings(
        ManualMeasurementSettings(
            spacing_value=None if spacing is None else float(spacing),
            spacing_unit=None if unit in (None, "") else str(unit),
            restrict_to_analysis_region=None if restrict is None else bool(restrict),
        )
    )


def _safe_sample_id(sample_id: str) -> str:
    try:
        return _require_safe_id(sample_id, label="sample_id")
    except Exception as exc:
        raise ManualMeasurementSettingsError(str(exc)) from exc


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManualMeasurementSettingsError(
            f"Manual measurement settings could not be read: {path}"
        ) from exc


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8")
        fd_owned = False
        with handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
