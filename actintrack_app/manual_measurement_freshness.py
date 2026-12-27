"""Freshness of persisted manual measurement snapshots.

Name and color are ignored. Missing setup, missing snapshots, and stale
inputs stay explicit unavailable/stale states rather than numeric zeros.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from actintrack_app.manual_measurement_persistence import (
    ManualMeasurementDraftCorruptError,
    ManualMeasurementPersistenceError,
    ManualMeasurementSnapshot,
    load_manual_measurement_snapshot,
)
from actintrack_app.manual_measurement_run import ManualMeasurementRunInputs

PRESENCE_MISSING = "missing"
PRESENCE_CORRUPT = "corrupt"
PRESENCE_PRESENT = "present"
PRESENCE_UNAVAILABLE = "unavailable"

FRESHNESS_CURRENT = "current"
FRESHNESS_STALE = "stale"


@dataclass(frozen=True)
class ManualMeasurementFreshness:
    presence: str
    freshness: str | None
    reason: str
    snapshot: ManualMeasurementSnapshot | None
    video_median_deg: float | None

    @property
    def is_current(self) -> bool:
        return self.presence == PRESENCE_PRESENT and self.freshness == FRESHNESS_CURRENT


def evaluate_manual_measurement_freshness(
    root: Path,
    sample_id: str,
    current_inputs: ManualMeasurementRunInputs | None,
    *,
    setup_reason: str | None = None,
) -> ManualMeasurementFreshness:
    if current_inputs is None:
        snapshot = _load_optional(root, sample_id)
        return ManualMeasurementFreshness(
            presence=PRESENCE_UNAVAILABLE if snapshot is None else PRESENCE_PRESENT,
            freshness=None if snapshot is None else FRESHNESS_STALE,
            reason=setup_reason or "Manual measurement setup is incomplete.",
            snapshot=snapshot,
            video_median_deg=None,
        )
    try:
        snapshot = load_manual_measurement_snapshot(root, sample_id)
    except (ManualMeasurementDraftCorruptError, ManualMeasurementPersistenceError):
        return ManualMeasurementFreshness(
            presence=PRESENCE_CORRUPT,
            freshness=None,
            reason="Manual measurement snapshot is unreadable.",
            snapshot=None,
            video_median_deg=None,
        )
    if snapshot is None:
        return ManualMeasurementFreshness(
            presence=PRESENCE_MISSING,
            freshness=None,
            reason="Manual measurements have not been run.",
            snapshot=None,
            video_median_deg=None,
        )
    current = manual_measurement_run_inputs_match(snapshot.run_inputs, current_inputs)
    median = snapshot.result.video.pooled_median_deg if current else None
    return ManualMeasurementFreshness(
        presence=PRESENCE_PRESENT,
        freshness=FRESHNESS_CURRENT if current else FRESHNESS_STALE,
        reason="" if current else "Manual measurement inputs changed.",
        snapshot=snapshot,
        video_median_deg=median,
    )


def manual_measurement_run_inputs_match(
    persisted: ManualMeasurementRunInputs,
    current: ManualMeasurementRunInputs,
) -> bool:
    if persisted.source_path != current.source_path:
        return False
    if persisted.source_filename != current.source_filename:
        return False
    if persisted.source_frame_count != current.source_frame_count:
        return False
    if persisted.raw_width != current.raw_width or persisted.raw_height != current.raw_height:
        return False
    if persisted.orientation.as_dict() != current.orientation.as_dict():
        return False
    if persisted.nucleus_xy_raw != current.nucleus_xy_raw:
        return False
    if persisted.spacing_value != current.spacing_value:
        return False
    if persisted.spacing_unit != current.spacing_unit:
        return False
    if persisted.microns_per_pixel != current.microns_per_pixel:
        return False
    if persisted.restrict_to_analysis_region != current.restrict_to_analysis_region:
        return False
    persisted_crop = None if persisted.crop is None else persisted.crop.as_dict()
    current_crop = None if current.crop is None else current.crop.as_dict()
    if persisted_crop != current_crop:
        return False
    if persisted.geometry_fingerprint != current.geometry_fingerprint:
        return False
    return _masks_equal(persisted.valid_mask, current.valid_mask)


def _masks_equal(left: np.ndarray | None, right: np.ndarray | None) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    return bool(np.array_equal(np.asarray(left, dtype=bool), np.asarray(right, dtype=bool)))


def _load_optional(root: Path, sample_id: str) -> ManualMeasurementSnapshot | None:
    try:
        return load_manual_measurement_snapshot(root, sample_id)
    except (ManualMeasurementDraftCorruptError, ManualMeasurementPersistenceError):
        return None
