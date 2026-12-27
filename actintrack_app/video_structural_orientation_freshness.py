"""Freshness of persisted video structural orientation snapshots.

Comparison uses source identity, orientation transform, crop, nucleus,
mask/region/cutoff provenance, algorithm, and settings. Timing is ignored.
Incomplete decode coverage is reported separately from freshness.
Missing or corrupt snapshots are safe non-current states.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from actintrack_app.preview_workflow import (
    DECODE_STATUS_EMPTY,
    DECODE_STATUS_OPEN_FAILED,
)
from actintrack_app.video_structural_orientation_persistence import (
    VideoStructuralOrientationDraftCorruptError,
    VideoStructuralOrientationPersistenceError,
    VideoStructuralOrientationRunInputs,
    VideoStructuralOrientationSnapshot,
    load_video_structural_orientation_snapshot,
)

_HARD_DECODE_FAILURE_STATUSES = frozenset(
    {
        DECODE_STATUS_OPEN_FAILED,
        DECODE_STATUS_EMPTY,
    }
)

PRESENCE_MISSING = "missing"
PRESENCE_CORRUPT = "corrupt"
PRESENCE_PRESENT = "present"

FRESHNESS_CURRENT = "current"
FRESHNESS_STALE = "stale"


@dataclass(frozen=True)
class VideoStructuralSnapshotFreshness:
    """Presence, input freshness, and decode coverage for one sample."""

    presence: str
    freshness: str | None
    coverage_status: str | None
    coverage_complete: bool | None
    coverage_reason: str
    snapshot: VideoStructuralOrientationSnapshot | None

    @property
    def is_current(self) -> bool:
        return self.presence == PRESENCE_PRESENT and self.freshness == FRESHNESS_CURRENT


def evaluate_video_structural_snapshot_freshness(
    root: Path,
    sample_id: str,
    current_inputs: VideoStructuralOrientationRunInputs,
) -> VideoStructuralSnapshotFreshness:
    """Load a snapshot if possible and compare it with current run inputs."""
    try:
        snapshot = load_video_structural_orientation_snapshot(root, sample_id)
    except (
        VideoStructuralOrientationDraftCorruptError,
        VideoStructuralOrientationPersistenceError,
    ):
        return VideoStructuralSnapshotFreshness(
            presence=PRESENCE_CORRUPT,
            freshness=None,
            coverage_status=None,
            coverage_complete=None,
            coverage_reason="",
            snapshot=None,
        )
    if snapshot is None:
        return VideoStructuralSnapshotFreshness(
            presence=PRESENCE_MISSING,
            freshness=None,
            coverage_status=None,
            coverage_complete=None,
            coverage_reason="",
            snapshot=None,
        )
    current = video_structural_run_inputs_match(snapshot.run_inputs, current_inputs)
    result = snapshot.result
    hard_failure = (
        result.decoded_frame_count <= 0
        or result.terminal_decoding_status in _HARD_DECODE_FAILURE_STATUSES
    )
    return VideoStructuralSnapshotFreshness(
        presence=PRESENCE_PRESENT,
        freshness=(
            FRESHNESS_CURRENT if current and not hard_failure else FRESHNESS_STALE
        ),
        coverage_status=result.terminal_decoding_status,
        coverage_complete=bool(result.decoding_complete),
        coverage_reason=result.terminal_decoding_reason,
        snapshot=snapshot,
    )


def video_structural_run_inputs_match(
    persisted: VideoStructuralOrientationRunInputs,
    current: VideoStructuralOrientationRunInputs,
) -> bool:
    """True when scientific run inputs match. Timing is not part of the snapshot."""
    if persisted.source_identity != current.source_identity:
        return False
    if persisted.orientation.as_dict() != current.orientation.as_dict():
        return False
    if persisted.effective_oriented_crop.as_dict() != current.effective_oriented_crop.as_dict():
        return False
    if persisted.nucleus_xy_px != current.nucleus_xy_px:
        return False
    if persisted.cell_region != current.cell_region:
        return False
    if persisted.cutoff_boundary != current.cutoff_boundary:
        return False
    if not _masks_equal(persisted.valid_mask, current.valid_mask):
        return False
    if persisted.algorithm != current.algorithm:
        return False
    if persisted.algorithm_version != current.algorithm_version:
        return False
    if persisted.settings != current.settings:
        return False
    return True


def _masks_equal(left: np.ndarray | None, right: np.ndarray | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return bool(np.array_equal(np.asarray(left), np.asarray(right)))
