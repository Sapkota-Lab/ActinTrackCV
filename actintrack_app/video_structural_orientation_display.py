"""Display and summary helpers for persisted video structural orientation.

Reads saved snapshots only. Does not decode video or recompute orientation.
Missing and stale values stay missing; they are never coerced to zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from actintrack_app.structural_orientation import (
    ALGORITHM_NAME,
    ALGORITHM_VERSION,
    StructuralOrientationResult,
    StructuralOrientationSettings,
)
from actintrack_app.video_structural_orientation import (
    VideoStructuralFrameOutcome,
    VideoStructuralOrientationResult,
)
from actintrack_app.video_structural_orientation_freshness import (
    FRESHNESS_CURRENT,
    FRESHNESS_STALE,
    PRESENCE_CORRUPT,
    PRESENCE_MISSING,
    PRESENCE_PRESENT,
    VideoStructuralSnapshotFreshness,
)
from actintrack_app.video_structural_orientation_persistence import (
    VideoStructuralOrientationRunInputs,
    VideoStructuralOrientationSnapshot,
    VideoStructuralOrientationSourceIdentity,
)

SOURCE_FRAME_INDEX_BASIS = "0-based original decode index"
COVERAGE_REPORTED_UNKNOWN = "unknown"
MISSING_DISPLAY = "—"


@dataclass(frozen=True)
class VideoStructuralCoverageDisplay:
    """Valid / decoded / reported coverage for one saved run."""

    scientifically_valid_frame_count: int
    decoded_frame_count: int
    reported_frame_count: int | None
    reported_frame_count_known: bool
    terminal_decoding_status: str
    coverage_complete: bool
    coverage_reason: str
    text: str


@dataclass(frozen=True)
class VideoStructuralFrameSummary:
    """One original-frame summary from a saved structural run."""

    frame_index: int
    method_eligible: bool
    decoded: bool
    scientifically_valid: bool
    measurement_count: int
    median_angle_relative_nucleus_deg: float | None
    failure_reason: str
    exclusion_reason: str
    missing_reason: str


@dataclass(frozen=True)
class VideoStructuralLocalValue:
    """One persisted local orientation measurement."""

    sample_id: str
    run_id: str
    frame_index: int
    measurement_index: int
    x_px: float
    y_px: float
    angle_relative_nucleus_deg: float
    local_orientation_deg: float
    coherence: float


@dataclass(frozen=True)
class VideoStructuralOrientationSummary:
    """Sample-level video structural summary from one saved run."""

    sample_id: str
    run_id: str
    presence: str
    freshness: str | None
    is_current: bool
    has_valid_result: bool
    pooled_median_deg: float | None
    equal_frame_median_deg: float | None
    scientifically_valid_frame_count: int
    decoded_frame_count: int
    reported_frame_count: int | None
    coverage: VideoStructuralCoverageDisplay | None
    missing_reason: str
    frame_summaries: tuple[VideoStructuralFrameSummary, ...]
    local_values: tuple[VideoStructuralLocalValue, ...]


def index_outcomes_by_original_frame(
    result: VideoStructuralOrientationResult,
) -> dict[int, VideoStructuralFrameOutcome]:
    """Map saved outcomes by original decode index. Later duplicates are ignored."""
    indexed: dict[int, VideoStructuralFrameOutcome] = {}
    for outcome in result.frame_outcomes:
        frame_index = int(outcome.frame_index)
        if frame_index not in indexed:
            indexed[frame_index] = outcome
    return indexed


def coverage_display_from_result(
    result: VideoStructuralOrientationResult,
) -> VideoStructuralCoverageDisplay:
    """Format valid/decoded/reported coverage, including unknown reported counts."""
    reported = result.reported_frame_count
    reported_known = reported is not None
    reported_text = (
        str(int(reported)) if reported_known else COVERAGE_REPORTED_UNKNOWN
    )
    valid = int(result.scientifically_valid_frame_count)
    decoded = int(result.decoded_frame_count)
    text = f"{valid} valid / {decoded} decoded / {reported_text} reported"
    status = str(result.terminal_decoding_status or "")
    complete = bool(result.decoding_complete)
    reason = str(result.terminal_decoding_reason or result.failure_reason or "")
    if status and not complete:
        text = f"{text} ({status})"
    return VideoStructuralCoverageDisplay(
        scientifically_valid_frame_count=valid,
        decoded_frame_count=decoded,
        reported_frame_count=None if reported is None else int(reported),
        reported_frame_count_known=reported_known,
        terminal_decoding_status=status,
        coverage_complete=complete,
        coverage_reason=reason,
        text=text,
    )


def _median(values: Sequence[float]) -> float | None:
    finite = [float(value) for value in values if np.isfinite(value)]
    if not finite:
        return None
    return float(np.median(np.asarray(finite, dtype=np.float64)))


def _frame_local_angles(outcome: VideoStructuralFrameOutcome) -> list[float]:
    result = outcome.result
    if result is None or not outcome.scientifically_valid:
        return []
    angles: list[float] = []
    for measurement in result.measurements:
        try:
            angle = float(measurement.angle_relative_nucleus_deg)
        except (TypeError, ValueError):
            continue
        if np.isfinite(angle):
            angles.append(angle)
    return angles


def _frame_median(outcome: VideoStructuralFrameOutcome) -> float | None:
    if not outcome.scientifically_valid or outcome.result is None:
        return None
    persisted = outcome.result.median_angle_relative_nucleus_deg
    if persisted is not None:
        try:
            number = float(persisted)
        except (TypeError, ValueError):
            number = None
        else:
            if np.isfinite(number):
                return number
    return _median(_frame_local_angles(outcome))


def _missing_reason_for_outcome(outcome: VideoStructuralFrameOutcome) -> str:
    if outcome.scientifically_valid:
        return ""
    return (
        str(outcome.exclusion_reason or "").strip()
        or str(outcome.failure_reason or "").strip()
        or "Frame is not scientifically valid."
    )


def frame_summaries_from_result(
    result: VideoStructuralOrientationResult,
) -> tuple[VideoStructuralFrameSummary, ...]:
    summaries: list[VideoStructuralFrameSummary] = []
    for outcome in result.frame_outcomes:
        angles = _frame_local_angles(outcome)
        summaries.append(
            VideoStructuralFrameSummary(
                frame_index=int(outcome.frame_index),
                method_eligible=bool(outcome.method_eligible),
                decoded=bool(outcome.decoded),
                scientifically_valid=bool(outcome.scientifically_valid),
                measurement_count=len(angles),
                median_angle_relative_nucleus_deg=_frame_median(outcome),
                failure_reason=str(outcome.failure_reason or ""),
                exclusion_reason=str(outcome.exclusion_reason or ""),
                missing_reason=_missing_reason_for_outcome(outcome),
            )
        )
    return tuple(summaries)


def local_values_from_snapshot(
    snapshot: VideoStructuralOrientationSnapshot,
) -> tuple[VideoStructuralLocalValue, ...]:
    values: list[VideoStructuralLocalValue] = []
    sample_id = str(snapshot.sample_id)
    run_id = str(snapshot.run_id)
    for outcome in snapshot.result.frame_outcomes:
        if not outcome.scientifically_valid or outcome.result is None:
            continue
        for index, measurement in enumerate(outcome.result.measurements, start=1):
            values.append(
                VideoStructuralLocalValue(
                    sample_id=sample_id,
                    run_id=run_id,
                    frame_index=int(outcome.frame_index),
                    measurement_index=index,
                    x_px=float(measurement.x_px),
                    y_px=float(measurement.y_px),
                    angle_relative_nucleus_deg=float(
                        measurement.angle_relative_nucleus_deg
                    ),
                    local_orientation_deg=float(measurement.local_orientation_deg),
                    coherence=float(measurement.coherence),
                )
            )
    return tuple(values)


def pooled_median_from_result(
    result: VideoStructuralOrientationResult,
) -> float | None:
    """Median of every local angle from scientifically valid frames."""
    angles: list[float] = []
    for outcome in result.frame_outcomes:
        angles.extend(_frame_local_angles(outcome))
    return _median(angles)


def equal_frame_median_from_result(
    result: VideoStructuralOrientationResult,
) -> float | None:
    """Median of per-frame medians from scientifically valid frames."""
    frame_medians: list[float] = []
    for outcome in result.frame_outcomes:
        median = _frame_median(outcome)
        if median is not None:
            frame_medians.append(median)
    return _median(frame_medians)


def overlay_result_for_original_frame(
    snapshot: VideoStructuralOrientationSnapshot,
    original_frame_index: int,
) -> StructuralOrientationResult | None:
    """Return the saved overlay payload for one original frame, or None.

    Uses only that frame's persisted result. Does not fall back to another
    frame or another run.
    """
    try:
        frame_index = int(original_frame_index)
    except (TypeError, ValueError):
        return None
    outcome = index_outcomes_by_original_frame(snapshot.result).get(frame_index)
    if outcome is None or not outcome.scientifically_valid:
        return None
    result = outcome.result
    if result is None or not result.has_valid_result:
        return None
    return result


def source_frame_index_for_preview_slot(
    preview_source_frame_indices: Sequence[int] | None,
    preview_index: int,
) -> int | None:
    """Map a preview-list slot to the original decode index."""
    if preview_source_frame_indices is None:
        return None
    try:
        slot = int(preview_index)
    except (TypeError, ValueError):
        return None
    if slot < 0 or slot >= len(preview_source_frame_indices):
        return None
    try:
        return int(preview_source_frame_indices[slot])
    except (TypeError, ValueError):
        return None


def filter_by_source_frame_range(
    items: Iterable[VideoStructuralFrameSummary] | Iterable[VideoStructuralLocalValue],
    *,
    start_frame_index: int | None = None,
    end_frame_index: int | None = None,
) -> tuple:
    """Keep items whose original source frame index is inside the inclusive range."""
    selected = []
    for item in items:
        frame_index = int(item.frame_index)
        if start_frame_index is not None and frame_index < int(start_frame_index):
            continue
        if end_frame_index is not None and frame_index > int(end_frame_index):
            continue
        selected.append(item)
    return tuple(selected)


def _empty_summary(
    *,
    sample_id: str,
    presence: str,
    freshness: str | None,
    missing_reason: str,
) -> VideoStructuralOrientationSummary:
    return VideoStructuralOrientationSummary(
        sample_id=sample_id,
        run_id="",
        presence=presence,
        freshness=freshness,
        is_current=False,
        has_valid_result=False,
        pooled_median_deg=None,
        equal_frame_median_deg=None,
        scientifically_valid_frame_count=0,
        decoded_frame_count=0,
        reported_frame_count=None,
        coverage=None,
        missing_reason=missing_reason,
        frame_summaries=(),
        local_values=(),
    )


def summarize_video_structural_snapshot(
    snapshot: VideoStructuralOrientationSnapshot | None,
    *,
    sample_id: str = "",
    presence: str = PRESENCE_MISSING,
    freshness: str | None = None,
    require_current: bool = True,
) -> VideoStructuralOrientationSummary:
    """Build a sample summary from one saved snapshot.

    When ``require_current`` is true, stale or missing snapshots contribute
    coverage only through a separate display path; medians stay missing.
    """
    sid = str(sample_id or (snapshot.sample_id if snapshot is not None else "") or "")
    if snapshot is None:
        reason = (
            "Video structural orientation snapshot is corrupt."
            if presence == PRESENCE_CORRUPT
            else "No saved video structural orientation result."
        )
        return _empty_summary(
            sample_id=sid,
            presence=presence,
            freshness=freshness,
            missing_reason=reason,
        )

    coverage = coverage_display_from_result(snapshot.result)
    is_current = freshness == FRESHNESS_CURRENT
    valid_count = int(snapshot.result.scientifically_valid_frame_count)
    has_valid = valid_count > 0
    missing_reason = ""
    pooled = None
    equal_frame = None
    if require_current and not is_current:
        missing_reason = "Saved video structural orientation result is outdated."
    elif not has_valid:
        missing_reason = (
            str(snapshot.result.failure_reason or "").strip()
            or str(snapshot.result.terminal_decoding_reason or "").strip()
            or "No scientifically valid video structural orientation frames."
        )
    else:
        pooled = pooled_median_from_result(snapshot.result)
        equal_frame = equal_frame_median_from_result(snapshot.result)
        if pooled is None or equal_frame is None:
            has_valid = False
            missing_reason = (
                "Scientifically valid frames have no finite local orientation angles."
            )
            pooled = None
            equal_frame = None

    return VideoStructuralOrientationSummary(
        sample_id=sid or str(snapshot.sample_id),
        run_id=str(snapshot.run_id),
        presence=PRESENCE_PRESENT,
        freshness=freshness,
        is_current=is_current,
        has_valid_result=bool(has_valid and (is_current or not require_current)),
        pooled_median_deg=pooled if (is_current or not require_current) else None,
        equal_frame_median_deg=(
            equal_frame if (is_current or not require_current) else None
        ),
        scientifically_valid_frame_count=valid_count,
        decoded_frame_count=int(snapshot.result.decoded_frame_count),
        reported_frame_count=snapshot.result.reported_frame_count,
        coverage=coverage,
        missing_reason=missing_reason,
        frame_summaries=frame_summaries_from_result(snapshot.result),
        local_values=local_values_from_snapshot(snapshot),
    )


def summarize_video_structural_freshness(
    freshness: VideoStructuralSnapshotFreshness | None,
    *,
    sample_id: str = "",
    require_current: bool = True,
) -> VideoStructuralOrientationSummary:
    if freshness is None:
        return _empty_summary(
            sample_id=sample_id,
            presence=PRESENCE_MISSING,
            freshness=None,
            missing_reason="No saved video structural orientation result.",
        )
    return summarize_video_structural_snapshot(
        freshness.snapshot,
        sample_id=sample_id,
        presence=freshness.presence,
        freshness=freshness.freshness,
        require_current=require_current,
    )


def compact_sample_result_values(
    summary: VideoStructuralOrientationSummary,
    *,
    failed_rerun_reason: str = "",
) -> tuple[str, str, str, str]:
    """Return equal-frame text, pooled text, coverage text, and note.

    Missing or stale medians render as an em dash, never as 0.
    Coverage from a present snapshot is still shown when the run is stale.
    """
    equal_text = MISSING_DISPLAY
    pooled_text = MISSING_DISPLAY
    if summary.has_valid_result and summary.equal_frame_median_deg is not None:
        equal_text = f"{float(summary.equal_frame_median_deg):.3f}°"
    if summary.has_valid_result and summary.pooled_median_deg is not None:
        pooled_text = f"{float(summary.pooled_median_deg):.3f}°"

    if summary.coverage is not None:
        coverage_text = summary.coverage.text
    elif summary.presence == PRESENCE_CORRUPT:
        coverage_text = "corrupt snapshot"
    else:
        coverage_text = MISSING_DISPLAY

    notes: list[str] = []
    if summary.freshness and summary.freshness != FRESHNESS_CURRENT:
        notes.append("Outdated — run Metrics again")
    if summary.missing_reason and not summary.has_valid_result:
        notes.append(summary.missing_reason)
    if summary.coverage is not None and not summary.coverage.coverage_complete:
        reason = summary.coverage.coverage_reason or summary.coverage.terminal_decoding_status
        if reason:
            notes.append(reason)
        if not summary.coverage.reported_frame_count_known:
            notes.append("Reported frame count unknown")
    rerun = str(failed_rerun_reason or "").strip()
    if rerun:
        notes.append(f"Last orientation rerun failed: {rerun}")
    # Preserve order while dropping duplicates.
    unique_notes = tuple(dict.fromkeys(note for note in notes if note))
    return equal_text, pooled_text, coverage_text, "; ".join(unique_notes)


def preview_frames_from_indexed_decode(
    decoded_frames: Sequence,
) -> tuple[list, tuple[int, ...]]:
    """Keep successfully decoded crops and their original frame indices."""
    frames = []
    indices: list[int] = []
    for item in decoded_frames:
        crop = getattr(item, "crop", None)
        decoded = bool(getattr(item, "decoded", False))
        if not decoded or crop is None:
            continue
        frames.append(crop)
        indices.append(int(item.frame_index))
    return frames, tuple(indices)


def outcomes_by_frame_from_snapshot(
    snapshot: VideoStructuralOrientationSnapshot | None,
) -> Mapping[int, VideoStructuralFrameOutcome]:
    if snapshot is None:
        return {}
    return index_outcomes_by_original_frame(snapshot.result)


def verified_acquisition_interval_s(annotation: dict | None) -> float | None:
    """Return acquisition interval only when the researcher entered it."""
    from actintrack_app.scientific_calibration import (
        CALIBRATION_SOURCE_RESEARCHER_ENTERED,
        calibration_from_annotation,
    )

    calibration = calibration_from_annotation(annotation)
    if calibration.acquisition_interval_source != CALIBRATION_SOURCE_RESEARCHER_ENTERED:
        return None
    interval = float(calibration.acquisition_interval_s)
    if not np.isfinite(interval) or interval <= 0:
        return None
    return interval


def current_video_structural_run_inputs_for_sample(
    root,
    sample_id: str,
    sample_row: dict | None,
) -> VideoStructuralOrientationRunInputs | None:
    """Rebuild current scientific inputs for freshness comparison. No compute."""
    from pathlib import Path

    from actintrack_app.annotation_schema import (
        annotation_from_legacy,
        cell_region_from_sample_annotation,
        scientific_annotations_from_annotation,
    )
    from actintrack_app.metadata import get_sample_annotation
    from actintrack_app.scientific_annotations import valid_mask_crop_local

    project_root = Path(root)
    annotation = get_sample_annotation(project_root, sample_id) or {}
    orientation, roi = annotation_from_legacy(annotation)
    if roi is None:
        return None
    stored = ""
    if sample_row:
        stored = str(sample_row.get("stored_path") or "").strip()
    if not stored:
        return None
    path = (project_root / stored).resolve()
    nucleus, cutoff = scientific_annotations_from_annotation(annotation)
    cell = cell_region_from_sample_annotation(annotation)
    nucleus_xy = nucleus.to_crop_local(roi) if nucleus is not None else None
    try:
        mask = valid_mask_crop_local(roi, cell_region=cell, cutoff=cutoff)
    except Exception:
        mask = None
    return VideoStructuralOrientationRunInputs(
        source_identity=VideoStructuralOrientationSourceIdentity(
            path=str(path),
            filename=path.name,
        ),
        orientation=orientation,
        effective_oriented_crop=roi,
        nucleus_xy_px=nucleus_xy,
        cell_region=cell,
        cutoff_boundary=cutoff,
        valid_mask=mask,
        settings=StructuralOrientationSettings(),
        algorithm=ALGORITHM_NAME,
        algorithm_version=ALGORITHM_VERSION,
    )


def load_video_structural_summary_for_sample(
    root,
    sample_id: str,
    sample_row: dict | None = None,
    *,
    require_current: bool = True,
) -> VideoStructuralOrientationSummary:
    """Load one sample summary from the saved snapshot and current freshness."""
    from pathlib import Path

    from actintrack_app.video_structural_orientation_freshness import (
        evaluate_video_structural_snapshot_freshness,
    )

    project_root = Path(root)
    inputs = current_video_structural_run_inputs_for_sample(
        project_root, sample_id, sample_row
    )
    if inputs is None:
        from actintrack_app.video_structural_orientation_persistence import (
            load_video_structural_orientation_snapshot,
        )

        try:
            snapshot = load_video_structural_orientation_snapshot(
                project_root, sample_id
            )
        except Exception:
            return summarize_video_structural_snapshot(
                None,
                sample_id=sample_id,
                presence=PRESENCE_CORRUPT,
            )
        return summarize_video_structural_snapshot(
            snapshot,
            sample_id=sample_id,
            presence=PRESENCE_PRESENT if snapshot is not None else PRESENCE_MISSING,
            freshness=FRESHNESS_STALE if snapshot is not None else None,
            require_current=require_current,
        )
    freshness = evaluate_video_structural_snapshot_freshness(
        project_root, sample_id, inputs
    )
    return summarize_video_structural_freshness(
        freshness, sample_id=sample_id, require_current=require_current
    )
