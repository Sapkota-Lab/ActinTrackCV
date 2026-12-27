"""Compact manual Filament Orientation display from a saved snapshot.

Reads persisted VO-6B results only. Filtering happens before VO-6A summaries.
Stale or missing snapshots never contribute current numeric values.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from actintrack_app.manual_measurement_freshness import (
    FRESHNESS_CURRENT,
    FRESHNESS_STALE,
    PRESENCE_CORRUPT,
    PRESENCE_MISSING,
    PRESENCE_UNAVAILABLE,
    evaluate_manual_measurement_freshness,
)
from actintrack_app.manual_measurement_persistence import ManualMeasurementSnapshot
from actintrack_app.manual_measurement_run import (
    build_manual_measurement_freshness_inputs,
    evaluate_manual_measurement_setup,
)
from actintrack_app.manual_measurements import (
    ManualCoverageRow,
    ManualFilamentFrameResult,
    summarize_manual_measurements,
)
from actintrack_app.manual_track_persistence import (
    ManualTrackPersistenceError,
    load_manual_tracks,
)

SOURCE_FRAME_INDEX_BASIS = "0-based original source frame index"
DISPLAY_FRAME_INDEX_BASIS = "1-based display frame = source frame index + 1"
MISSING_DISPLAY = "—"
ACTION_MISSING = (
    "Confirm filaments, set a positive spacing, and run Metrics. "
    "Analysis does not measure automatically."
)
ACTION_STALE = "Saved manual Filament Orientation is outdated. Run Metrics again."


@dataclass(frozen=True)
class ManualTrackFrameDisplay:
    track_id: str
    track_name: str
    source_frame_index: int
    display_frame: int
    median_angle_relative_nucleus_deg: float | None
    valid_spatial_count: int
    exclusion_reason: str


@dataclass(frozen=True)
class ManualFrameDisplay:
    source_frame_index: int
    display_frame: int
    pooled_median_deg: float | None
    equal_filament_median_deg: float | None
    accepted_local_count: int
    contributing_track_ids: tuple[str, ...]


@dataclass(frozen=True)
class ManualTrackDisplay:
    track_id: str
    track_name: str
    pooled_median_deg: float | None
    equal_frame_median_deg: float | None
    accepted_local_count: int
    contributing_source_frames: tuple[int, ...]


@dataclass(frozen=True)
class ManualLocalDisplay:
    track_id: str
    source_frame_index: int
    sample_index: int
    s_px: float
    x_px: float
    y_px: float
    angle_relative_nucleus_deg: float | None
    included: bool
    exclusion_reason: str


@dataclass(frozen=True)
class ManualFilamentOrientationDisplay:
    sample_id: str
    run_id: str
    presence: str
    freshness: str | None
    is_current: bool
    missing_reason: str
    action: str
    spacing_value: float | None
    spacing_unit: str | None
    spacing_px: float | None
    microns_per_pixel: float | None
    source_frame_index_basis: str
    display_frame_index_basis: str
    selected_track_ids: tuple[str, ...]
    source_frame_start: int | None
    source_frame_end: int | None
    available_track_ids: tuple[str, ...]
    track_frames: tuple[ManualTrackFrameDisplay, ...]
    coverage: tuple[ManualCoverageRow, ...]
    frames: tuple[ManualFrameDisplay, ...]
    tracks: tuple[ManualTrackDisplay, ...]
    locals: tuple[ManualLocalDisplay, ...]
    video_pooled_median_deg: float | None
    equal_frames_median_deg: float | None
    equal_filaments_median_deg: float | None
    accepted_local_count: int
    snapshot: ManualMeasurementSnapshot | None = None


def load_manual_filament_orientation_display(
    root: Path,
    sample_id: str,
    *,
    media_path: Path | None,
    track_ids: Sequence[str] | None = None,
    source_frame_start: int | None = None,
    source_frame_end: int | None = None,
    nucleus_pending_review: bool = False,
) -> ManualFilamentOrientationDisplay:
    """Load a saved snapshot and summarize the filtered current selection."""
    setup = evaluate_manual_measurement_setup(
        root,
        sample_id,
        nucleus_pending_review=nucleus_pending_review,
    )
    current_inputs = None
    if media_path is not None and setup.eligible:
        current_inputs = build_manual_measurement_freshness_inputs(
            root,
            sample_id,
            source_path=media_path,
            nucleus_pending_review=nucleus_pending_review,
        )
    freshness = evaluate_manual_measurement_freshness(
        root,
        sample_id,
        current_inputs,
        setup_reason=setup.reason,
    )
    snapshot = freshness.snapshot
    available = _available_track_ids(snapshot)
    selected = tuple(track_ids) if track_ids is not None else available
    if snapshot is None or freshness.freshness != FRESHNESS_CURRENT:
        reason = freshness.reason or ACTION_MISSING
        action = ACTION_STALE if freshness.freshness == FRESHNESS_STALE else ACTION_MISSING
        if freshness.presence == PRESENCE_CORRUPT:
            reason = "Manual Filament Orientation snapshot is unreadable."
            action = ACTION_MISSING
        if freshness.presence in {PRESENCE_MISSING, PRESENCE_UNAVAILABLE} and setup.reason:
            reason = setup.reason
        return _empty_display(
            sample_id=sample_id,
            run_id="" if snapshot is None else snapshot.run_id,
            presence=freshness.presence,
            freshness=freshness.freshness,
            missing_reason=reason,
            action=action,
            selected_track_ids=selected,
            source_frame_start=source_frame_start,
            source_frame_end=source_frame_end,
            available_track_ids=available,
            snapshot=snapshot,
        )
    display = summarize_saved_manual_snapshot(
        snapshot,
        track_ids=selected,
        source_frame_start=source_frame_start,
        source_frame_end=source_frame_end,
        track_names=current_manual_track_names(root, sample_id, snapshot),
    )
    return display


def current_manual_track_names(
    root: Path,
    sample_id: str,
    snapshot: ManualMeasurementSnapshot | None = None,
) -> dict[str, str]:
    """Prefer live track names; fall back to snapshot names, then IDs."""
    names: dict[str, str] = {}
    if snapshot is not None:
        for item in snapshot.result.filament_frames:
            names[item.track_id] = item.track_name or item.track_id
        for row in snapshot.result.coverage:
            names.setdefault(row.track_id, row.track_id)
    try:
        document = load_manual_tracks(Path(root), sample_id)
    except (OSError, ManualTrackPersistenceError):
        document = None
    if document is not None:
        for track in document.tracks:
            names[track.track_id] = track.name or track.track_id
    return names


def summarize_saved_manual_snapshot(
    snapshot: ManualMeasurementSnapshot,
    *,
    track_ids: Sequence[str] | None = None,
    source_frame_start: int | None = None,
    source_frame_end: int | None = None,
    track_names: Mapping[str, str] | None = None,
) -> ManualFilamentOrientationDisplay:
    """Filter a current snapshot, then compute VO-6A summaries once."""
    result = snapshot.result
    available = tuple(dict.fromkeys(item.track_id for item in result.filament_frames))
    if not available:
        available = tuple(dict.fromkeys(row.track_id for row in result.coverage))
    selected = tuple(str(track_id) for track_id in (track_ids if track_ids is not None else available))
    names = dict(track_names or {})
    start = result.frame_start if source_frame_start is None else int(source_frame_start)
    end = result.frame_end if source_frame_end is None else int(source_frame_end)
    if end < start:
        raise ValueError("Source frame range must be inclusive and ordered.")
    frame_indices = tuple(range(start, end + 1))
    filtered_frames = tuple(
        item
        for item in result.filament_frames
        if item.track_id in selected and start <= item.frame_index <= end
    )
    filtered_coverage = tuple(
        row
        for row in result.coverage
        if row.track_id in selected and start <= row.frame_index <= end
    )
    frame_summaries, track_summaries, video = summarize_manual_measurements(
        filtered_frames,
        track_ids=selected,
        frame_indices=frame_indices,
    )
    locals_ = tuple(
        ManualLocalDisplay(
            track_id=sample.track_id,
            source_frame_index=sample.frame_index,
            sample_index=sample.sample_index,
            s_px=sample.s_px,
            x_px=sample.x_px,
            y_px=sample.y_px,
            angle_relative_nucleus_deg=sample.angle_relative_nucleus_deg,
            included=sample.included,
            exclusion_reason=sample.exclusion_reason,
        )
        for item in filtered_frames
        for sample in item.locals
    )
    return ManualFilamentOrientationDisplay(
        sample_id=snapshot.sample_id,
        run_id=snapshot.run_id,
        presence="present",
        freshness=FRESHNESS_CURRENT,
        is_current=True,
        missing_reason="",
        action="",
        spacing_value=snapshot.run_inputs.spacing_value,
        spacing_unit=snapshot.run_inputs.spacing_unit,
        spacing_px=result.spacing_px,
        microns_per_pixel=snapshot.run_inputs.microns_per_pixel,
        source_frame_index_basis=SOURCE_FRAME_INDEX_BASIS,
        display_frame_index_basis=DISPLAY_FRAME_INDEX_BASIS,
        selected_track_ids=selected,
        source_frame_start=start,
        source_frame_end=end,
        available_track_ids=available,
        track_frames=tuple(_track_frame_display(item, names) for item in filtered_frames),
        coverage=filtered_coverage,
        frames=tuple(
            ManualFrameDisplay(
                source_frame_index=item.frame_index,
                display_frame=item.frame_index + 1,
                pooled_median_deg=item.pooled_median_deg,
                equal_filament_median_deg=item.equal_filament_median_deg,
                accepted_local_count=item.accepted_local_count,
                contributing_track_ids=item.contributing_track_ids,
            )
            for item in frame_summaries
        ),
        tracks=tuple(
            ManualTrackDisplay(
                track_id=item.track_id,
                track_name=_resolved_track_name(item.track_id, names, snapshot),
                pooled_median_deg=item.pooled_median_deg,
                equal_frame_median_deg=item.equal_frame_median_deg,
                accepted_local_count=item.accepted_local_count,
                contributing_source_frames=item.contributing_frame_indices,
            )
            for item in track_summaries
        ),
        locals=locals_,
        video_pooled_median_deg=video.pooled_median_deg,
        equal_frames_median_deg=video.equal_filament_hierarchy_median_deg,
        equal_filaments_median_deg=video.equal_frame_hierarchy_median_deg,
        accepted_local_count=video.accepted_local_count,
        snapshot=snapshot,
    )


def manual_filament_orientation_csv(display: ManualFilamentOrientationDisplay) -> str:
    """Export filtered summaries, locals, and coverage with full float precision."""
    if not display.is_current:
        raise ValueError(display.missing_reason or "Manual Filament Orientation is not current.")
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "record_type",
            "sample_id",
            "run_id",
            "track_id",
            "source_frame_index",
            "display_frame",
            "source_frame_index_basis",
            "display_frame_index_basis",
            "spacing_value",
            "spacing_unit",
            "spacing_px",
            "microns_per_pixel",
            "value_name",
            "value",
            "valid_spatial_count",
            "included",
            "exclusion_or_coverage_reason",
            "sample_index",
            "s_px",
            "x_px",
            "y_px",
        ]
    )
    common = [
        display.sample_id,
        display.run_id,
    ]
    basis = [display.source_frame_index_basis, display.display_frame_index_basis]
    spacing = [
        _csv_number(display.spacing_value),
        display.spacing_unit or "",
        _csv_number(display.spacing_px),
        _csv_number(display.microns_per_pixel),
    ]
    for name, value in (
        ("video_pooled_median_deg", display.video_pooled_median_deg),
        ("equal_frames_median_deg", display.equal_frames_median_deg),
        ("equal_filaments_median_deg", display.equal_filaments_median_deg),
    ):
        writer.writerow(
            ["video_summary", *common, "", "", "", *basis, *spacing, name, _csv_number(value), display.accepted_local_count, "", "", "", "", "", ""]
        )
    for item in display.track_frames:
        writer.writerow(
            [
                "track_frame",
                *common,
                item.track_id,
                item.source_frame_index,
                item.display_frame,
                *basis,
                *spacing,
                "track_frame_median_deg",
                _csv_number(item.median_angle_relative_nucleus_deg),
                item.valid_spatial_count,
                "",
                item.exclusion_reason,
                "",
                "",
                "",
                "",
            ]
        )
    for item in display.frames:
        writer.writerow(
            [
                "frame_summary",
                *common,
                "",
                item.source_frame_index,
                item.display_frame,
                *basis,
                *spacing,
                "frame_pooled_median_deg",
                _csv_number(item.pooled_median_deg),
                item.accepted_local_count,
                "",
                "",
                "",
                "",
                "",
                "",
            ]
        )
        writer.writerow(
            [
                "frame_summary",
                *common,
                "",
                item.source_frame_index,
                item.display_frame,
                *basis,
                *spacing,
                "frame_equal_filament_median_deg",
                _csv_number(item.equal_filament_median_deg),
                item.accepted_local_count,
                "",
                "",
                "",
                "",
                "",
                "",
            ]
        )
    for item in display.tracks:
        writer.writerow(
            [
                "track_summary",
                *common,
                item.track_id,
                "",
                "",
                *basis,
                *spacing,
                "track_pooled_median_deg",
                _csv_number(item.pooled_median_deg),
                item.accepted_local_count,
                "",
                "",
                "",
                "",
                "",
                "",
            ]
        )
        writer.writerow(
            [
                "track_summary",
                *common,
                item.track_id,
                "",
                "",
                *basis,
                *spacing,
                "track_equal_frame_median_deg",
                _csv_number(item.equal_frame_median_deg),
                item.accepted_local_count,
                "",
                "",
                "",
                "",
                "",
                "",
            ]
        )
    for item in display.locals:
        writer.writerow(
            [
                "local",
                *common,
                item.track_id,
                item.source_frame_index,
                item.source_frame_index + 1,
                *basis,
                *spacing,
                "local_angle_relative_nucleus_deg",
                _csv_number(item.angle_relative_nucleus_deg),
                "",
                "1" if item.included else "0",
                item.exclusion_reason,
                item.sample_index,
                _csv_number(item.s_px),
                _csv_number(item.x_px),
                _csv_number(item.y_px),
            ]
        )
    for row in display.coverage:
        writer.writerow(
            [
                "coverage",
                *common,
                row.track_id,
                row.frame_index,
                row.frame_index + 1,
                *basis,
                *spacing,
                row.status,
                "",
                "",
                "",
                row.reason,
                "",
                "",
                "",
                "",
            ]
        )
    return buffer.getvalue()


def manual_filament_orientation_copy_text(display: ManualFilamentOrientationDisplay) -> str:
    if not display.is_current:
        return display.missing_reason or ACTION_MISSING
    lines = [
        f"Sample: {display.sample_id}",
        f"Run: {display.run_id}",
        f"Spacing: {_csv_number(display.spacing_value)} {display.spacing_unit or ''}".strip(),
        f"Source frame index basis: {display.source_frame_index_basis}",
        f"Display frame index basis: {display.display_frame_index_basis}",
        f"Video pooled median (°): {_display_number(display.video_pooled_median_deg)}",
        (
            "Equal frames (°), median of per-frame equal-filament summaries: "
            f"{_display_number(display.equal_frames_median_deg)}"
        ),
        (
            "Equal filaments (°), median of per-track equal-frame summaries: "
            f"{_display_number(display.equal_filaments_median_deg)}"
        ),
    ]
    return "\n".join(lines)


def _resolved_track_name(
    track_id: str,
    names: Mapping[str, str],
    snapshot: ManualMeasurementSnapshot,
) -> str:
    live = str(names.get(track_id) or "").strip()
    if live:
        return live
    for item in snapshot.result.filament_frames:
        if item.track_id == track_id and item.track_name:
            return item.track_name
    return track_id


def _track_frame_display(
    item: ManualFilamentFrameResult,
    names: Mapping[str, str] | None = None,
) -> ManualTrackFrameDisplay:
    resolved = str((names or {}).get(item.track_id) or "").strip()
    return ManualTrackFrameDisplay(
        track_id=item.track_id,
        track_name=resolved or item.track_name or item.track_id,
        source_frame_index=item.frame_index,
        display_frame=item.frame_index + 1,
        median_angle_relative_nucleus_deg=item.median_angle_relative_nucleus_deg,
        valid_spatial_count=len(item.accepted_angles_deg),
        exclusion_reason=item.exclusion_reason,
    )


def _available_track_ids(snapshot: ManualMeasurementSnapshot | None) -> tuple[str, ...]:
    if snapshot is None:
        return ()
    ids = [item.track_id for item in snapshot.result.filament_frames]
    ids.extend(row.track_id for row in snapshot.result.coverage)
    return tuple(dict.fromkeys(ids))


def _empty_display(
    *,
    sample_id: str,
    run_id: str,
    presence: str,
    freshness: str | None,
    missing_reason: str,
    action: str,
    selected_track_ids: tuple[str, ...],
    source_frame_start: int | None,
    source_frame_end: int | None,
    available_track_ids: tuple[str, ...],
    snapshot: ManualMeasurementSnapshot | None,
) -> ManualFilamentOrientationDisplay:
    spacing_value = None if snapshot is None else snapshot.run_inputs.spacing_value
    spacing_unit = None if snapshot is None else snapshot.run_inputs.spacing_unit
    spacing_px = None if snapshot is None else snapshot.result.spacing_px
    microns = None if snapshot is None else snapshot.run_inputs.microns_per_pixel
    return ManualFilamentOrientationDisplay(
        sample_id=sample_id,
        run_id=run_id,
        presence=presence,
        freshness=freshness,
        is_current=False,
        missing_reason=missing_reason,
        action=action,
        spacing_value=spacing_value,
        spacing_unit=spacing_unit,
        spacing_px=spacing_px,
        microns_per_pixel=microns,
        source_frame_index_basis=SOURCE_FRAME_INDEX_BASIS,
        display_frame_index_basis=DISPLAY_FRAME_INDEX_BASIS,
        selected_track_ids=selected_track_ids,
        source_frame_start=source_frame_start,
        source_frame_end=source_frame_end,
        available_track_ids=available_track_ids,
        track_frames=(),
        coverage=(),
        frames=(),
        tracks=(),
        locals=(),
        video_pooled_median_deg=None,
        equal_frames_median_deg=None,
        equal_filaments_median_deg=None,
        accepted_local_count=0,
        snapshot=snapshot,
    )


def _csv_number(value: float | None) -> str:
    if value is None:
        return ""
    return repr(float(value))


def _display_number(value: float | None) -> str:
    if value is None:
        return MISSING_DISPLAY
    return repr(float(value))
