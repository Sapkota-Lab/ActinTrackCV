"""Pure manual-track measurements and aggregation.

Uses VO-3 on confirmed active VO-4 decisions only. Independent of Qt and of
automatic video structural orientation results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from actintrack_app.manual_filament_geometry import (
    ManualFilamentGeometryError,
    ManualFilamentSample,
    measure_manual_filament_orientation,
    resolve_spacing_px,
)
from actintrack_app.manual_tracks import (
    STATUS_CONFIRMED,
    STATUS_FINISHED,
    STATUS_MISSING,
    STATUS_NOT_STARTED,
    STATUS_PENDING,
    ManualTrackDocument,
    frame_status,
    stored_decision,
)

REASON_PENDING = "Pending guide is not a confirmed measurement."
REASON_MISSING = "Filament is marked missing on this frame."
REASON_FINISHED = "Frame is at or after the exclusive track finish."
REASON_NOT_STARTED = "Track has not started on this frame."
REASON_NO_VALID_SAMPLES = "No accepted local samples on this filament-frame."
REASON_GEOMETRY = "Confirmed geometry could not be measured."


@dataclass(frozen=True)
class ManualLocalMeasurement:
    track_id: str
    frame_index: int
    sample_index: int
    s_px: float
    x_px: float
    y_px: float
    tangent_xy: tuple[float, float] | None
    local_orientation_deg: float | None
    angle_relative_nucleus_deg: float | None
    included: bool
    exclusion_reason: str


@dataclass(frozen=True)
class ManualFilamentFrameResult:
    track_id: str
    track_name: str
    frame_index: int
    status: str
    measured: bool
    locals: tuple[ManualLocalMeasurement, ...]
    accepted_angles_deg: tuple[float, ...]
    median_angle_relative_nucleus_deg: float | None
    exclusion_reason: str
    confirmation_method: str | None
    source_frame: int | None


@dataclass(frozen=True)
class ManualCoverageRow:
    track_id: str
    frame_index: int
    status: str
    reason: str


@dataclass(frozen=True)
class ManualFrameSummary:
    frame_index: int
    pooled_median_deg: float | None
    equal_filament_median_deg: float | None
    contributing_track_ids: tuple[str, ...]
    accepted_local_count: int


@dataclass(frozen=True)
class ManualTrackSummary:
    track_id: str
    pooled_median_deg: float | None
    equal_frame_median_deg: float | None
    contributing_frame_indices: tuple[int, ...]
    accepted_local_count: int


@dataclass(frozen=True)
class ManualVideoSummary:
    pooled_median_deg: float | None
    equal_filament_hierarchy_median_deg: float | None
    equal_frame_hierarchy_median_deg: float | None
    contributing_frame_indices: tuple[int, ...]
    contributing_track_ids: tuple[str, ...]
    accepted_local_count: int


@dataclass(frozen=True)
class ManualVideoMeasurementResult:
    sample_id: str
    source_frame_count: int
    spacing_px: float
    nucleus_xy_raw: tuple[float, float]
    filament_frames: tuple[ManualFilamentFrameResult, ...]
    coverage: tuple[ManualCoverageRow, ...]
    frames: tuple[ManualFrameSummary, ...]
    tracks: tuple[ManualTrackSummary, ...]
    video: ManualVideoSummary
    selected_track_ids: tuple[str, ...]
    frame_start: int
    frame_end: int


def measure_manual_video(
    document: ManualTrackDocument,
    *,
    source_frame_count: int,
    nucleus_xy_raw: tuple[float, float],
    spacing_px: float | None = None,
    spacing_um: float | None = None,
    microns_per_pixel: float | None = None,
    valid_mask: np.ndarray | None = None,
    track_ids: Sequence[str] | None = None,
    frame_start: int | None = None,
    frame_end: int | None = None,
) -> ManualVideoMeasurementResult:
    """Measure confirmed active decisions and summarize the filtered selection."""
    frame_count = _require_frame_count(source_frame_count)
    spacing = resolve_spacing_px(
        spacing_px=spacing_px,
        spacing_um=spacing_um,
        microns_per_pixel=microns_per_pixel,
    )
    nucleus = _validated_nucleus(nucleus_xy_raw)
    image_shape = (int(document.raw_height), int(document.raw_width))
    mask = _validated_raw_mask(valid_mask, image_shape=image_shape)
    selected_ids = _selected_track_ids(document, track_ids)
    start, end = _selected_frame_range(frame_count, frame_start, frame_end)

    filament_frames: list[ManualFilamentFrameResult] = []
    coverage: list[ManualCoverageRow] = []
    tracks_by_id = {track.track_id: track for track in document.tracks}
    for track_id in selected_ids:
        track = tracks_by_id[track_id]
        for frame_index in range(frame_count):
            status = frame_status(track, frame_index)
            coverage.append(
                ManualCoverageRow(
                    track_id=track_id,
                    frame_index=frame_index,
                    status=status,
                    reason=_coverage_reason(status),
                )
            )
            if status != STATUS_CONFIRMED:
                continue
            decision = stored_decision(track, frame_index)
            if decision is None or decision.status != STATUS_CONFIRMED:
                continue
            filament_frames.append(
                _measure_confirmed_frame(
                    track_id=track.track_id,
                    track_name=track.name,
                    frame_index=frame_index,
                    points=decision.points,
                    confirmation_method=decision.confirmation_method,
                    source_frame=decision.source_frame,
                    image_shape=image_shape,
                    nucleus_xy_raw=nucleus,
                    spacing_px=spacing,
                    valid_mask=mask,
                )
            )

    filtered_frames = tuple(
        item
        for item in filament_frames
        if start <= item.frame_index <= end
    )
    filtered_coverage = tuple(
        row
        for row in coverage
        if start <= row.frame_index <= end
    )
    frame_summaries, track_summaries, video = summarize_manual_measurements(
        filtered_frames,
        track_ids=selected_ids,
        frame_indices=tuple(range(start, end + 1)),
    )
    return ManualVideoMeasurementResult(
        sample_id=document.sample_id,
        source_frame_count=frame_count,
        spacing_px=spacing,
        nucleus_xy_raw=nucleus,
        filament_frames=filtered_frames,
        coverage=filtered_coverage,
        frames=frame_summaries,
        tracks=track_summaries,
        video=video,
        selected_track_ids=selected_ids,
        frame_start=start,
        frame_end=end,
    )


def summarize_manual_measurements(
    filament_frames: Sequence[ManualFilamentFrameResult],
    *,
    track_ids: Sequence[str],
    frame_indices: Sequence[int],
) -> tuple[tuple[ManualFrameSummary, ...], tuple[ManualTrackSummary, ...], ManualVideoSummary]:
    """Aggregate already measured filament-frames. Empty inputs stay None."""
    selected_tracks = tuple(dict.fromkeys(str(track_id) for track_id in track_ids))
    selected_frames = tuple(int(frame) for frame in frame_indices)
    if len(selected_frames) != len(set(selected_frames)):
        raise ValueError("Repeated source frame indices are not allowed in summary input.")
    selected_frame_set = set(selected_frames)
    selected_track_set = set(selected_tracks)
    by_key: dict[tuple[str, int], ManualFilamentFrameResult] = {}
    for item in filament_frames:
        if item.track_id not in selected_track_set or item.frame_index not in selected_frame_set:
            continue
        key = (item.track_id, item.frame_index)
        if key in by_key:
            raise ValueError(
                f"Duplicate track-frame record for {item.track_id!r} frame {item.frame_index}."
            )
        by_key[key] = item

    frame_summaries: list[ManualFrameSummary] = []
    for frame_index in selected_frames:
        accepted: list[float] = []
        filament_medians: list[float] = []
        contributors: list[str] = []
        for track_id in selected_tracks:
            item = by_key.get((track_id, frame_index))
            if item is None or item.median_angle_relative_nucleus_deg is None:
                continue
            accepted.extend(item.accepted_angles_deg)
            filament_medians.append(item.median_angle_relative_nucleus_deg)
            contributors.append(track_id)
        frame_summaries.append(
            ManualFrameSummary(
                frame_index=frame_index,
                pooled_median_deg=_ordinary_median(accepted),
                equal_filament_median_deg=_ordinary_median(filament_medians),
                contributing_track_ids=tuple(contributors),
                accepted_local_count=len(accepted),
            )
        )

    track_summaries: list[ManualTrackSummary] = []
    for track_id in selected_tracks:
        accepted = []
        frame_medians: list[float] = []
        contributors: list[int] = []
        for frame_index in selected_frames:
            item = by_key.get((track_id, frame_index))
            if item is None or item.median_angle_relative_nucleus_deg is None:
                continue
            accepted.extend(item.accepted_angles_deg)
            frame_medians.append(item.median_angle_relative_nucleus_deg)
            contributors.append(frame_index)
        track_summaries.append(
            ManualTrackSummary(
                track_id=track_id,
                pooled_median_deg=_ordinary_median(accepted),
                equal_frame_median_deg=_ordinary_median(frame_medians),
                contributing_frame_indices=tuple(contributors),
                accepted_local_count=len(accepted),
            )
        )

    all_locals: list[float] = []
    for item in by_key.values():
        all_locals.extend(item.accepted_angles_deg)
    equal_filament_values = [
        summary.equal_filament_median_deg
        for summary in frame_summaries
        if summary.equal_filament_median_deg is not None
    ]
    equal_frame_values = [
        summary.equal_frame_median_deg
        for summary in track_summaries
        if summary.equal_frame_median_deg is not None
    ]
    video = ManualVideoSummary(
        pooled_median_deg=_ordinary_median(all_locals),
        equal_filament_hierarchy_median_deg=_ordinary_median(equal_filament_values),
        equal_frame_hierarchy_median_deg=_ordinary_median(equal_frame_values),
        contributing_frame_indices=tuple(
            summary.frame_index
            for summary in frame_summaries
            if summary.equal_filament_median_deg is not None
        ),
        contributing_track_ids=tuple(
            summary.track_id
            for summary in track_summaries
            if summary.equal_frame_median_deg is not None
        ),
        accepted_local_count=len(all_locals),
    )
    return tuple(frame_summaries), tuple(track_summaries), video


def _measure_confirmed_frame(
    *,
    track_id: str,
    track_name: str,
    frame_index: int,
    points,
    confirmation_method: str | None,
    source_frame: int | None,
    image_shape: tuple[int, int],
    nucleus_xy_raw: tuple[float, float],
    spacing_px: float,
    valid_mask: np.ndarray | None,
) -> ManualFilamentFrameResult:
    try:
        measured = measure_manual_filament_orientation(
            points,
            image_shape=image_shape,
            nucleus_xy_px=nucleus_xy_raw,
            spacing_px=spacing_px,
            valid_mask=valid_mask,
        )
    except ManualFilamentGeometryError as exc:
        return ManualFilamentFrameResult(
            track_id=track_id,
            track_name=track_name,
            frame_index=frame_index,
            status=STATUS_CONFIRMED,
            measured=False,
            locals=(),
            accepted_angles_deg=(),
            median_angle_relative_nucleus_deg=None,
            exclusion_reason=f"{REASON_GEOMETRY} {exc}",
            confirmation_method=confirmation_method,
            source_frame=source_frame,
        )
    locals_ = tuple(
        _local_from_sample(track_id, frame_index, sample) for sample in measured.samples
    )
    accepted = tuple(
        sample.angle_relative_nucleus_deg
        for sample in measured.samples
        if sample.included and sample.angle_relative_nucleus_deg is not None
    )
    return ManualFilamentFrameResult(
        track_id=track_id,
        track_name=track_name,
        frame_index=frame_index,
        status=STATUS_CONFIRMED,
        measured=True,
        locals=locals_,
        accepted_angles_deg=accepted,
        median_angle_relative_nucleus_deg=_ordinary_median(accepted),
        exclusion_reason="" if accepted else REASON_NO_VALID_SAMPLES,
        confirmation_method=confirmation_method,
        source_frame=source_frame,
    )


def _local_from_sample(
    track_id: str,
    frame_index: int,
    sample: ManualFilamentSample,
) -> ManualLocalMeasurement:
    return ManualLocalMeasurement(
        track_id=track_id,
        frame_index=frame_index,
        sample_index=sample.sample_index,
        s_px=sample.s_px,
        x_px=sample.x_px,
        y_px=sample.y_px,
        tangent_xy=sample.tangent_xy,
        local_orientation_deg=sample.local_orientation_deg,
        angle_relative_nucleus_deg=sample.angle_relative_nucleus_deg,
        included=sample.included,
        exclusion_reason=sample.exclusion_reason,
    )


def _ordinary_median(values: Sequence[float]) -> float | None:
    numbers = [float(value) for value in values]
    if not numbers:
        return None
    return float(np.median(np.asarray(numbers, dtype=np.float64)))


def _coverage_reason(status: str) -> str:
    return {
        STATUS_PENDING: REASON_PENDING,
        STATUS_MISSING: REASON_MISSING,
        STATUS_FINISHED: REASON_FINISHED,
        STATUS_NOT_STARTED: REASON_NOT_STARTED,
        STATUS_CONFIRMED: "",
    }.get(status, "")


def _selected_track_ids(
    document: ManualTrackDocument,
    track_ids: Sequence[str] | None,
) -> tuple[str, ...]:
    known = tuple(track.track_id for track in document.tracks)
    if track_ids is None:
        return known
    selected = tuple(dict.fromkeys(str(track_id) for track_id in track_ids))
    missing = [track_id for track_id in selected if track_id not in known]
    if missing:
        raise ValueError(f"Unknown track ids: {', '.join(missing)}")
    return selected


def _selected_frame_range(
    frame_count: int,
    frame_start: int | None,
    frame_end: int | None,
) -> tuple[int, int]:
    start = 0 if frame_start is None else int(frame_start)
    end = frame_count - 1 if frame_end is None else int(frame_end)
    if start < 0 or end < start or end >= frame_count:
        raise ValueError("Frame range must be an inclusive original source-frame span.")
    return start, end


def _require_frame_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("source_frame_count must be a positive integer.")
    return value


def _validated_nucleus(nucleus_xy_raw: tuple[float, float]) -> tuple[float, float]:
    try:
        x = float(nucleus_xy_raw[0])
        y = float(nucleus_xy_raw[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("Nucleus coordinates must be finite.") from exc
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Nucleus coordinates must be finite.")
    return x, y


def _validated_raw_mask(
    valid_mask: np.ndarray | None,
    *,
    image_shape: tuple[int, int],
) -> np.ndarray | None:
    if valid_mask is None:
        return None
    mask = np.asarray(valid_mask)
    if mask.ndim != 2 or mask.shape != image_shape:
        raise ValueError("Raw mask must match the document raw height and width.")
    return mask.astype(bool, copy=False)
