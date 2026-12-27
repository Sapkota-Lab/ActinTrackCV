"""Read-only Manual Filament Orientation binding for Metric Analysis.

Loads one current validated snapshot and its own run inputs. Maps saved raw
samples and tangents into the inspection frame. Does not recompute VO-3
geometry or invent missing samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from actintrack_app.manual_filament_orientation_display import (
    ACTION_MISSING,
    ACTION_STALE,
    ManualFilamentOrientationDisplay,
    current_manual_track_names,
    load_manual_filament_orientation_display,
)
from actintrack_app.manual_measurement_freshness import FRESHNESS_STALE
from actintrack_app.manual_measurement_persistence import ManualMeasurementSnapshot
from actintrack_app.manual_measurement_run import ManualMeasurementRunInputs
from actintrack_app.manual_measurements import ManualLocalMeasurement
from actintrack_app.manual_track_persistence import (
    ManualTrackPersistenceError,
    load_manual_tracks,
)
from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.orientation import (
    OrientationState,
    apply_orientation,
    crop_rect_roi,
    oriented_xy_to_crop_local,
    raw_point_to_oriented,
)
from actintrack_app.preview_workflow import (
    CroppedPreviewAnalysis,
    read_indexed_cropped_frames_from_video,
)
from actintrack_app.utils import VIDEO_EXTENSIONS
from actintrack_app.video_processing import MediaLoadError, load_image

INSPECTION_MODE_MANUAL_ORIENTATION = "manual_orientation"
ALL_FILAMENTS_ID = ""
MISSING_FRAME_REASON = "Source frame {index} is missing from the decoded media."
NO_INCLUDED_SAMPLES_REASON = "No included manual samples on this {scope}."
STALE_REASON = ACTION_STALE
MISSING_REASON = ACTION_MISSING


@dataclass(frozen=True)
class MappedManualSample:
    track_id: str
    sample_index: int
    x_px: float
    y_px: float
    tangent_xy: tuple[float, float] | None
    color: str


@dataclass(frozen=True)
class ManualMetricFrameView:
    source_frame_index: int
    decoded: bool
    empty_reason: str
    median_deg: float | None
    accepted_count: int
    scope_label: str
    samples: tuple[MappedManualSample, ...]


@dataclass
class ManualMetricInspectionCache:
    """One inspection binding. Frame changes reuse this cache."""

    sample_id: str
    is_current: bool
    missing_reason: str
    snapshot: ManualMeasurementSnapshot | None
    display: ManualFilamentOrientationDisplay | None
    run_inputs: ManualMeasurementRunInputs | None
    source_frame_indices: tuple[int, ...]
    frames_by_source: dict[int, np.ndarray]
    colors_by_track: dict[str, str]
    names_by_track: dict[str, str]
    mapped_by_source: dict[int, tuple[MappedManualSample, ...]]
    nucleus_xy: tuple[float, float] | None
    valid_mask: np.ndarray | None
    media_type: SampleMediaType
    selected_track_id: str = ALL_FILAMENTS_ID
    decode_failures: dict[int, str] = field(default_factory=dict)

    @property
    def track_ids(self) -> tuple[str, ...]:
        if self.display is None:
            return ()
        return self.display.available_track_ids


def map_raw_point_to_inspection(
    x_raw: float,
    y_raw: float,
    run_inputs: ManualMeasurementRunInputs,
) -> tuple[float, float]:
    """Map one saved raw point through the snapshot orientation and crop."""
    oriented_x, oriented_y = raw_point_to_oriented(
        float(x_raw),
        float(y_raw),
        raw_width=int(run_inputs.raw_width),
        raw_height=int(run_inputs.raw_height),
        state=run_inputs.orientation,
    )
    crop = run_inputs.crop
    if crop is None:
        return float(oriented_x), float(oriented_y)
    return oriented_xy_to_crop_local(oriented_x, oriented_y, crop)


def map_raw_direction_to_inspection(
    x_raw: float,
    y_raw: float,
    tangent_xy: tuple[float, float],
    run_inputs: ManualMeasurementRunInputs,
) -> tuple[float, float] | None:
    """Map a raw tangent by transforming the point and a unit step along it."""
    tx, ty = float(tangent_xy[0]), float(tangent_xy[1])
    length = float(np.hypot(tx, ty))
    if length <= 0.0:
        return None
    ux, uy = tx / length, ty / length
    x0, y0 = map_raw_point_to_inspection(x_raw, y_raw, run_inputs)
    x1, y1 = map_raw_point_to_inspection(x_raw + ux, y_raw + uy, run_inputs)
    dx, dy = x1 - x0, y1 - y0
    mapped_length = float(np.hypot(dx, dy))
    if mapped_length <= 0.0:
        return None
    return dx / mapped_length, dy / mapped_length


def inspection_nucleus_xy(
    run_inputs: ManualMeasurementRunInputs,
) -> tuple[float, float]:
    """Saved oriented nucleus, crop-local when the run used a crop."""
    x, y = run_inputs.nucleus_xy_oriented
    crop = run_inputs.crop
    if crop is None:
        return float(x), float(y)
    return oriented_xy_to_crop_local(x, y, crop)


def load_manual_metric_inspection_cache(
    root: Path,
    sample_id: str,
    *,
    media_path: Path,
    media_type: SampleMediaType,
    nucleus_pending_review: bool = False,
    decoded_frames: dict[int, np.ndarray] | None = None,
    decoded_failures: dict[int, str] | None = None,
    decoded_indices: tuple[int, ...] | None = None,
) -> ManualMetricInspectionCache:
    """Validate and bind one saved manual run. Decode each source frame once."""
    display = load_manual_filament_orientation_display(
        root,
        sample_id,
        media_path=media_path,
        nucleus_pending_review=nucleus_pending_review,
    )
    if not display.is_current or display.snapshot is None:
        reason = display.missing_reason or (
            STALE_REASON if display.freshness == FRESHNESS_STALE else MISSING_REASON
        )
        return ManualMetricInspectionCache(
            sample_id=sample_id,
            is_current=False,
            missing_reason=reason,
            snapshot=display.snapshot,
            display=display,
            run_inputs=None if display.snapshot is None else display.snapshot.run_inputs,
            source_frame_indices=(),
            frames_by_source={},
            colors_by_track={},
            names_by_track={},
            mapped_by_source={},
            nucleus_xy=None,
            valid_mask=None,
            media_type=media_type,
        )
    snapshot = display.snapshot
    run_inputs = snapshot.run_inputs
    names = current_manual_track_names(root, sample_id, snapshot)
    colors = _track_colors(root, sample_id)
    source_indices = (
        tuple(int(index) for index in decoded_indices)
        if decoded_indices is not None
        else tuple(range(int(snapshot.result.frame_start), int(snapshot.result.frame_end) + 1))
    )
    if decoded_frames is None:
        frames, failures = decode_manual_inspection_frames(
            media_path,
            run_inputs,
            media_type=media_type,
            source_indices=source_indices,
        )
    else:
        frames = {int(index): frame for index, frame in decoded_frames.items()}
        failures = dict(decoded_failures or {})
    mapped = {
        index: _map_included_samples(
            snapshot,
            source_frame_index=index,
            colors=colors,
        )
        for index in source_indices
    }
    return ManualMetricInspectionCache(
        sample_id=sample_id,
        is_current=True,
        missing_reason="",
        snapshot=snapshot,
        display=display,
        run_inputs=run_inputs,
        source_frame_indices=source_indices,
        frames_by_source=frames,
        colors_by_track=colors,
        names_by_track=names,
        mapped_by_source=mapped,
        nucleus_xy=inspection_nucleus_xy(run_inputs),
        valid_mask=run_inputs.valid_mask,
        media_type=media_type,
        decode_failures=failures,
    )


def frame_view_for_selection(
    cache: ManualMetricInspectionCache,
    *,
    source_frame_index: int,
    track_id: str = ALL_FILAMENTS_ID,
) -> ManualMetricFrameView:
    """Read one cached source frame. Does not reload the snapshot."""
    scope = "image" if cache.media_type is SampleMediaType.IMAGE else "frame"
    scope_label = manual_metric_scope_label(cache, int(source_frame_index))
    if not cache.is_current or cache.display is None or cache.snapshot is None:
        return ManualMetricFrameView(
            source_frame_index=int(source_frame_index),
            decoded=False,
            empty_reason=cache.missing_reason or MISSING_REASON,
            median_deg=None,
            accepted_count=0,
            scope_label=scope_label,
            samples=(),
        )
    decoded = int(source_frame_index) in cache.frames_by_source
    if not decoded:
        reason = cache.decode_failures.get(
            int(source_frame_index),
            MISSING_FRAME_REASON.format(index=int(source_frame_index)),
        )
        return ManualMetricFrameView(
            source_frame_index=int(source_frame_index),
            decoded=False,
            empty_reason=reason,
            median_deg=None,
            accepted_count=0,
            scope_label=scope_label,
            samples=(),
        )
    selected = str(track_id or ALL_FILAMENTS_ID)
    samples = tuple(
        sample
        for sample in cache.mapped_by_source.get(int(source_frame_index), ())
        if not selected or sample.track_id == selected
    )
    median, accepted, coverage_reason = _selection_summary(
        cache,
        source_frame_index=int(source_frame_index),
        track_id=selected,
    )
    empty_reason = ""
    if not samples:
        empty_reason = coverage_reason or NO_INCLUDED_SAMPLES_REASON.format(scope=scope)
    return ManualMetricFrameView(
        source_frame_index=int(source_frame_index),
        decoded=True,
        empty_reason=empty_reason,
        median_deg=median,
        accepted_count=accepted,
        scope_label=scope_label,
        samples=samples,
    )


def cropped_preview_from_manual_cache(
    cache: ManualMetricInspectionCache,
) -> CroppedPreviewAnalysis | None:
    """Build a frame-only preview from the cached inspection decode."""
    if not cache.is_current or not cache.source_frame_indices:
        return None
    frames: list[np.ndarray] = []
    indices: list[int] = []
    for index in cache.source_frame_indices:
        frame = cache.frames_by_source.get(int(index))
        if frame is None:
            frame = _placeholder_frame(cache)
        frames.append(frame)
        indices.append(int(index))
    if not frames:
        return None
    analysis = CroppedPreviewAnalysis(
        frames=frames,
        tracks=[],
        starting_points=[],
        downward_velocity_index_um_per_s=0.0,
        general_movement_index_um_per_s=0.0,
        num_tracks_with_valid_steps=0,
        total_valid_steps=0,
        mean_track_length_frames=0.0,
        nucleus_reference_xy_px=cache.nucleus_xy,
        analysis_run_id="" if cache.snapshot is None else cache.snapshot.run_id,
        valid_mask=cache.valid_mask,
    )
    analysis._manual_metric_source_frame_indices = tuple(indices)
    analysis._manual_metric_cache = cache
    return analysis


def decode_manual_inspection_frames(
    media_path: Path,
    run_inputs: ManualMeasurementRunInputs,
    *,
    media_type: SampleMediaType,
    source_indices: tuple[int, ...],
) -> tuple[dict[int, np.ndarray], dict[int, str]]:
    """Decode snapshot source frames once with saved orientation and crop."""
    wanted = set(int(index) for index in source_indices)
    frames: dict[int, np.ndarray] = {}
    failures: dict[int, str] = {}
    if media_type is SampleMediaType.IMAGE:
        try:
            raw = load_image(media_path)
            oriented = apply_orientation(raw, run_inputs.orientation)
            frame = (
                oriented
                if run_inputs.crop is None
                else crop_rect_roi(oriented, run_inputs.crop)
            )
        except (MediaLoadError, OSError, ValueError) as exc:
            failures[0] = str(exc) or MISSING_FRAME_REASON.format(index=0)
            return frames, failures
        if 0 in wanted:
            frames[0] = frame
        return frames, failures
    decoded = _decode_video_inspection_frames(media_path, run_inputs)
    for index, frame, reason in decoded:
        if index not in wanted:
            continue
        if frame is None:
            failures[index] = reason or MISSING_FRAME_REASON.format(index=index)
            continue
        frames[index] = frame
    for index in wanted:
        if index not in frames and index not in failures:
            failures[index] = MISSING_FRAME_REASON.format(index=index)
    return frames, failures


def manual_metric_scope_label(
    cache: ManualMetricInspectionCache,
    source_frame_index: int,
) -> str:
    """Human-facing image or 1-based source-frame label."""
    if cache.media_type is SampleMediaType.IMAGE:
        return "Image"
    total = 0
    if cache.run_inputs is not None:
        total = int(cache.run_inputs.source_frame_count)
    if total <= 0 and cache.source_frame_indices:
        total = int(cache.source_frame_indices[-1]) + 1
    display_frame = int(source_frame_index) + 1
    if total > 0:
        return f"Frame {display_frame} of {total}"
    return f"Frame {display_frame}"


def preview_slot_for_source_index(
    source_indices: tuple[int, ...] | None,
    source_frame_index: int | None,
) -> int | None:
    if source_indices is None or source_frame_index is None:
        return None
    try:
        wanted = int(source_frame_index)
    except (TypeError, ValueError):
        return None
    for slot, index in enumerate(source_indices):
        if int(index) == wanted:
            return slot
    return None


def _map_included_samples(
    snapshot: ManualMeasurementSnapshot,
    *,
    source_frame_index: int,
    colors: dict[str, str],
) -> tuple[MappedManualSample, ...]:
    mapped: list[MappedManualSample] = []
    for item in snapshot.result.filament_frames:
        if int(item.frame_index) != int(source_frame_index):
            continue
        color = colors.get(item.track_id) or "#4fc3f7"
        for sample in item.locals:
            if not sample.included:
                continue
            mapped.append(_map_sample(sample, snapshot.run_inputs, color))
    return tuple(mapped)


def _map_sample(
    sample: ManualLocalMeasurement,
    run_inputs: ManualMeasurementRunInputs,
    color: str,
) -> MappedManualSample:
    x_px, y_px = map_raw_point_to_inspection(sample.x_px, sample.y_px, run_inputs)
    tangent = None
    if sample.tangent_xy is not None:
        tangent = map_raw_direction_to_inspection(
            sample.x_px,
            sample.y_px,
            sample.tangent_xy,
            run_inputs,
        )
    return MappedManualSample(
        track_id=sample.track_id,
        sample_index=int(sample.sample_index),
        x_px=x_px,
        y_px=y_px,
        tangent_xy=tangent,
        color=color,
    )


def _selection_summary(
    cache: ManualMetricInspectionCache,
    *,
    source_frame_index: int,
    track_id: str,
) -> tuple[float | None, int, str]:
    display = cache.display
    snapshot = cache.snapshot
    if display is None or snapshot is None:
        return None, 0, cache.missing_reason
    if track_id:
        for item in display.track_frames:
            if item.track_id == track_id and item.source_frame_index == source_frame_index:
                return (
                    item.median_angle_relative_nucleus_deg,
                    int(item.valid_spatial_count),
                    item.exclusion_reason,
                )
        for row in display.coverage:
            if row.track_id == track_id and row.frame_index == source_frame_index:
                return None, 0, row.reason
        return None, 0, NO_INCLUDED_SAMPLES_REASON.format(
            scope="image" if cache.media_type is SampleMediaType.IMAGE else "frame"
        )
    for item in display.frames:
        if item.source_frame_index == source_frame_index:
            return item.pooled_median_deg, int(item.accepted_local_count), ""
    return None, 0, ""


def _track_colors(root: Path, sample_id: str) -> dict[str, str]:
    try:
        document = load_manual_tracks(root, sample_id)
    except (OSError, ManualTrackPersistenceError):
        return {}
    if document is None:
        return {}
    return {track.track_id: track.color for track in document.tracks}


def _placeholder_frame(cache: ManualMetricInspectionCache) -> np.ndarray:
    for frame in cache.frames_by_source.values():
        return np.zeros_like(frame)
    inputs = cache.run_inputs
    if inputs is None:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    if inputs.crop is not None:
        height, width = int(inputs.crop.height), int(inputs.crop.width)
    else:
        oriented = apply_orientation(
            np.zeros((int(inputs.raw_height), int(inputs.raw_width), 3), dtype=np.uint8),
            inputs.orientation,
        )
        height, width = oriented.shape[:2]
    return np.zeros((height, width, 3), dtype=np.uint8)


def _decode_video_inspection_frames(
    media_path: Path,
    run_inputs: ManualMeasurementRunInputs,
) -> list[tuple[int, np.ndarray | None, str]]:
    if run_inputs.crop is not None:
        decoded = read_indexed_cropped_frames_from_video(
            media_path,
            run_inputs.orientation,
            run_inputs.crop,
        )
        rows: list[tuple[int, np.ndarray | None, str]] = []
        for item in decoded.frames:
            rows.append(
                (
                    int(item.frame_index),
                    item.crop if item.decoded else None,
                    str(item.failure_reason or ""),
                )
            )
        return rows
    return _decode_oriented_video_frames(media_path, run_inputs.orientation)


def _decode_oriented_video_frames(
    media_path: Path,
    orientation: OrientationState,
) -> list[tuple[int, np.ndarray | None, str]]:
    path = Path(media_path)
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return []
    cap = cv2.VideoCapture(str(path))
    rows: list[tuple[int, np.ndarray | None, str]] = []
    try:
        if not cap.isOpened():
            return []
        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            try:
                oriented = apply_orientation(frame, orientation)
            except Exception as exc:
                rows.append((frame_index, None, f"Failed to orient frame: {exc}"))
                frame_index += 1
                continue
            rows.append((frame_index, oriented, ""))
            frame_index += 1
    finally:
        cap.release()
    return rows
