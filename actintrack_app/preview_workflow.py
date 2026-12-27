"""In-app cropped ROI preview and draft motion-index analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from actintrack_app.motion_index import (
    MotionIndexParams,
    PointTrack,
    compute_motion_indices,
    compute_nucleus_relative_summary,
    compute_track_statistics,
    compute_velocity_summary,
    point_tracks_from_video_result,
    render_track_preview_frame,
    select_starting_points,
    track_points,
)
from actintrack_app.orientation import OrientationState, RectROI, apply_orientation, crop_rect_roi
from actintrack_app.utils import VIDEO_EXTENSIONS
from actintrack_app.video_processing import MediaLoadError, load_media_frame


@dataclass
class CroppedPreviewAnalysis:
    frames: list[np.ndarray]
    tracks: list[PointTrack]
    starting_points: list[tuple[float, float]]
    downward_velocity_index_um_per_s: float
    general_movement_index_um_per_s: float
    num_tracks_with_valid_steps: int
    total_valid_steps: int
    mean_track_length_frames: float
    time_weighted_mean_speed_um_per_s: float = 0.0
    signed_vertical_velocity_um_per_s: float = 0.0
    downward_velocity_contribution_um_per_s: float = 0.0
    tracking_warning: str = ""
    params: MotionIndexParams | None = None
    nucleus_reference_xy_px: tuple[float, float] | None = None
    mean_step_toward_nucleus_velocity_um_per_s: float | None = None
    toward_nucleus_velocity_um_per_s: float | None = None
    toward_nucleus_motion_contribution_um_per_s: float | None = None
    analysis_run_id: str = ""
    cutoff_y_crop_px: float | None = None
    valid_mask: np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def num_tracks_started(self) -> int:
        return len(self.tracks)


@dataclass
class MetricAnalysisInspectionSession:
    """Inspection-only binding of Metric Analysis to one persisted run."""

    sample_id: str
    run_id: str
    analysis: CroppedPreviewAnalysis
    nucleus_xy_crop: tuple[float, float] | None
    cutoff_y_crop: float | None
    valid_mask: np.ndarray | None
    orientation_run_id: str | None = None
    view_bounds: tuple[int, int, int, int] | None = None
    preview_source_frame_indices: tuple[int, ...] | None = None
    video_structural_snapshot: object | None = field(
        default=None, compare=False, repr=False
    )
    video_structural_outcomes_by_frame: dict | None = field(
        default=None, compare=False, repr=False
    )
    manual_metric_cache: object | None = field(
        default=None, compare=False, repr=False
    )


def load_cropped_frames_from_video(
    video_path: Path,
    orientation: OrientationState,
    roi_oriented: RectROI,
) -> list[np.ndarray]:
    """Load all frames from a video, orient, and crop to the ROI."""
    path = Path(video_path)
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise MediaLoadError(
            "Only AVI and MP4 data files are supported for video motion analysis."
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise MediaLoadError(f"Cannot open data file: {path}")

    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            oriented = apply_orientation(frame, orientation)
            cropped = crop_rect_roi(oriented, roi_oriented)
            frames.append(cropped)
    finally:
        cap.release()

    if len(frames) < 2:
        raise MediaLoadError(
            "Data file must contain at least 2 readable frames for preview."
        )
    return frames


DECODE_STATUS_COMPLETE = "complete"
DECODE_STATUS_TRUNCATED = "truncated"
DECODE_STATUS_COUNT_MISMATCH = "count_mismatch"
DECODE_STATUS_UNKNOWN_COVERAGE = "unknown_coverage"
DECODE_STATUS_EMPTY = "empty"
DECODE_STATUS_OPEN_FAILED = "open_failed"
DECODE_STATUS_DECODE_ERROR = "decode_error"
DECODE_STATUS_CROP_GEOMETRY_REJECTED = "crop_geometry_rejected"


@dataclass(frozen=True)
class IndexedDecodedCrop:
    """One sequentially decoded crop, identified by its original frame index."""

    frame_index: int
    crop: np.ndarray | None
    decoded: bool
    failure_reason: str = ""


@dataclass(frozen=True)
class SequentialIndexedCropDecodeResult:
    """Terminal diagnostics for sequential indexed crop decoding."""

    frames: tuple[IndexedDecodedCrop, ...]
    reported_frame_count: int | None
    decoded_frame_count: int
    terminal_status: str
    terminal_reason: str = ""
    crop_roi: RectROI | None = None


class CropGeometryError(ValueError):
    """Raised when RectROI.clamp would change the measurement crop."""


def reported_frame_count_from_capture(cap: Any) -> int | None:
    """Return a positive decoder-reported count, otherwise unknown."""
    try:
        raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        numeric = float(raw_count)
    except (TypeError, ValueError, OverflowError, cv2.error):
        return None
    if not math.isfinite(numeric):
        return None
    try:
        count = int(numeric)
    except (TypeError, ValueError, OverflowError):
        return None
    if count > 0:
        return count
    return None


def validate_effective_crop_geometry(
    roi: RectROI,
    *,
    frame_width: int,
    frame_height: int,
) -> RectROI:
    """Reject crops whose origin or size would change under RectROI.clamp.

    ``crop_rect_roi`` clamps silently. ``RectROI.clamp`` can move the origin
    without changing width/height, which would shift crop-local coordinates.
    """
    requested = RectROI(int(roi.x), int(roi.y), int(roi.width), int(roi.height))
    if requested.width <= 0 or requested.height <= 0:
        raise CropGeometryError(
            "Crop width and height must be positive; "
            f"got {requested.width}x{requested.height}."
        )
    if requested.x < 0 or requested.y < 0:
        raise CropGeometryError(
            "Crop origin is outside the oriented frame: "
            f"({requested.x}, {requested.y})."
        )
    clamped = requested.clamp(int(frame_width), int(frame_height))
    if (
        clamped.x != requested.x
        or clamped.y != requested.y
        or clamped.width != requested.width
        or clamped.height != requested.height
    ):
        raise CropGeometryError(
            "Crop geometry would change under clamp: "
            f"requested ({requested.x}, {requested.y}, "
            f"{requested.width}, {requested.height}) on "
            f"{int(frame_width)}x{int(frame_height)} frame, "
            f"effective ({clamped.x}, {clamped.y}, "
            f"{clamped.width}, {clamped.height})."
        )
    return requested


def _frame_is_decodable(frame: Any) -> bool:
    if frame is None:
        return False
    try:
        array = np.asarray(frame)
    except (TypeError, ValueError):
        return False
    if array.size == 0 or array.ndim not in (2, 3):
        return False
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        return False
    if array.ndim == 2:
        return True
    return int(array.shape[2]) == 3


def _terminal_status_for_counts(
    *,
    reported_frame_count: int | None,
    decoded_frame_count: int,
    presented_frame_count: int,
    stopped_early_error: bool,
) -> tuple[str, str]:
    if stopped_early_error:
        return (
            DECODE_STATUS_DECODE_ERROR,
            "Decoder failed before a complete sequential read.",
        )
    if presented_frame_count == 0:
        return DECODE_STATUS_EMPTY, "Video contained no decoded frames."
    if reported_frame_count is None:
        return (
            DECODE_STATUS_UNKNOWN_COVERAGE,
            "Reported frame count is unknown; coverage cannot be confirmed.",
        )
    if decoded_frame_count == reported_frame_count and presented_frame_count == (
        reported_frame_count
    ):
        return DECODE_STATUS_COMPLETE, ""
    if presented_frame_count < reported_frame_count:
        return (
            DECODE_STATUS_TRUNCATED,
            "Decoded fewer frames than the reported frame count.",
        )
    return (
        DECODE_STATUS_COUNT_MISMATCH,
        "Decoded frame coverage does not match the reported frame count.",
    )


def read_indexed_cropped_frames_from_video(
    video_path: Path,
    orientation: OrientationState,
    roi_oriented: RectROI,
) -> SequentialIndexedCropDecodeResult:
    """Sequentially decode, orient, and crop frames with stable indices.

    This reader is for structural video orientation. It does not replace
    ``load_cropped_frames_from_video`` and does not query playback FPS or
    acquisition timing.
    """
    path = Path(video_path)
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return SequentialIndexedCropDecodeResult(
            frames=(),
            reported_frame_count=None,
            decoded_frame_count=0,
            terminal_status=DECODE_STATUS_OPEN_FAILED,
            terminal_reason=(
                "Only AVI and MP4 data files are supported for video "
                "structural orientation."
            ),
            crop_roi=roi_oriented,
        )

    cap = cv2.VideoCapture(str(path))
    indexed: list[IndexedDecodedCrop] = []
    reported: int | None = None
    decoded_count = 0
    presented_count = 0
    stopped_early_error = False
    terminal_status = DECODE_STATUS_DECODE_ERROR
    terminal_reason = ""
    try:
        if not cap.isOpened():
            return SequentialIndexedCropDecodeResult(
                frames=(),
                reported_frame_count=None,
                decoded_frame_count=0,
                terminal_status=DECODE_STATUS_OPEN_FAILED,
                terminal_reason=f"Cannot open data file: {path}",
                crop_roi=roi_oriented,
            )

        reported = reported_frame_count_from_capture(cap)
        frame_index = 0
        while True:
            try:
                ok, frame = cap.read()
            except cv2.error as exc:
                stopped_early_error = True
                terminal_reason = f"Decoder error at frame {frame_index}: {exc}"
                break
            if not ok or frame is None:
                break

            presented_count += 1
            if not _frame_is_decodable(frame):
                indexed.append(
                    IndexedDecodedCrop(
                        frame_index=frame_index,
                        crop=None,
                        decoded=False,
                        failure_reason="Decoded frame is empty or malformed.",
                    )
                )
                frame_index += 1
                continue

            try:
                oriented = apply_orientation(frame, orientation)
                validated_roi = validate_effective_crop_geometry(
                    roi_oriented,
                    frame_width=int(oriented.shape[1]),
                    frame_height=int(oriented.shape[0]),
                )
                cropped = crop_rect_roi(oriented, validated_roi)
            except CropGeometryError as exc:
                return SequentialIndexedCropDecodeResult(
                    frames=tuple(indexed),
                    reported_frame_count=reported,
                    decoded_frame_count=decoded_count,
                    terminal_status=DECODE_STATUS_CROP_GEOMETRY_REJECTED,
                    terminal_reason=str(exc),
                    crop_roi=roi_oriented,
                )
            except Exception as exc:
                indexed.append(
                    IndexedDecodedCrop(
                        frame_index=frame_index,
                        crop=None,
                        decoded=False,
                        failure_reason=f"Failed to orient or crop frame: {exc}",
                    )
                )
                frame_index += 1
                continue

            indexed.append(
                IndexedDecodedCrop(
                    frame_index=frame_index,
                    crop=cropped,
                    decoded=True,
                )
            )
            decoded_count += 1
            frame_index += 1

        terminal_status, count_reason = _terminal_status_for_counts(
            reported_frame_count=reported,
            decoded_frame_count=decoded_count,
            presented_frame_count=presented_count,
            stopped_early_error=stopped_early_error,
        )
        if not terminal_reason:
            terminal_reason = count_reason
        return SequentialIndexedCropDecodeResult(
            frames=tuple(indexed),
            reported_frame_count=reported,
            decoded_frame_count=decoded_count,
            terminal_status=terminal_status,
            terminal_reason=terminal_reason,
            crop_roi=roi_oriented,
        )
    finally:
        cap.release()


def load_cropped_frame_from_image(
    image_path: Path,
    orientation: OrientationState,
    roi_oriented: RectROI,
) -> np.ndarray:
    """Load one static image, orient, and crop to the ROI (IMAGE media)."""
    from actintrack_app.media_capabilities import classify_media_path, SampleMediaType
    from actintrack_app.video_processing import load_image

    path = Path(image_path)
    if classify_media_path(path) is not SampleMediaType.IMAGE:
        raise MediaLoadError(
            "Only JPG/JPEG/TIF/TIFF images are supported for static orientation."
        )
    frame = load_image(path)
    oriented = apply_orientation(frame, orientation)
    return crop_rect_roi(oriented, roi_oriented)


def analyze_cropped_preview(
    frames: list[np.ndarray],
    *,
    params: MotionIndexParams | None = None,
    valid_mask: np.ndarray | None = None,
    nucleus_xy_px: tuple[float, float] | None = None,
) -> CroppedPreviewAnalysis:
    """Run draft motion-index tracking on in-memory cropped frames."""
    params = params or MotionIndexParams()
    if len(frames) < 2:
        raise ValueError("Need at least 2 cropped frames for tracking preview.")

    warning = ""
    try:
        starting_points = select_starting_points(
            frames[0], params, valid_mask=valid_mask
        )
    except ValueError as exc:
        return CroppedPreviewAnalysis(
            frames=frames,
            tracks=[],
            starting_points=[],
            downward_velocity_index_um_per_s=0.0,
            general_movement_index_um_per_s=0.0,
            num_tracks_with_valid_steps=0,
            total_valid_steps=0,
            mean_track_length_frames=0.0,
            tracking_warning=str(exc),
            params=params,
        )

    if not starting_points:
        return CroppedPreviewAnalysis(
            frames=frames,
            tracks=[],
            starting_points=[],
            downward_velocity_index_um_per_s=0.0,
            general_movement_index_um_per_s=0.0,
            num_tracks_with_valid_steps=0,
            total_valid_steps=0,
            mean_track_length_frames=0.0,
            tracking_warning="No starting points inside the scientific validity domain.",
            params=params,
        )

    if len(starting_points) < params.num_starting_points:
        warning = (
            f"Only {len(starting_points)} starting point(s) found "
            f"(requested {params.num_starting_points})."
        )

    try:
        tracks = track_points(
            frames, starting_points, params, valid_mask=valid_mask
        )
    except ValueError as exc:
        return CroppedPreviewAnalysis(
            frames=frames,
            tracks=[],
            starting_points=starting_points,
            downward_velocity_index_um_per_s=0.0,
            general_movement_index_um_per_s=0.0,
            num_tracks_with_valid_steps=0,
            total_valid_steps=0,
            mean_track_length_frames=0.0,
            tracking_warning=str(exc),
            params=params,
        )

    valid_tracks, total_steps, mean_len = compute_track_statistics(tracks)
    if valid_tracks == 0:
        return CroppedPreviewAnalysis(
            frames=frames,
            tracks=tracks,
            starting_points=starting_points,
            downward_velocity_index_um_per_s=0.0,
            general_movement_index_um_per_s=0.0,
            num_tracks_with_valid_steps=0,
            total_valid_steps=0,
            mean_track_length_frames=0.0,
            tracking_warning=(
                warning or "Tracking failed or too few points survived. "
                "Adjust ROI or tracking settings."
            ),
            params=params,
        )

    downward, general, _ = compute_motion_indices(tracks, params)
    velocity_summary = compute_velocity_summary(tracks, params)
    nucleus_summary = (
        compute_nucleus_relative_summary(tracks, params, nucleus_xy_px)
        if nucleus_xy_px is not None
        else None
    )
    return CroppedPreviewAnalysis(
        frames=frames,
        tracks=tracks,
        starting_points=starting_points,
        downward_velocity_index_um_per_s=downward,
        general_movement_index_um_per_s=general,
        num_tracks_with_valid_steps=valid_tracks,
        total_valid_steps=total_steps,
        mean_track_length_frames=mean_len,
        time_weighted_mean_speed_um_per_s=(
            velocity_summary.time_weighted_mean_speed_um_per_s
        ),
        signed_vertical_velocity_um_per_s=(
            velocity_summary.signed_vertical_velocity_um_per_s
        ),
        downward_velocity_contribution_um_per_s=(
            velocity_summary.downward_velocity_contribution_um_per_s
        ),
        tracking_warning=warning,
        params=params,
        nucleus_reference_xy_px=nucleus_xy_px,
        mean_step_toward_nucleus_velocity_um_per_s=(
            nucleus_summary.mean_step_toward_velocity_um_per_s
            if nucleus_summary is not None
            else None
        ),
        toward_nucleus_velocity_um_per_s=(
            nucleus_summary.time_weighted_toward_velocity_um_per_s
            if nucleus_summary is not None
            else None
        ),
        toward_nucleus_motion_contribution_um_per_s=(
            nucleus_summary.toward_motion_contribution_um_per_s
            if nucleus_summary is not None
            else None
        ),
    )


def cropped_preview_analysis_from_draft(
    frames: list[np.ndarray],
    draft: dict[str, Any],
) -> CroppedPreviewAnalysis:
    """Build a display-only cropped preview from persisted draft metrics."""
    params_data = draft.get("parameters")
    params: MotionIndexParams | None = None
    if isinstance(params_data, dict):
        try:
            params = MotionIndexParams(**params_data)
        except (TypeError, ValueError):
            params = None
    tracks = point_tracks_from_video_result(draft)
    starting_points = [
        (float(track.points[0].x), float(track.points[0].y))
        for track in tracks
        if track.points
    ]
    general = float(
        draft.get(
            "general_movement_index_um_per_s",
            draft.get("absolute_velocity_index_um_per_s", 0.0),
        )
        or 0.0
    )
    nucleus_payload = draft.get("nucleus_reference")
    nucleus_xy_px: tuple[float, float] | None = None
    if isinstance(nucleus_payload, dict):
        try:
            nucleus_xy_px = (
                float(nucleus_payload["x_px"]),
                float(nucleus_payload["y_px"]),
            )
        except (KeyError, TypeError, ValueError):
            nucleus_xy_px = None
    cutoff_y_crop_px: float | None = None
    cutoff_payload = draft.get("cutoff_boundary")
    if isinstance(cutoff_payload, dict) and cutoff_payload.get("y_px") is not None:
        try:
            cutoff_y_crop_px = float(cutoff_payload["y_px"])
        except (TypeError, ValueError):
            cutoff_y_crop_px = None
    run_id = str(
        draft.get("analysis_run_id") or draft.get("analysis_timestamp_utc") or ""
    )
    return CroppedPreviewAnalysis(
        frames=frames,
        tracks=tracks,
        starting_points=starting_points,
        downward_velocity_index_um_per_s=float(
            draft.get("downward_velocity_index_um_per_s", 0.0) or 0.0
        ),
        general_movement_index_um_per_s=general,
        num_tracks_with_valid_steps=int(
            draft.get("num_tracks_with_valid_steps", 0) or 0
        ),
        total_valid_steps=int(draft.get("total_valid_steps", 0) or 0),
        mean_track_length_frames=(
            float(np.mean([len(track.points) for track in tracks]))
            if tracks
            else 0.0
        ),
        time_weighted_mean_speed_um_per_s=float(
            draft.get("time_weighted_mean_speed_um_per_s", 0.0) or 0.0
        ),
        signed_vertical_velocity_um_per_s=float(
            draft.get("signed_vertical_velocity_um_per_s", 0.0) or 0.0
        ),
        downward_velocity_contribution_um_per_s=float(
            draft.get("downward_velocity_contribution_um_per_s", 0.0) or 0.0
        ),
        tracking_warning=str(draft.get("tracking_warning", "") or ""),
        params=params,
        nucleus_reference_xy_px=nucleus_xy_px,
        mean_step_toward_nucleus_velocity_um_per_s=(
            float(draft["mean_step_toward_nucleus_velocity_um_per_s"])
            if draft.get("mean_step_toward_nucleus_velocity_um_per_s") is not None
            else None
        ),
        toward_nucleus_velocity_um_per_s=(
            float(draft["toward_nucleus_velocity_um_per_s"])
            if draft.get("toward_nucleus_velocity_um_per_s") is not None
            else None
        ),
        toward_nucleus_motion_contribution_um_per_s=(
            float(draft["toward_nucleus_motion_contribution_um_per_s"])
            if draft.get("toward_nucleus_motion_contribution_um_per_s") is not None
            else None
        ),
        analysis_run_id=run_id,
        cutoff_y_crop_px=cutoff_y_crop_px,
    )


def cropped_preview_analysis_from_orientation_image(
    frame: np.ndarray,
    orientation_draft: dict[str, Any],
) -> CroppedPreviewAnalysis:
    """Build a one-frame Metric Analysis preview from a persisted image orientation run.

    Display only. Does not recompute angles.
    """
    nucleus_xy_px: tuple[float, float] | None = None
    nucleus_payload = orientation_draft.get("nucleus_reference")
    if isinstance(nucleus_payload, dict):
        try:
            nucleus_xy_px = (
                float(nucleus_payload["x_px"]),
                float(nucleus_payload["y_px"]),
            )
        except (KeyError, TypeError, ValueError):
            nucleus_xy_px = None
    run_id = str(
        orientation_draft.get("analysis_run_id")
        or orientation_draft.get("analysis_timestamp_utc")
        or ""
    )
    return CroppedPreviewAnalysis(
        frames=[frame],
        tracks=[],
        starting_points=[],
        downward_velocity_index_um_per_s=0.0,
        general_movement_index_um_per_s=0.0,
        num_tracks_with_valid_steps=0,
        total_valid_steps=0,
        mean_track_length_frames=0.0,
        nucleus_reference_xy_px=nucleus_xy_px,
        analysis_run_id=run_id,
    )


def cropped_preview_analysis_from_video_structural_snapshot(
    frames: list[np.ndarray],
    snapshot,
) -> CroppedPreviewAnalysis:
    """Build a Metric Analysis preview from a saved video structural run.

    Display only. Does not recompute angles. Nucleus comes from that run.
    """
    nucleus_xy_px = None
    run_inputs = getattr(snapshot, "run_inputs", None)
    if run_inputs is not None:
        nucleus_xy_px = getattr(run_inputs, "nucleus_xy_px", None)
    return CroppedPreviewAnalysis(
        frames=frames,
        tracks=[],
        starting_points=[],
        downward_velocity_index_um_per_s=0.0,
        general_movement_index_um_per_s=0.0,
        num_tracks_with_valid_steps=0,
        total_valid_steps=0,
        mean_track_length_frames=0.0,
        nucleus_reference_xy_px=nucleus_xy_px,
        analysis_run_id=str(getattr(snapshot, "run_id", "") or ""),
        valid_mask=getattr(run_inputs, "valid_mask", None) if run_inputs is not None else None,
    )


def cropped_preview_analysis_from_frames(
    frames: list[np.ndarray],
) -> CroppedPreviewAnalysis:
    """Build a frame-only cropped preview when only optical-flow drafts exist."""
    return CroppedPreviewAnalysis(
        frames=frames,
        tracks=[],
        starting_points=[],
        downward_velocity_index_um_per_s=0.0,
        general_movement_index_um_per_s=0.0,
        num_tracks_with_valid_steps=0,
        total_valid_steps=0,
        mean_track_length_frames=0.0,
    )


def render_cropped_tracking_frame(
    analysis: CroppedPreviewAnalysis,
    frame_index: int,
) -> np.ndarray:
    """Return one cropped ROI frame with optional tracking overlay."""
    index = max(0, min(frame_index, len(analysis.frames) - 1))
    frame = analysis.frames[index]
    if not analysis.tracks:
        return frame.copy()
    return render_track_preview_frame(frame, analysis.tracks, index)


def draw_metric_analysis_guides(
    frame: np.ndarray,
    *,
    nucleus_xy: tuple[float, float] | None = None,
    cutoff_y: float | None = None,
    valid_mask: np.ndarray | None = None,
    draw_nucleus: bool = True,
    draw_domain_contour: bool = True,
) -> np.ndarray:
    """Bake crop-local inspection guides into a Metric Analysis frame.

    Display-only. Does not alter persisted coordinates or metric values.
    """
    if frame.ndim == 2:
        output = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        output = np.array(frame, copy=True)
    height, width = output.shape[:2]
    if (
        draw_domain_contour
        and valid_mask is not None
        and tuple(valid_mask.shape[:2]) == (height, width)
    ):
        contours, _ = cv2.findContours(
            np.asarray(valid_mask, dtype=np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            cv2.drawContours(output, contours, -1, (220, 200, 60), 1)
    if cutoff_y is not None:
        y = int(round(float(cutoff_y)))
        if 0 <= y < height:
            cv2.line(output, (0, y), (width - 1, y), (70, 150, 230), 2, cv2.LINE_AA)
    if draw_nucleus and nucleus_xy is not None:
        nx, ny = (int(round(value)) for value in nucleus_xy)
        if 0 <= nx < width and 0 <= ny < height:
            cv2.drawMarker(
                output,
                (nx, ny),
                (255, 90, 160),
                cv2.MARKER_CROSS,
                12,
                2,
                cv2.LINE_AA,
            )
            cv2.circle(output, (nx, ny), 5, (255, 90, 160), 1, cv2.LINE_AA)
    return output


def is_supported_video_path(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def probe_video_frame_count(path: Path) -> int:
    _, _, total = load_media_frame(path, 0)
    return max(1, total)
