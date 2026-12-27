"""Media-aware Run Metrics compute dispatch (no GUI dependency).

VIDEO → tracking + Optical Flow (+ Toward Nucleus when nucleus present)
IMAGE → structural F-actin Orientation only

Does not fabricate timing or synthesize frames for images.
Video motion remains tracking + optical flow. Structural video orientation
is computed separately and persisted as a VO-2A snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.motion_index import MotionIndexParams
from actintrack_app.optical_flow_motion_index import (
    OpticalFlowResult,
    OpticalFlowSettings,
    build_optical_flow_fingerprint,
    compute_optical_flow_motion_index,
)
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.preview_workflow import (
    DECODE_STATUS_EMPTY,
    DECODE_STATUS_OPEN_FAILED,
    CroppedPreviewAnalysis,
    analyze_cropped_preview,
    load_cropped_frame_from_image,
    load_cropped_frames_from_video,
)
from actintrack_app.structural_orientation import (
    StructuralOrientationResult,
    StructuralOrientationSettings,
    compute_structural_orientation,
)
from actintrack_app.video_structural_orientation import (
    VideoStructuralOrientationResult,
    compute_video_structural_orientation_from_path,
)
from actintrack_app.video_structural_orientation_persistence import (
    VideoStructuralOrientationRunInputs,
    save_video_structural_orientation_snapshot,
)
from actintrack_app.timing_provenance import TimingMetadata, probe_video_playback_fps


@dataclass
class MetricsComputeResult:
    """Outcome of one Run Metrics dispatch for a sample."""

    status: str  # analyzed | error | unavailable
    analysis_run_id: str = ""
    media_type: SampleMediaType = SampleMediaType.VIDEO
    tracking: CroppedPreviewAnalysis | None = None
    optical_flow: OpticalFlowResult | None = None
    orientation: StructuralOrientationResult | None = None
    timing: TimingMetadata | None = None
    had_error: bool = False
    ok_any: bool = False
    error_messages: list[str] = field(default_factory=list)


def _utc_run_id() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_video_metrics(
    *,
    path: Path,
    orientation: OrientationState,
    roi: RectROI,
    params: MotionIndexParams,
    of_settings: OpticalFlowSettings,
    valid_mask: np.ndarray | None,
    nucleus_xy_px: tuple[float, float] | None,
    sample_id: str,
    cutoff_y_crop_px: float | None = None,
    timing: TimingMetadata | None = None,
) -> MetricsComputeResult:
    """Run motion pipelines for a VIDEO sample (no structural orientation).

    ``timing`` must already carry the sample acquisition interval. Container
    FPS is probed only as playback provenance when timing is omitted.
    """
    if timing is None:
        timing = TimingMetadata.from_protocol_standard(
            observed_video_fps=probe_video_playback_fps(path),
            confirmed=True,
        )
    if not timing.is_calibrated_analysis_ready:
        return MetricsComputeResult(
            status="unavailable",
            media_type=SampleMediaType.VIDEO,
            error_messages=["Valid acquisition timing is required"],
        )

    run_id = _utc_run_id()
    result = MetricsComputeResult(
        status="analyzed",
        analysis_run_id=run_id,
        media_type=SampleMediaType.VIDEO,
        timing=timing,
    )
    try:
        frames = load_cropped_frames_from_video(path, orientation, roi)
    except Exception as exc:
        result.status = "error"
        result.had_error = True
        result.error_messages.append(str(exc))
        return result

    try:
        analysis = analyze_cropped_preview(
            frames,
            params=params,
            valid_mask=valid_mask,
            nucleus_xy_px=nucleus_xy_px,
        )
        analysis.analysis_run_id = run_id
        analysis.valid_mask = (
            None if valid_mask is None else np.array(valid_mask, copy=True)
        )
        if cutoff_y_crop_px is not None:
            analysis.cutoff_y_crop_px = float(cutoff_y_crop_px)
        result.tracking = analysis
        if analysis.num_tracks_with_valid_steps == 0:
            result.had_error = True
        else:
            result.ok_any = True
    except Exception as exc:
        result.had_error = True
        result.error_messages.append(str(exc))

    roi_bounds = (int(roi.x), int(roi.y), int(roi.width), int(roi.height))
    try:
        fingerprint = build_optical_flow_fingerprint(
            sample_id=sample_id,
            roi_bounds=roi_bounds,
            settings=of_settings,
            data_identity=str(path.resolve()),
            frame_count=len(frames),
            valid_mask=valid_mask,
        )
        of_result = compute_optical_flow_motion_index(
            frames,
            of_settings,
            sample_id=sample_id,
            data_identity=str(path.resolve()),
            roi_bounds=roi_bounds,
            fingerprint=fingerprint,
            valid_mask=valid_mask,
        )
        result.optical_flow = of_result
        if of_result.has_valid_result:
            result.ok_any = True
        else:
            result.had_error = True
    except Exception as exc:
        result.had_error = True
        result.error_messages.append(str(exc))

    if result.had_error and not result.ok_any:
        result.status = "error"
    return result


# Structural video orientation uses the indexed VO-1 reader so decode coverage
# stays explicit. Motion keeps load_cropped_frames_from_video. The loaders stay
# isolated because their coverage semantics differ.
_HARD_VIDEO_STRUCTURAL_DECODE_FAILURES = frozenset(
    {
        DECODE_STATUS_OPEN_FAILED,
        DECODE_STATUS_EMPTY,
    }
)


def _video_structural_hard_decode_failure(
    result: VideoStructuralOrientationResult,
) -> bool:
    return (
        result.decoded_frame_count <= 0
        or result.terminal_decoding_status in _HARD_VIDEO_STRUCTURAL_DECODE_FAILURES
    )


def compute_and_persist_video_structural_orientation(
    *,
    root: Path,
    sample_id: str,
    run_id: str,
    run_inputs: VideoStructuralOrientationRunInputs,
) -> VideoStructuralOrientationResult:
    """Run VO-1 from ``run_inputs`` and persist only a usable snapshot.

    Compute orientation, crop, nucleus, mask, and settings come from
    ``run_inputs`` so recorded provenance cannot diverge from the actual run.
    Hard decode failures such as ``open_failed`` leave any previous good
    snapshot untouched.
    """
    result = compute_video_structural_orientation_from_path(
        Path(run_inputs.source_identity.path),
        run_inputs.orientation,
        run_inputs.effective_oriented_crop,
        sample_id=sample_id,
        nucleus_xy_px=run_inputs.nucleus_xy_px,
        valid_mask=run_inputs.valid_mask,
        settings=run_inputs.settings,
    )
    if _video_structural_hard_decode_failure(result):
        return result
    save_video_structural_orientation_snapshot(
        root,
        sample_id,
        result,
        run_id=run_id,
        run_inputs=run_inputs,
    )
    return result


def compute_image_orientation_metrics(
    *,
    path: Path,
    orientation: OrientationState,
    roi: RectROI,
    valid_mask: np.ndarray | None,
    nucleus_xy_px: tuple[float, float] | None,
    sample_id: str,
) -> MetricsComputeResult:
    """Run structural orientation for an IMAGE sample (no motion pipelines)."""
    run_id = _utc_run_id()
    result = MetricsComputeResult(
        status="analyzed",
        analysis_run_id=run_id,
        media_type=SampleMediaType.IMAGE,
    )
    if nucleus_xy_px is None:
        result.status = "unavailable"
        result.had_error = True
        result.error_messages.append("Nucleus is required for F-actin Orientation")
        return result

    try:
        frame = load_cropped_frame_from_image(path, orientation, roi)
    except Exception as exc:
        result.status = "error"
        result.had_error = True
        result.error_messages.append(str(exc))
        return result

    try:
        orientation_result = compute_structural_orientation(
            frame,
            nucleus_xy_px=nucleus_xy_px,
            valid_mask=valid_mask,
            sample_id=sample_id,
            reference_frame_index=0,
        )
        result.orientation = orientation_result
        if orientation_result.has_valid_result:
            result.ok_any = True
        else:
            result.had_error = True
    except Exception as exc:
        result.had_error = True
        result.error_messages.append(str(exc))

    if result.had_error and not result.ok_any:
        result.status = "error"
    return result


def dispatch_metrics_compute(
    *,
    media_type: SampleMediaType,
    path: Path,
    orientation: OrientationState,
    roi: RectROI,
    params: MotionIndexParams,
    of_settings: OpticalFlowSettings,
    valid_mask: np.ndarray | None,
    nucleus_xy_px: tuple[float, float] | None,
    sample_id: str,
    cutoff_y_crop_px: float | None = None,
    timing: TimingMetadata | None = None,
) -> MetricsComputeResult:
    if media_type is SampleMediaType.IMAGE:
        return compute_image_orientation_metrics(
            path=path,
            orientation=orientation,
            roi=roi,
            valid_mask=valid_mask,
            nucleus_xy_px=nucleus_xy_px,
            sample_id=sample_id,
        )
    return compute_video_metrics(
        path=path,
        orientation=orientation,
        roi=roi,
        params=params,
        of_settings=of_settings,
        valid_mask=valid_mask,
        nucleus_xy_px=nucleus_xy_px,
        sample_id=sample_id,
        cutoff_y_crop_px=cutoff_y_crop_px,
        timing=timing,
    )
