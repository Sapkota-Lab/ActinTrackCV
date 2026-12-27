"""Explicit manual-measurement runs from saved annotations and traces.

Converts the confirmed oriented nucleus to raw space and, when restricted,
tests original raw sample locations against the oriented region/cutoff mask.
Does not run on edits or preview.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from actintrack_app.annotation_schema import annotation_from_legacy
from actintrack_app.manual_filament_geometry import (
    REASON_MASK_CENTER_OUTSIDE,
    REASON_MASKED,
    nearest_pixel_center,
)
from actintrack_app.manual_measurement_settings import (
    REASON_CALIBRATION,
    REASON_NUCLEUS,
    REASON_NUCLEUS_REVIEW,
    REASON_REGION,
    REASON_SPACING,
    REASON_SPACING_UNIT,
    REASON_TRACKS,
    SPACING_UNIT_PX,
    SPACING_UNIT_UM,
    ManualMeasurementSettings,
    ManualMeasurementSettingsError,
    load_manual_measurement_settings,
    resolved_restrict_to_analysis_region,
)
from actintrack_app.manual_measurements import (
    REASON_NO_VALID_SAMPLES,
    ManualFilamentFrameResult,
    ManualVideoMeasurementResult,
    measure_manual_video,
    summarize_manual_measurements,
)
from actintrack_app.manual_track_persistence import (
    ManualTrackDraftCorruptError,
    ManualTrackPersistenceError,
    load_manual_tracks,
)
from actintrack_app.manual_tracks import STATUS_CONFIRMED, ManualTrackDocument
from actintrack_app.metadata import get_sample_annotation
from actintrack_app.orientation import (
    OrientationState,
    RectROI,
    oriented_point_to_raw,
    raw_point_to_oriented,
)
from actintrack_app.scientific_annotations import (
    ScientificAnnotationError,
    cell_region_from_annotation,
    cutoff_boundary_from_annotation,
    nucleus_reference_from_annotation,
    valid_mask_crop_local,
)
from actintrack_app.scientific_calibration import (
    ANNOTATION_FIELD_SCIENTIFIC_CALIBRATION,
    SampleScientificCalibration,
)
from actintrack_app.sample_load_reads import cached_transition_value, file_identity
from actintrack_app.schema_compat import (
    manual_measurement_settings_path,
    manual_tracks_path,
)
from actintrack_app.utils import CROP_METADATA_JSON, IMAGE_EXTENSIONS, METADATA_DIR
from actintrack_app.video_processing import MediaLoadError, load_image
from actintrack_app.workflow_state import nucleus_requires_alignment_review


class ManualMeasurementRunError(ValueError):
    """Raised when a manual measurement run cannot start or finish."""


@dataclass(frozen=True)
class ManualMeasurementRunInputs:
    sample_id: str
    source_path: str
    source_filename: str
    source_frame_count: int
    raw_width: int
    raw_height: int
    orientation: OrientationState
    nucleus_xy_oriented: tuple[float, float]
    nucleus_xy_raw: tuple[float, float]
    spacing_value: float
    spacing_unit: str
    microns_per_pixel: float | None
    restrict_to_analysis_region: bool
    crop: RectROI | None
    geometry_fingerprint: tuple
    valid_mask: np.ndarray | None


@dataclass(frozen=True)
class ManualMeasurementSetup:
    eligible: bool
    reason: str | None
    settings: ManualMeasurementSettings
    region_valid: bool
    restrict_to_analysis_region: bool


def evaluate_manual_measurement_setup(
    root: Path,
    sample_id: str,
    *,
    document: ManualTrackDocument | None = None,
    nucleus_pending_review: bool = False,
) -> ManualMeasurementSetup:
    try:
        settings = load_manual_measurement_settings(root, sample_id)
        annotation = get_sample_annotation(root, sample_id) or {}
        if not isinstance(annotation, dict):
            annotation = {}
        region_valid = _analysis_region_valid(annotation)
        restrict = resolved_restrict_to_analysis_region(settings, region_valid=region_valid)
        tracks = document if document is not None else load_manual_tracks(root, sample_id)
    except (
        ManualMeasurementSettingsError,
        ManualTrackDraftCorruptError,
        ManualTrackPersistenceError,
        ScientificAnnotationError,
        OSError,
        TypeError,
        ValueError,
        KeyError,
    ) as exc:
        return ManualMeasurementSetup(
            False,
            str(exc) or "Manual measurement metadata is unreadable.",
            ManualMeasurementSettings(),
            False,
            False,
        )
    if tracks is None or not _has_confirmed_geometry(tracks):
        return ManualMeasurementSetup(False, REASON_TRACKS, settings, region_valid, restrict)
    if not settings.has_explicit_spacing:
        reason = REASON_SPACING if settings.spacing_value is None else REASON_SPACING_UNIT
        if settings.spacing_value is not None and settings.spacing_unit is None:
            reason = REASON_SPACING_UNIT
        return ManualMeasurementSetup(False, reason, settings, region_valid, restrict)
    if settings.spacing_unit == SPACING_UNIT_UM:
        if _explicit_microns_per_pixel(annotation) is None:
            return ManualMeasurementSetup(
                False, REASON_CALIBRATION, settings, region_valid, restrict
            )
    try:
        nucleus = nucleus_reference_from_annotation(annotation)
        cutoff = cutoff_boundary_from_annotation(annotation)
    except (ScientificAnnotationError, TypeError, ValueError, KeyError):
        return ManualMeasurementSetup(
            False, "Manual measurement metadata is unreadable.", settings, region_valid, restrict
        )
    if nucleus is None:
        return ManualMeasurementSetup(False, REASON_NUCLEUS, settings, region_valid, restrict)
    annotation_pending = (
        str(annotation.get("review_status", "")).strip().lower() == "pending"
        or bool(annotation.get("requires_review"))
    )
    if (
        nucleus_pending_review
        or annotation_pending
        or nucleus_requires_alignment_review(nucleus, cutoff)
    ):
        return ManualMeasurementSetup(
            False, REASON_NUCLEUS_REVIEW, settings, region_valid, restrict
        )
    if restrict and not region_valid:
        return ManualMeasurementSetup(False, REASON_REGION, settings, region_valid, restrict)
    return ManualMeasurementSetup(True, None, settings, region_valid, restrict)


def build_manual_measurement_run_inputs(
    root: Path,
    sample_id: str,
    *,
    source_path: Path,
    source_frame_count: int,
    raw_width: int,
    raw_height: int,
    nucleus_pending_review: bool = False,
) -> ManualMeasurementRunInputs:
    setup = evaluate_manual_measurement_setup(
        root,
        sample_id,
        nucleus_pending_review=nucleus_pending_review,
    )
    if not setup.eligible:
        raise ManualMeasurementRunError(setup.reason or "Manual measurement setup is incomplete.")
    document = load_manual_tracks(root, sample_id)
    if document is None:
        raise ManualMeasurementRunError(REASON_TRACKS)
    annotation = get_sample_annotation(root, sample_id) or {}
    try:
        orientation, crop = annotation_from_legacy(annotation) if annotation else (
            OrientationState(),
            None,
        )
        nucleus = nucleus_reference_from_annotation(annotation)
    except (ScientificAnnotationError, TypeError, ValueError, KeyError) as exc:
        raise ManualMeasurementRunError("Manual measurement metadata is unreadable.") from exc
    if nucleus is None:
        raise ManualMeasurementRunError(REASON_NUCLEUS)
    nucleus_raw = oriented_point_to_raw(
        nucleus.x,
        nucleus.y,
        raw_width=raw_width,
        raw_height=raw_height,
        state=orientation,
    )
    settings = setup.settings
    microns = None
    if settings.spacing_unit == SPACING_UNIT_UM:
        microns = _explicit_microns_per_pixel(annotation)
        if microns is None:
            raise ManualMeasurementRunError(REASON_CALIBRATION)
    mask = None
    if setup.restrict_to_analysis_region:
        if crop is None:
            raise ManualMeasurementRunError(REASON_REGION)
        mask = crop_mask_from_analysis_region(crop=crop, annotation=annotation)
    resolved = Path(source_path).resolve()
    return ManualMeasurementRunInputs(
        sample_id=str(sample_id),
        source_path=str(resolved),
        source_filename=resolved.name,
        source_frame_count=int(source_frame_count),
        raw_width=int(raw_width),
        raw_height=int(raw_height),
        orientation=orientation,
        nucleus_xy_oriented=(float(nucleus.x), float(nucleus.y)),
        nucleus_xy_raw=(float(nucleus_raw[0]), float(nucleus_raw[1])),
        spacing_value=float(settings.spacing_value),
        spacing_unit=str(settings.spacing_unit),
        microns_per_pixel=microns,
        restrict_to_analysis_region=bool(setup.restrict_to_analysis_region),
        crop=crop,
        geometry_fingerprint=manual_geometry_fingerprint(document),
        valid_mask=mask,
    )


def compute_and_persist_manual_measurements(
    *,
    root: Path,
    sample_id: str,
    run_id: str,
    run_inputs: ManualMeasurementRunInputs,
) -> ManualVideoMeasurementResult:
    from actintrack_app.manual_measurement_persistence import (
        save_manual_measurement_snapshot,
    )

    document = load_manual_tracks(root, sample_id)
    if document is None:
        raise ManualMeasurementRunError(REASON_TRACKS)
    result = measure_manual_sample(document, run_inputs)
    save_manual_measurement_snapshot(
        root,
        sample_id,
        result,
        run_id=run_id,
        run_inputs=run_inputs,
    )
    return result


def measure_manual_sample(
    document: ManualTrackDocument,
    run_inputs: ManualMeasurementRunInputs,
) -> ManualVideoMeasurementResult:
    kwargs: dict = {
        "source_frame_count": run_inputs.source_frame_count,
        "nucleus_xy_raw": run_inputs.nucleus_xy_raw,
        "valid_mask": None,
    }
    if run_inputs.spacing_unit == SPACING_UNIT_PX:
        kwargs["spacing_px"] = run_inputs.spacing_value
    elif run_inputs.spacing_unit == SPACING_UNIT_UM:
        kwargs["spacing_um"] = run_inputs.spacing_value
        kwargs["microns_per_pixel"] = run_inputs.microns_per_pixel
    else:
        raise ManualMeasurementRunError(REASON_SPACING_UNIT)
    result = measure_manual_video(document, **kwargs)
    if run_inputs.valid_mask is None:
        return result
    if run_inputs.crop is None:
        raise ManualMeasurementRunError(REASON_REGION)
    return apply_oriented_crop_mask(result, run_inputs)


def crop_mask_from_analysis_region(*, crop: RectROI, annotation: dict) -> np.ndarray:
    """Keep the oriented crop-local scientific mask. Do not rebuild a raw mask."""
    return valid_mask_crop_local(
        crop,
        cell_region=cell_region_from_annotation(annotation),
        cutoff=cutoff_boundary_from_annotation(annotation),
    )


def sample_in_oriented_crop_mask(
    x_raw: float,
    y_raw: float,
    *,
    raw_width: int,
    raw_height: int,
    orientation: OrientationState,
    crop: RectROI,
    crop_mask: np.ndarray,
) -> tuple[bool, str]:
    """Test one exact raw sample after a single oriented nearest-pixel lookup."""
    oriented_x, oriented_y = raw_point_to_oriented(
        float(x_raw),
        float(y_raw),
        raw_width=raw_width,
        raw_height=raw_height,
        state=orientation,
    )
    local_x = float(oriented_x) - float(crop.x)
    local_y = float(oriented_y) - float(crop.y)
    ix = nearest_pixel_center(local_x)
    iy = nearest_pixel_center(local_y)
    height, width = crop_mask.shape
    if ix < 0 or iy < 0 or ix >= width or iy >= height:
        return False, REASON_MASK_CENTER_OUTSIDE
    if not bool(crop_mask[iy, ix]):
        return False, REASON_MASKED
    return True, ""


def apply_oriented_crop_mask(
    result: ManualVideoMeasurementResult,
    run_inputs: ManualMeasurementRunInputs,
) -> ManualVideoMeasurementResult:
    """Re-evaluate VO-3 samples against the crop mask without changing VO-3 math."""
    crop = run_inputs.crop
    crop_mask = run_inputs.valid_mask
    if crop is None or crop_mask is None:
        return result
    rewritten: list[ManualFilamentFrameResult] = []
    for item in result.filament_frames:
        locals_ = []
        accepted: list[float] = []
        for sample in item.locals:
            allowed, reason = sample_in_oriented_crop_mask(
                sample.x_px,
                sample.y_px,
                raw_width=run_inputs.raw_width,
                raw_height=run_inputs.raw_height,
                orientation=run_inputs.orientation,
                crop=crop,
                crop_mask=crop_mask,
            )
            if not allowed:
                locals_.append(
                    replace(
                        sample,
                        included=False,
                        exclusion_reason=reason,
                        angle_relative_nucleus_deg=None,
                    )
                )
                continue
            locals_.append(sample)
            if sample.included and sample.angle_relative_nucleus_deg is not None:
                accepted.append(sample.angle_relative_nucleus_deg)
        accepted_angles = tuple(accepted)
        median = float(np.median(accepted_angles)) if accepted_angles else None
        rewritten.append(
            replace(
                item,
                locals=tuple(locals_),
                accepted_angles_deg=accepted_angles,
                median_angle_relative_nucleus_deg=median,
                exclusion_reason="" if accepted_angles else REASON_NO_VALID_SAMPLES,
                measured=item.measured,
            )
        )
    frames = tuple(rewritten)
    frame_summaries, track_summaries, video = summarize_manual_measurements(
        frames,
        track_ids=result.selected_track_ids,
        frame_indices=tuple(range(result.frame_start, result.frame_end + 1)),
    )
    return replace(
        result,
        filament_frames=frames,
        frames=frame_summaries,
        tracks=track_summaries,
        video=video,
    )


def cheap_video_geometry(path: Path) -> tuple[int, int, int] | None:
    """Read container size and frame count without decoding frames."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        return None
    return width, height, count


def cheap_source_geometry(path: Path) -> tuple[int, int, int] | None:
    """Return raw size and source count. Still images use the image loader."""
    source = Path(path)
    identity = file_identity(source)
    return cached_transition_value(
        ("source_geometry", identity),
        lambda: _cheap_source_geometry_uncached(source),
    )


def _cheap_source_geometry_uncached(path: Path) -> tuple[int, int, int] | None:
    source = Path(path)
    if source.suffix.lower() in IMAGE_EXTENSIONS:
        try:
            frame = load_image(source)
        except (MediaLoadError, OSError, ValueError):
            return None
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            return None
        return int(width), int(height), 1
    return cheap_video_geometry(source)


def build_manual_measurement_freshness_inputs(
    root: Path,
    sample_id: str,
    *,
    source_path: Path,
    nucleus_pending_review: bool = False,
    fallback_frame_count: int | None = None,
) -> ManualMeasurementRunInputs | None:
    """Build freshness inputs from metadata and container properties only."""
    root_path = Path(root)
    source = Path(source_path)
    geometry = cheap_source_geometry(source)
    fallback_key = None if fallback_frame_count is None else int(fallback_frame_count)
    if geometry is not None and int(geometry[2]) > 0:
        fallback_key = None
    key = (
        "manual_freshness_inputs",
        str(root_path.resolve()),
        str(sample_id),
        file_identity(source),
        file_identity(manual_tracks_path(root_path, sample_id)),
        file_identity(root_path / METADATA_DIR / CROP_METADATA_JSON),
        file_identity(manual_measurement_settings_path(root_path, sample_id)),
        bool(nucleus_pending_review),
        fallback_key,
        None if geometry is None else tuple(int(value) for value in geometry),
    )
    return cached_transition_value(
        key,
        lambda: _build_manual_measurement_freshness_inputs_uncached(
            root_path,
            sample_id,
            source_path=source,
            nucleus_pending_review=nucleus_pending_review,
            fallback_frame_count=fallback_frame_count,
        ),
    )


def _build_manual_measurement_freshness_inputs_uncached(
    root: Path,
    sample_id: str,
    *,
    source_path: Path,
    nucleus_pending_review: bool = False,
    fallback_frame_count: int | None = None,
) -> ManualMeasurementRunInputs | None:
    geometry = cheap_source_geometry(source_path)
    document = None
    try:
        document = load_manual_tracks(root, sample_id)
    except (ManualTrackDraftCorruptError, ManualTrackPersistenceError):
        return None
    if geometry is None and document is None:
        return None
    if geometry is not None:
        raw_width, raw_height, frame_count = geometry
    else:
        assert document is not None
        raw_width, raw_height = int(document.raw_width), int(document.raw_height)
        frame_count = 0
    if frame_count <= 0:
        if fallback_frame_count is None or int(fallback_frame_count) <= 0:
            return None
        frame_count = int(fallback_frame_count)
    try:
        return build_manual_measurement_run_inputs(
            root,
            sample_id,
            source_path=source_path,
            source_frame_count=frame_count,
            raw_width=raw_width,
            raw_height=raw_height,
            nucleus_pending_review=nucleus_pending_review,
        )
    except ManualMeasurementRunError:
        return None


def manual_geometry_fingerprint(document: ManualTrackDocument) -> tuple:
    tracks = []
    for track in document.tracks:
        frames = []
        for frame_index in sorted(track.decisions):
            decision = track.decisions[frame_index]
            frames.append(
                (
                    int(decision.frame_index),
                    str(decision.status),
                    tuple((float(x), float(y)) for x, y in decision.points),
                    decision.source_frame,
                    decision.confirmation_method,
                )
            )
        tracks.append(
            (
                track.track_id,
                int(track.start_frame),
                track.finish_frame,
                tuple(frames),
            )
        )
    return tuple(tracks)


def _analysis_region_valid(annotation: dict) -> bool:
    if not annotation:
        return False
    try:
        _orientation, crop = annotation_from_legacy(annotation)
        if crop is None or crop.width <= 0 or crop.height <= 0:
            return False
        region = cell_region_from_annotation(annotation)
        cutoff = cutoff_boundary_from_annotation(annotation)
    except (ScientificAnnotationError, TypeError, ValueError, KeyError):
        return False
    return region is not None and cutoff is not None


def _explicit_microns_per_pixel(annotation: dict) -> float | None:
    payload = annotation.get(ANNOTATION_FIELD_SCIENTIFIC_CALIBRATION)
    loaded = SampleScientificCalibration.from_dict(
        payload if isinstance(payload, dict) else None
    )
    if loaded is None:
        return None
    microns = float(loaded.microns_per_pixel)
    if not math.isfinite(microns) or microns <= 0.0:
        return None
    return microns


def _has_confirmed_geometry(document: ManualTrackDocument) -> bool:
    for track in document.tracks:
        for decision in track.decisions.values():
            if decision.status == STATUS_CONFIRMED and len(decision.points) >= 2:
                return True
    return False
