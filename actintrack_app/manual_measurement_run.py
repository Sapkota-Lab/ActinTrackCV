"""Explicit manual-measurement runs from saved annotations and traces.

Converts the confirmed oriented nucleus to raw space and, when restricted,
tests original raw sample locations against the oriented region/cutoff mask.
Does not run on edits or preview.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from actintrack_app.annotation_schema import annotation_from_legacy
from actintrack_app.manual_filament_geometry import nearest_pixel_center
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
    load_manual_measurement_settings,
    resolved_restrict_to_analysis_region,
)
from actintrack_app.manual_measurements import (
    ManualVideoMeasurementResult,
    measure_manual_video,
)
from actintrack_app.manual_track_persistence import load_manual_tracks
from actintrack_app.manual_tracks import STATUS_CONFIRMED, ManualTrackDocument
from actintrack_app.metadata import get_sample_annotation
from actintrack_app.orientation import (
    OrientationState,
    RectROI,
    oriented_point_to_raw,
    raw_point_to_oriented,
)
from actintrack_app.scientific_annotations import (
    cell_region_from_annotation,
    cutoff_boundary_from_annotation,
    nucleus_reference_from_annotation,
    valid_mask_crop_local,
)
from actintrack_app.scientific_calibration import calibration_from_annotation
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
    settings = load_manual_measurement_settings(root, sample_id)
    annotation = get_sample_annotation(root, sample_id) or {}
    region_valid = _analysis_region_valid(annotation)
    restrict = resolved_restrict_to_analysis_region(settings, region_valid=region_valid)
    tracks = document if document is not None else load_manual_tracks(root, sample_id)
    if tracks is None or not _has_confirmed_geometry(tracks):
        return ManualMeasurementSetup(False, REASON_TRACKS, settings, region_valid, restrict)
    if not settings.has_explicit_spacing:
        reason = REASON_SPACING if settings.spacing_value is None else REASON_SPACING_UNIT
        if settings.spacing_value is not None and settings.spacing_unit is None:
            reason = REASON_SPACING_UNIT
        return ManualMeasurementSetup(False, reason, settings, region_valid, restrict)
    if settings.spacing_unit == SPACING_UNIT_UM:
        calibration = calibration_from_annotation(annotation)
        if calibration.microns_per_pixel <= 0.0:
            return ManualMeasurementSetup(
                False, REASON_CALIBRATION, settings, region_valid, restrict
            )
    nucleus = nucleus_reference_from_annotation(annotation)
    if nucleus is None:
        return ManualMeasurementSetup(False, REASON_NUCLEUS, settings, region_valid, restrict)
    cutoff = cutoff_boundary_from_annotation(annotation)
    if nucleus_pending_review or nucleus_requires_alignment_review(nucleus, cutoff):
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
    orientation, crop = annotation_from_legacy(annotation) if annotation else (
        OrientationState(),
        None,
    )
    nucleus = nucleus_reference_from_annotation(annotation)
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
        microns = float(calibration_from_annotation(annotation).microns_per_pixel)
    mask = None
    if setup.restrict_to_analysis_region:
        if crop is None:
            raise ManualMeasurementRunError(REASON_REGION)
        mask = raw_mask_from_oriented_analysis_region(
            raw_width=raw_width,
            raw_height=raw_height,
            orientation=orientation,
            crop=crop,
            annotation=annotation,
        )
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
        "valid_mask": run_inputs.valid_mask,
    }
    if run_inputs.spacing_unit == SPACING_UNIT_PX:
        kwargs["spacing_px"] = run_inputs.spacing_value
    elif run_inputs.spacing_unit == SPACING_UNIT_UM:
        kwargs["spacing_um"] = run_inputs.spacing_value
        kwargs["microns_per_pixel"] = run_inputs.microns_per_pixel
    else:
        raise ManualMeasurementRunError(REASON_SPACING_UNIT)
    return measure_manual_video(document, **kwargs)


def raw_mask_from_oriented_analysis_region(
    *,
    raw_width: int,
    raw_height: int,
    orientation: OrientationState,
    crop: RectROI,
    annotation: dict,
) -> np.ndarray:
    """Build a raw-space mask by testing each raw pixel center in oriented space."""
    crop_mask = valid_mask_crop_local(
        crop,
        cell_region=cell_region_from_annotation(annotation),
        cutoff=cutoff_boundary_from_annotation(annotation),
    )
    raw_mask = np.zeros((int(raw_height), int(raw_width)), dtype=bool)
    crop_h, crop_w = crop_mask.shape
    for raw_y in range(int(raw_height)):
        for raw_x in range(int(raw_width)):
            oriented_x, oriented_y = raw_point_to_oriented(
                float(raw_x),
                float(raw_y),
                raw_width=raw_width,
                raw_height=raw_height,
                state=orientation,
            )
            ox = nearest_pixel_center(oriented_x)
            oy = nearest_pixel_center(oriented_y)
            local_x = ox - int(crop.x)
            local_y = oy - int(crop.y)
            if 0 <= local_x < crop_w and 0 <= local_y < crop_h:
                raw_mask[raw_y, raw_x] = bool(crop_mask[local_y, local_x])
    return raw_mask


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
    _orientation, crop = annotation_from_legacy(annotation)
    if crop is None or crop.width <= 0 or crop.height <= 0:
        return False
    region = cell_region_from_annotation(annotation)
    cutoff = cutoff_boundary_from_annotation(annotation)
    return region is not None and cutoff is not None


def _has_confirmed_geometry(document: ManualTrackDocument) -> bool:
    for track in document.tracks:
        for decision in track.decisions.values():
            if decision.status == STATUS_CONFIRMED and len(decision.points) >= 2:
                return True
    return False
