"""Method-specific video metric eligibility, independent of Qt.

Motion keeps the existing video gates: confirmed crop/region/cutoff, valid
acquisition timing, valid motion parameters, and the tracking crop minimum.
Nucleus remains optional for motion.

Structural video orientation requires confirmed crop/region/cutoff and a
valid confirmed nucleus that is not pending review. It does not use timing,
motion parameters, or the tracking crop minimum.

Image orientation rules are unchanged and are not decided here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from actintrack_app.motion_index import MotionIndexParams


REASON_NO_SAMPLE = "Select a sample first"
REASON_NO_DATA = "Sample data is missing"
REASON_NO_REGION = "Wait for the cell boundary to be identified"
REASON_NO_CROP = "Cell boundary is not ready"
REASON_NO_CUTOFF = "Set the Measurement Cutoff to continue."
REASON_TIMING = "Valid acquisition timing is required"
REASON_MOTION_PARAMS = "Motion parameters are invalid"
REASON_CROP_MINIMUM = "Crop is smaller than the tracking minimum"
REASON_NUCLEUS = "Set the nucleus to run F-actin Orientation"
REASON_NUCLEUS_NONFINITE = "Nucleus coordinates must be finite."
REASON_NUCLEUS_REVIEW = "Nucleus is pending review"


def tracking_crop_minimum_px(params: MotionIndexParams) -> int:
    """Existing tracking crop minimum used by video motion Run Metrics."""
    return int(params.template_patch_size_px) + (2 * int(params.search_radius_px)) + 2


def _nucleus_is_finite(nucleus_xy_px: tuple[float, float] | None) -> bool:
    if nucleus_xy_px is None:
        return False
    try:
        x = float(nucleus_xy_px[0])
        y = float(nucleus_xy_px[1])
    except (TypeError, ValueError, IndexError):
        return False
    return math.isfinite(x) and math.isfinite(y)


@dataclass(frozen=True)
class VideoMetricEligibility:
    """Independent motion vs structural eligibility for one video sample."""

    motion_eligible: bool
    structural_eligible: bool
    motion_block_reason: str | None
    structural_block_reason: str | None

    @property
    def any_eligible(self) -> bool:
        return self.motion_eligible or self.structural_eligible


def evaluate_video_metric_eligibility(
    *,
    has_sample: bool,
    has_data: bool,
    has_crop: bool,
    has_cell_region: bool,
    has_cutoff: bool,
    nucleus_xy_px: tuple[float, float] | None,
    nucleus_pending_review: bool = False,
    has_valid_video_timing: bool,
    crop_width: int | None = None,
    crop_height: int | None = None,
    motion_params: MotionIndexParams | None = None,
    motion_params_valid: bool = True,
) -> VideoMetricEligibility:
    """Return method-specific eligibility without consulting Qt or timing caches."""
    shared_reason = _shared_geometry_block_reason(
        has_sample=has_sample,
        has_data=has_data,
        has_crop=has_crop,
        has_cell_region=has_cell_region,
        has_cutoff=has_cutoff,
    )
    motion_reason = shared_reason or _motion_block_reason(
        has_valid_video_timing=has_valid_video_timing,
        crop_width=crop_width,
        crop_height=crop_height,
        motion_params=motion_params,
        motion_params_valid=motion_params_valid,
    )
    structural_reason = shared_reason or _structural_block_reason(
        nucleus_xy_px=nucleus_xy_px,
        nucleus_pending_review=nucleus_pending_review,
    )
    return VideoMetricEligibility(
        motion_eligible=motion_reason is None,
        structural_eligible=structural_reason is None,
        motion_block_reason=motion_reason,
        structural_block_reason=structural_reason,
    )


def image_orientation_block_reason(
    *,
    has_sample: bool,
    has_data: bool,
    has_crop: bool,
    has_cell_region: bool,
    has_cutoff: bool,
    has_nucleus: bool,
) -> str | None:
    """Existing IMAGE Run Metrics gates. Timing is not required."""
    shared = _shared_geometry_block_reason(
        has_sample=has_sample,
        has_data=has_data,
        has_crop=has_crop,
        has_cell_region=has_cell_region,
        has_cutoff=has_cutoff,
    )
    if shared is not None:
        return shared
    if not has_nucleus:
        return REASON_NUCLEUS
    return None


def _shared_geometry_block_reason(
    *,
    has_sample: bool,
    has_data: bool,
    has_crop: bool,
    has_cell_region: bool,
    has_cutoff: bool,
) -> str | None:
    if not has_sample:
        return REASON_NO_SAMPLE
    if not has_data:
        return REASON_NO_DATA
    if not has_cell_region:
        return REASON_NO_REGION
    if not has_crop:
        return REASON_NO_CROP
    if not has_cutoff:
        return REASON_NO_CUTOFF
    return None


def _motion_block_reason(
    *,
    has_valid_video_timing: bool,
    crop_width: int | None,
    crop_height: int | None,
    motion_params: MotionIndexParams | None,
    motion_params_valid: bool,
) -> str | None:
    if not has_valid_video_timing:
        return REASON_TIMING
    if not motion_params_valid:
        return REASON_MOTION_PARAMS
    if motion_params is None or crop_width is None or crop_height is None:
        return None
    minimum = tracking_crop_minimum_px(motion_params)
    if min(int(crop_width), int(crop_height)) < minimum:
        return REASON_CROP_MINIMUM
    return None


def _structural_block_reason(
    *,
    nucleus_xy_px: tuple[float, float] | None,
    nucleus_pending_review: bool,
) -> str | None:
    if nucleus_xy_px is None:
        return REASON_NUCLEUS
    if not _nucleus_is_finite(nucleus_xy_px):
        return REASON_NUCLEUS_NONFINITE
    if nucleus_pending_review:
        return REASON_NUCLEUS_REVIEW
    return None
