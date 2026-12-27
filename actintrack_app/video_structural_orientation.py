"""Per-frame structural F-actin orientation for decoded video crops.

This module reuses the existing image kernel independently on each eligible
frame. It does not smooth, track, interpolate, or aggregate across time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.preview_workflow import (
    DECODE_STATUS_COMPLETE,
    IndexedDecodedCrop,
    SequentialIndexedCropDecodeResult,
    read_indexed_cropped_frames_from_video,
)
from actintrack_app.structural_orientation import (
    StructuralOrientationResult,
    StructuralOrientationSettings,
    compute_structural_orientation,
)

DECODE_STATUS_PROVIDED_FRAMES = "provided_frames"

REASON_MISSING_NUCLEUS = "Missing researcher-confirmed NucleusReference."
REASON_NONFINITE_NUCLEUS = "Nucleus coordinates must be finite."
REASON_MALFORMED_FRAME = "Indexed frame is empty or malformed."
REASON_MASK_MISMATCH = "valid_mask shape does not match the cropped frame."
REASON_UNDECODED_FRAME = "Frame was not successfully decoded."
REASON_INVALID_FRAME_INDEX = "Frame index must be a non-negative integer."
REASON_DUPLICATE_FRAME_INDEX = "Duplicate frame indices are not allowed."


@dataclass(frozen=True)
class IndexedCroppedFrame:
    """Already-cropped frame with an explicit original index."""

    frame_index: int
    frame: np.ndarray | None
    decoded: bool = True
    failure_reason: str = ""


@dataclass(frozen=True)
class VideoStructuralFrameOutcome:
    """Per-frame eligibility, decode coverage, and scientific validity."""

    frame_index: int
    method_eligible: bool
    decoded: bool
    scientifically_valid: bool
    result: StructuralOrientationResult | None
    failure_reason: str = ""
    exclusion_reason: str = ""


@dataclass(frozen=True)
class VideoStructuralOrientationResult:
    """Indexed video structural orientation without temporal aggregation."""

    sample_id: str
    frame_outcomes: tuple[VideoStructuralFrameOutcome, ...]
    reported_frame_count: int | None
    decoded_frame_count: int
    scientifically_valid_frame_count: int
    terminal_decoding_status: str
    terminal_decoding_reason: str = ""
    failure_reason: str = ""

    @property
    def decoding_complete(self) -> bool:
        return self.terminal_decoding_status == DECODE_STATUS_COMPLETE


def _finite_nucleus(
    nucleus_xy_px: tuple[float, float] | None,
) -> tuple[tuple[float, float] | None, str]:
    if nucleus_xy_px is None:
        return None, REASON_MISSING_NUCLEUS
    try:
        x = float(nucleus_xy_px[0])
        y = float(nucleus_xy_px[1])
    except (TypeError, ValueError, IndexError):
        return None, REASON_NONFINITE_NUCLEUS
    if not math.isfinite(x) or not math.isfinite(y):
        return None, REASON_NONFINITE_NUCLEUS
    return (x, y), ""


def _frame_array_is_usable(frame: Any) -> bool:
    """Accept only kernel-supported grayscale or 3-channel image arrays."""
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


def _mask_matches_frame(valid_mask: np.ndarray | None, frame: np.ndarray) -> bool:
    if valid_mask is None:
        return True
    mask = np.asarray(valid_mask)
    height, width = int(frame.shape[0]), int(frame.shape[1])
    return mask.ndim == 2 and mask.shape == (height, width)


def _validated_frame_index(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(REASON_INVALID_FRAME_INDEX)
    if isinstance(value, (int, np.integer)):
        index = int(value)
        if index < 0:
            raise ValueError(REASON_INVALID_FRAME_INDEX)
        return index
    raise ValueError(REASON_INVALID_FRAME_INDEX)


def _normalize_indexed_frames(
    indexed_frames: Sequence[IndexedCroppedFrame | IndexedDecodedCrop | tuple[int, Any]],
) -> tuple[IndexedCroppedFrame, ...]:
    normalized: list[IndexedCroppedFrame] = []
    seen: set[int] = set()
    for item in indexed_frames:
        if isinstance(item, IndexedCroppedFrame):
            frame_index = _validated_frame_index(item.frame_index)
            frame = item.frame
            decoded = bool(item.decoded)
            failure_reason = item.failure_reason
        elif isinstance(item, IndexedDecodedCrop):
            frame_index = _validated_frame_index(item.frame_index)
            frame = item.crop
            decoded = bool(item.decoded)
            failure_reason = item.failure_reason
        elif isinstance(item, tuple) and len(item) == 2:
            frame_index = _validated_frame_index(item[0])
            frame = item[1]
            decoded = True
            failure_reason = ""
        else:
            raise TypeError(
                "Indexed frames must be IndexedCroppedFrame, IndexedDecodedCrop, "
                "or (frame_index, frame) pairs."
            )
        if frame_index in seen:
            raise ValueError(REASON_DUPLICATE_FRAME_INDEX)
        seen.add(frame_index)
        normalized.append(
            IndexedCroppedFrame(
                frame_index=frame_index,
                frame=frame,
                decoded=decoded,
                failure_reason=failure_reason,
            )
        )
    return tuple(normalized)


def _evaluate_frame(
    indexed: IndexedCroppedFrame,
    *,
    sample_id: str,
    nucleus_xy_px: tuple[float, float] | None,
    nucleus_reason: str,
    valid_mask: np.ndarray | None,
    settings: StructuralOrientationSettings,
) -> VideoStructuralFrameOutcome:
    frame_index = indexed.frame_index
    if not indexed.decoded or not _frame_array_is_usable(indexed.frame):
        reason = indexed.failure_reason or (
            REASON_UNDECODED_FRAME if not indexed.decoded else REASON_MALFORMED_FRAME
        )
        return VideoStructuralFrameOutcome(
            frame_index=frame_index,
            method_eligible=False,
            decoded=bool(indexed.decoded and _frame_array_is_usable(indexed.frame)),
            scientifically_valid=False,
            result=None,
            failure_reason=reason,
            exclusion_reason=reason,
        )

    frame = np.asarray(indexed.frame)
    if nucleus_reason == REASON_NONFINITE_NUCLEUS:
        return VideoStructuralFrameOutcome(
            frame_index=frame_index,
            method_eligible=False,
            decoded=True,
            scientifically_valid=False,
            result=None,
            failure_reason=REASON_NONFINITE_NUCLEUS,
            exclusion_reason=REASON_NONFINITE_NUCLEUS,
        )

    if not _mask_matches_frame(valid_mask, frame):
        return VideoStructuralFrameOutcome(
            frame_index=frame_index,
            method_eligible=False,
            decoded=True,
            scientifically_valid=False,
            result=None,
            failure_reason=REASON_MASK_MISMATCH,
            exclusion_reason=REASON_MASK_MISMATCH,
        )

    if nucleus_xy_px is None:
        result = compute_structural_orientation(
            frame,
            nucleus_xy_px=None,
            valid_mask=valid_mask,
            settings=settings,
            sample_id=sample_id,
            reference_frame_index=frame_index,
        )
        reason = result.failure_reason or REASON_MISSING_NUCLEUS
        return VideoStructuralFrameOutcome(
            frame_index=frame_index,
            method_eligible=False,
            decoded=True,
            scientifically_valid=False,
            result=result,
            failure_reason=reason,
            exclusion_reason=reason,
        )

    result = compute_structural_orientation(
        frame,
        nucleus_xy_px=nucleus_xy_px,
        valid_mask=valid_mask,
        settings=settings,
        sample_id=sample_id,
        reference_frame_index=frame_index,
    )
    scientifically_valid = bool(result.has_valid_result)
    reason = "" if scientifically_valid else result.failure_reason
    return VideoStructuralFrameOutcome(
        frame_index=frame_index,
        method_eligible=True,
        decoded=True,
        scientifically_valid=scientifically_valid,
        result=result,
        failure_reason=reason,
        exclusion_reason="" if scientifically_valid else reason,
    )


def compute_video_structural_orientation(
    indexed_frames: Sequence[
        IndexedCroppedFrame | IndexedDecodedCrop | tuple[int, Any]
    ],
    *,
    sample_id: str = "",
    nucleus_xy_px: tuple[float, float] | None,
    valid_mask: np.ndarray | None = None,
    settings: StructuralOrientationSettings | None = None,
    reported_frame_count: int | None = None,
    decoded_frame_count: int | None = None,
    terminal_decoding_status: str = DECODE_STATUS_PROVIDED_FRAMES,
    terminal_decoding_reason: str = "",
) -> VideoStructuralOrientationResult:
    """Measure structural orientation independently on each indexed crop."""
    settings = settings or StructuralOrientationSettings()
    nucleus, nucleus_reason = _finite_nucleus(nucleus_xy_px)
    frames = _normalize_indexed_frames(indexed_frames)
    outcomes = tuple(
        _evaluate_frame(
            item,
            sample_id=sample_id,
            nucleus_xy_px=nucleus,
            nucleus_reason=nucleus_reason,
            valid_mask=valid_mask,
            settings=settings,
        )
        for item in frames
    )
    successful = sum(1 for item in outcomes if item.decoded)
    valid = sum(1 for item in outcomes if item.scientifically_valid)
    failure_reason = ""
    if nucleus_reason:
        failure_reason = nucleus_reason
    elif terminal_decoding_status not in {
        DECODE_STATUS_COMPLETE,
        DECODE_STATUS_PROVIDED_FRAMES,
    }:
        failure_reason = terminal_decoding_reason
    return VideoStructuralOrientationResult(
        sample_id=sample_id,
        frame_outcomes=outcomes,
        reported_frame_count=reported_frame_count,
        decoded_frame_count=(
            successful if decoded_frame_count is None else int(decoded_frame_count)
        ),
        scientifically_valid_frame_count=valid,
        terminal_decoding_status=terminal_decoding_status,
        terminal_decoding_reason=terminal_decoding_reason,
        failure_reason=failure_reason,
    )


def compute_video_structural_orientation_from_path(
    video_path: str | Path,
    orientation: OrientationState,
    roi_oriented: RectROI,
    *,
    sample_id: str = "",
    nucleus_xy_px: tuple[float, float] | None,
    valid_mask: np.ndarray | None = None,
    settings: StructuralOrientationSettings | None = None,
) -> VideoStructuralOrientationResult:
    """Decode a video sequentially and measure each cropped frame."""
    decode = read_indexed_cropped_frames_from_video(
        Path(video_path),
        orientation,
        roi_oriented,
    )
    return video_structural_orientation_from_decode(
        decode,
        sample_id=sample_id,
        nucleus_xy_px=nucleus_xy_px,
        valid_mask=valid_mask,
        settings=settings,
    )


def video_structural_orientation_from_decode(
    decode: SequentialIndexedCropDecodeResult,
    *,
    sample_id: str = "",
    nucleus_xy_px: tuple[float, float] | None,
    valid_mask: np.ndarray | None = None,
    settings: StructuralOrientationSettings | None = None,
) -> VideoStructuralOrientationResult:
    """Apply the scientific kernel to an indexed sequential decode result."""
    return compute_video_structural_orientation(
        decode.frames,
        sample_id=sample_id,
        nucleus_xy_px=nucleus_xy_px,
        valid_mask=valid_mask,
        settings=settings,
        reported_frame_count=decode.reported_frame_count,
        decoded_frame_count=decode.decoded_frame_count,
        terminal_decoding_status=decode.terminal_status,
        terminal_decoding_reason=decode.terminal_reason,
    )
