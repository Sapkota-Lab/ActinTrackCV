"""Local per-sample persistence for video structural orientation drafts.

This module stores a strict, versioned JSON snapshot of one
``VideoStructuralOrientationResult`` plus the immutable run inputs needed for
later inspection. It does not compute orientation, talk to the GUI, or use
timestamps as identity.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from actintrack_app.orientation import (
    COORDINATE_SPACE_CROP_LOCAL_PIXELS,
    OrientationState,
    RectROI,
)
from actintrack_app.preview_workflow import (
    DECODE_STATUS_COMPLETE,
    DECODE_STATUS_COUNT_MISMATCH,
    DECODE_STATUS_CROP_GEOMETRY_REJECTED,
    DECODE_STATUS_DECODE_ERROR,
    DECODE_STATUS_EMPTY,
    DECODE_STATUS_OPEN_FAILED,
    DECODE_STATUS_TRUNCATED,
    DECODE_STATUS_UNKNOWN_COVERAGE,
)
from actintrack_app.sample_load_reads import (
    cached_sample_load_read,
    file_identity,
    invalidate_sample_load_read,
    store_sample_load_read,
)
from actintrack_app.schema_compat import (
    DRAFT_VIDEO_STRUCTURAL_ORIENTATION_DIR,
    draft_video_structural_orientation_path,
)
from actintrack_app.scientific_annotations import (
    CellRegion,
    CutoffBoundary,
    ScientificAnnotationError,
    valid_mask_crop_local,
)
from actintrack_app.structural_orientation import (
    ALGORITHM_NAME,
    ALGORITHM_VERSION,
    FilamentOrientationMeasurement,
    StructuralOrientationResult,
    StructuralOrientationSettings,
)
from actintrack_app.utils import METADATA_DIR
from actintrack_app.video_structural_orientation import (
    DECODE_STATUS_PROVIDED_FRAMES,
    VideoStructuralFrameOutcome,
    VideoStructuralOrientationResult,
)

SNAPSHOT_SCHEMA_VERSION = 1
SNAPSHOT_KIND = "video_structural_orientation"

KNOWN_TERMINAL_DECODING_STATUSES = frozenset(
    {
        DECODE_STATUS_COMPLETE,
        DECODE_STATUS_TRUNCATED,
        DECODE_STATUS_COUNT_MISMATCH,
        DECODE_STATUS_UNKNOWN_COVERAGE,
        DECODE_STATUS_EMPTY,
        DECODE_STATUS_OPEN_FAILED,
        DECODE_STATUS_DECODE_ERROR,
        DECODE_STATUS_CROP_GEOMETRY_REJECTED,
        DECODE_STATUS_PROVIDED_FRAMES,
    }
)

_SNAPSHOT_KEYS = frozenset(
    {"schema_version", "kind", "sample_id", "run_id", "run_inputs", "result"}
)
_RUN_INPUT_KEYS = frozenset(
    {
        "source_identity",
        "orientation",
        "effective_oriented_crop",
        "nucleus_reference",
        "cell_region",
        "cutoff_boundary",
        "cutoff_y_crop_px",
        "valid_mask",
        "algorithm",
        "algorithm_version",
        "settings",
    }
)
_SOURCE_IDENTITY_KEYS = frozenset({"path", "filename"})
_ORIENTATION_KEYS = frozenset(
    {
        "rotation_angle_degrees",
        "flipped_180",
        "mirror_y_axis",
        "manual_rotation_steps",
    }
)
_CROP_KEYS = frozenset({"x", "y", "width", "height"})
_NUCLEUS_KEYS = frozenset({"x_px", "y_px", "coordinate_space"})
_MASK_KEYS = frozenset({"shape", "values"})
_SETTINGS_KEYS = frozenset(
    {
        "threshold_percentile",
        "tensor_window_size_px",
        "sample_spacing_px",
        "minimum_coherence",
        "minimum_measurements",
    }
)
_RESULT_KEYS = frozenset(
    {
        "sample_id",
        "frame_outcomes",
        "reported_frame_count",
        "decoded_frame_count",
        "scientifically_valid_frame_count",
        "terminal_decoding_status",
        "terminal_decoding_reason",
        "failure_reason",
    }
)
_FRAME_OUTCOME_KEYS = frozenset(
    {
        "frame_index",
        "method_eligible",
        "decoded",
        "scientifically_valid",
        "failure_reason",
        "exclusion_reason",
        "result",
    }
)
_FRAME_RESULT_KEYS = frozenset(
    {
        "has_valid_result",
        "failure_reason",
        "sample_id",
        "reference_frame_index",
        "nucleus_reference",
        "settings",
        "measurements",
        "measurement_count",
        "mean_angle_relative_nucleus_deg",
        "median_angle_relative_nucleus_deg",
        "std_angle_relative_nucleus_deg",
        "mean_coherence",
        "valid_pixel_count",
        "foreground_pixel_count",
        "analysis_timestamp_utc",
        "analysis_run_id",
    }
)
_MEASUREMENT_KEYS = frozenset(
    {
        "x_px",
        "y_px",
        "angle_relative_nucleus_deg",
        "local_orientation_deg",
        "coherence",
    }
)


class VideoStructuralOrientationPersistenceError(ValueError):
    """Raised when a video orientation draft cannot be saved or loaded."""


class VideoStructuralOrientationDraftCorruptError(
    VideoStructuralOrientationPersistenceError
):
    """Raised when a draft file exists but is not a valid snapshot."""


@dataclass(frozen=True)
class VideoStructuralOrientationSourceIdentity:
    """Source media identity captured with a video orientation run."""

    path: str
    filename: str = ""


@dataclass(frozen=True)
class VideoStructuralOrientationRunInputs:
    """Immutable inputs that produced one video orientation snapshot."""

    source_identity: VideoStructuralOrientationSourceIdentity
    orientation: OrientationState
    effective_oriented_crop: RectROI
    nucleus_xy_px: tuple[float, float] | None
    cell_region: CellRegion | None
    cutoff_boundary: CutoffBoundary | None
    valid_mask: np.ndarray | None
    settings: StructuralOrientationSettings
    algorithm: str = ALGORITHM_NAME
    algorithm_version: int = ALGORITHM_VERSION


@dataclass(frozen=True)
class VideoStructuralOrientationSnapshot:
    """Versioned local draft for one sample's video structural orientation."""

    schema_version: int
    sample_id: str
    run_id: str
    run_inputs: VideoStructuralOrientationRunInputs
    result: VideoStructuralOrientationResult


def save_video_structural_orientation_snapshot(
    root: Path,
    sample_id: str,
    result: VideoStructuralOrientationResult,
    *,
    run_id: str,
    run_inputs: VideoStructuralOrientationRunInputs,
) -> Path:
    """Atomically persist a validated snapshot for one sample."""
    sid = _validated_sample_id(sample_id)
    snapshot = VideoStructuralOrientationSnapshot(
        schema_version=SNAPSHOT_SCHEMA_VERSION,
        sample_id=sid,
        run_id=_require_nonempty_text(run_id, label="run_id"),
        run_inputs=run_inputs,
        result=result,
    )
    _validate_snapshot_types(snapshot)
    _validate_snapshot_consistency(snapshot)
    payload = _snapshot_to_dict(snapshot)
    parsed = _snapshot_from_dict(payload, expected_sample_id=sid)
    _validate_snapshot_consistency(parsed)
    path = _resolved_draft_path(root, sid)
    _atomic_write_json(path, payload)
    invalidate_sample_load_read("video_structural_snapshot", path)
    return path


def load_video_structural_orientation_snapshot(
    root: Path,
    sample_id: str,
) -> VideoStructuralOrientationSnapshot | None:
    """Load a sample snapshot.

    Returns ``None`` when no draft exists. Raises
    ``VideoStructuralOrientationDraftCorruptError`` when a file is present
    but cannot be trusted.
    """
    sid = _validated_sample_id(sample_id)
    path = _resolved_draft_path(root, sid)
    hit, cached = cached_sample_load_read("video_structural_snapshot", path)
    if hit:
        return cached
    expected_identity = file_identity(path)
    if not path.is_file():
        store_sample_load_read(
            "video_structural_snapshot",
            path,
            None,
            expected_identity=expected_identity,
        )
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise VideoStructuralOrientationDraftCorruptError(
            f"Video orientation draft could not be read: {path}"
        ) from exc
    try:
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise VideoStructuralOrientationDraftCorruptError(
            "Video orientation draft is not valid JSON."
        ) from exc
    try:
        snapshot = _snapshot_from_dict(payload, expected_sample_id=sid)
        _validate_snapshot_consistency(snapshot)
    except VideoStructuralOrientationDraftCorruptError:
        raise
    except (TypeError, ValueError, KeyError, ScientificAnnotationError) as exc:
        raise VideoStructuralOrientationDraftCorruptError(str(exc)) from exc
    store_sample_load_read(
        "video_structural_snapshot",
        path,
        snapshot,
        expected_identity=expected_identity,
    )
    return snapshot


def _validated_sample_id(sample_id: str) -> str:
    sid = str(sample_id)
    if not sid or sid in {".", ".."}:
        raise VideoStructuralOrientationPersistenceError(
            "sample_id must be a non-empty local identifier."
        )
    if "/" in sid or "\\" in sid or ".." in sid:
        raise VideoStructuralOrientationPersistenceError(
            "sample_id must not contain path separators or parent traversal."
        )
    if Path(sid).name != sid:
        raise VideoStructuralOrientationPersistenceError(
            "sample_id must be a single path segment."
        )
    return sid


def _resolved_draft_path(root: Path, sample_id: str) -> Path:
    root_resolved = Path(root).resolve()
    draft_dir = (
        root_resolved / METADATA_DIR / DRAFT_VIDEO_STRUCTURAL_ORIENTATION_DIR
    ).resolve()
    path = draft_video_structural_orientation_path(root_resolved, sample_id).resolve()
    try:
        path.relative_to(draft_dir)
    except ValueError as exc:
        raise VideoStructuralOrientationPersistenceError(
            "Video orientation draft path escaped the sample draft directory."
        ) from exc
    if path.parent != draft_dir:
        raise VideoStructuralOrientationPersistenceError(
            "Video orientation draft path escaped the sample draft directory."
        )
    return path


def _reject_json_constant(value: str) -> None:
    raise VideoStructuralOrientationDraftCorruptError(
        f"Video orientation draft contains non-finite JSON constant {value}."
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8")
        fd_owned = False
        with handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _snapshot_to_dict(snapshot: VideoStructuralOrientationSnapshot) -> dict[str, Any]:
    return {
        "schema_version": snapshot.schema_version,
        "kind": SNAPSHOT_KIND,
        "sample_id": snapshot.sample_id,
        "run_id": snapshot.run_id,
        "run_inputs": _run_inputs_to_dict(snapshot.run_inputs),
        "result": _video_result_to_dict(snapshot.result),
    }


def _run_inputs_to_dict(
    run_inputs: VideoStructuralOrientationRunInputs,
) -> dict[str, Any]:
    crop = run_inputs.effective_oriented_crop
    cutoff_y_crop_px = (
        None
        if run_inputs.cutoff_boundary is None
        else float(run_inputs.cutoff_boundary.to_crop_local(crop))
    )
    nucleus = None
    if run_inputs.nucleus_xy_px is not None:
        nucleus = {
            "x_px": float(run_inputs.nucleus_xy_px[0]),
            "y_px": float(run_inputs.nucleus_xy_px[1]),
            "coordinate_space": COORDINATE_SPACE_CROP_LOCAL_PIXELS,
        }
    return {
        "source_identity": {
            "path": str(run_inputs.source_identity.path),
            "filename": str(run_inputs.source_identity.filename),
        },
        "orientation": {
            "rotation_angle_degrees": float(
                run_inputs.orientation.rotation_angle_degrees
            ),
            "flipped_180": run_inputs.orientation.flipped_180,
            "mirror_y_axis": run_inputs.orientation.mirror_y_axis,
            "manual_rotation_steps": list(run_inputs.orientation.manual_rotation_steps),
        },
        "effective_oriented_crop": {
            "x": crop.x,
            "y": crop.y,
            "width": crop.width,
            "height": crop.height,
        },
        "nucleus_reference": nucleus,
        "cell_region": (
            None if run_inputs.cell_region is None else run_inputs.cell_region.to_dict()
        ),
        "cutoff_boundary": (
            None
            if run_inputs.cutoff_boundary is None
            else run_inputs.cutoff_boundary.to_dict()
        ),
        "cutoff_y_crop_px": cutoff_y_crop_px,
        "valid_mask": _mask_to_dict(run_inputs.valid_mask),
        "algorithm": run_inputs.algorithm,
        "algorithm_version": run_inputs.algorithm_version,
        "settings": _settings_to_dict(run_inputs.settings),
    }


def _mask_to_dict(valid_mask: np.ndarray | None) -> dict[str, Any] | None:
    if valid_mask is None:
        return None
    mask = np.asarray(valid_mask)
    if mask.ndim != 2:
        raise VideoStructuralOrientationPersistenceError(
            "valid_mask must be a 2-D crop-local array."
        )
    values = [[bool(item) for item in row] for row in mask.tolist()]
    return {
        "shape": [int(mask.shape[0]), int(mask.shape[1])],
        "values": values,
    }


def _settings_to_dict(settings: StructuralOrientationSettings) -> dict[str, Any]:
    return {
        "threshold_percentile": float(settings.threshold_percentile),
        "tensor_window_size_px": settings.tensor_window_size_px,
        "sample_spacing_px": settings.sample_spacing_px,
        "minimum_coherence": float(settings.minimum_coherence),
        "minimum_measurements": settings.minimum_measurements,
    }


def _video_result_to_dict(result: VideoStructuralOrientationResult) -> dict[str, Any]:
    return {
        "sample_id": result.sample_id,
        "frame_outcomes": [
            _frame_outcome_to_dict(outcome) for outcome in result.frame_outcomes
        ],
        "reported_frame_count": result.reported_frame_count,
        "decoded_frame_count": result.decoded_frame_count,
        "scientifically_valid_frame_count": result.scientifically_valid_frame_count,
        "terminal_decoding_status": result.terminal_decoding_status,
        "terminal_decoding_reason": result.terminal_decoding_reason,
        "failure_reason": result.failure_reason,
    }


def _frame_outcome_to_dict(outcome: VideoStructuralFrameOutcome) -> dict[str, Any]:
    return {
        "frame_index": outcome.frame_index,
        "method_eligible": outcome.method_eligible,
        "decoded": outcome.decoded,
        "scientifically_valid": outcome.scientifically_valid,
        "failure_reason": outcome.failure_reason,
        "exclusion_reason": outcome.exclusion_reason,
        "result": (
            None
            if outcome.result is None
            else _frame_result_to_dict(outcome.result)
        ),
    }


def _frame_result_to_dict(result: StructuralOrientationResult) -> dict[str, Any]:
    nucleus = None
    if result.nucleus_reference_xy_px is not None:
        nucleus = {
            "x_px": float(result.nucleus_reference_xy_px[0]),
            "y_px": float(result.nucleus_reference_xy_px[1]),
            "coordinate_space": COORDINATE_SPACE_CROP_LOCAL_PIXELS,
        }
    measurements = [
        {
            "x_px": float(item.x_px),
            "y_px": float(item.y_px),
            "angle_relative_nucleus_deg": float(item.angle_relative_nucleus_deg),
            "local_orientation_deg": float(item.local_orientation_deg),
            "coherence": float(item.coherence),
        }
        for item in result.measurements
    ]
    return {
        "has_valid_result": result.has_valid_result,
        "failure_reason": result.failure_reason,
        "sample_id": result.sample_id,
        "reference_frame_index": result.reference_frame_index,
        "nucleus_reference": nucleus,
        "settings": _settings_to_dict(result.settings),
        "measurements": measurements,
        "measurement_count": len(measurements),
        "mean_angle_relative_nucleus_deg": _optional_float(
            result.mean_angle_relative_nucleus_deg
        ),
        "median_angle_relative_nucleus_deg": _optional_float(
            result.median_angle_relative_nucleus_deg
        ),
        "std_angle_relative_nucleus_deg": _optional_float(
            result.std_angle_relative_nucleus_deg
        ),
        "mean_coherence": _optional_float(result.mean_coherence),
        "valid_pixel_count": result.valid_pixel_count,
        "foreground_pixel_count": result.foreground_pixel_count,
        "analysis_timestamp_utc": result.analysis_timestamp_utc,
        "analysis_run_id": result.analysis_run_id,
    }


def _optional_float(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value)


def _snapshot_from_dict(
    payload: Any,
    *,
    expected_sample_id: str,
) -> VideoStructuralOrientationSnapshot:
    data = _require_mapping(payload, label="snapshot")
    _require_exact_keys(data, _SNAPSHOT_KEYS, label="snapshot")
    schema_version = _require_int(data["schema_version"], label="schema_version")
    if schema_version != SNAPSHOT_SCHEMA_VERSION:
        raise VideoStructuralOrientationDraftCorruptError(
            f"Unsupported video orientation snapshot version: {schema_version}."
        )
    kind = _require_text(data["kind"], label="kind")
    if kind != SNAPSHOT_KIND:
        raise VideoStructuralOrientationDraftCorruptError(
            f"Unexpected snapshot kind: {kind!r}."
        )
    sample_id = _require_text(data["sample_id"], label="sample_id")
    if sample_id != expected_sample_id:
        raise VideoStructuralOrientationDraftCorruptError(
            "Snapshot sample_id does not match the requested sample."
        )
    run_id = _require_nonempty_text(data["run_id"], label="run_id")
    run_inputs = _run_inputs_from_dict(data["run_inputs"])
    result = _video_result_from_dict(data["result"])
    return VideoStructuralOrientationSnapshot(
        schema_version=schema_version,
        sample_id=sample_id,
        run_id=run_id,
        run_inputs=run_inputs,
        result=result,
    )


def _run_inputs_from_dict(payload: Any) -> VideoStructuralOrientationRunInputs:
    data = _require_mapping(payload, label="run_inputs")
    _require_exact_keys(data, _RUN_INPUT_KEYS, label="run_inputs")
    source = _require_mapping(data["source_identity"], label="source_identity")
    _require_exact_keys(source, _SOURCE_IDENTITY_KEYS, label="source_identity")
    source_path = _require_nonempty_text(source["path"], label="source_identity.path")
    source_filename = _require_text(source["filename"], label="source_identity.filename")
    orientation = _orientation_from_dict(data["orientation"])
    crop = _crop_from_dict(data["effective_oriented_crop"])
    nucleus = _optional_nucleus_from_dict(data["nucleus_reference"])
    cell_region = None
    if data["cell_region"] is not None:
        cell_region = CellRegion.from_dict(
            _require_mapping(data["cell_region"], label="cell_region")
        )
    cutoff = None
    if data["cutoff_boundary"] is not None:
        cutoff = CutoffBoundary.from_dict(
            _require_mapping(data["cutoff_boundary"], label="cutoff_boundary")
        )
    cutoff_y_crop_px = _optional_finite_float(
        data["cutoff_y_crop_px"],
        label="cutoff_y_crop_px",
    )
    expected_cutoff_y = None if cutoff is None else float(cutoff.to_crop_local(crop))
    if cutoff_y_crop_px != expected_cutoff_y:
        raise VideoStructuralOrientationDraftCorruptError(
            "cutoff_y_crop_px does not match cutoff_boundary and crop."
        )
    valid_mask = _mask_from_dict(data["valid_mask"], crop=crop)
    settings = _settings_from_dict(data["settings"])
    algorithm = _require_nonempty_text(data["algorithm"], label="algorithm")
    algorithm_version = _require_int(
        data["algorithm_version"],
        label="algorithm_version",
    )
    if algorithm_version < 1:
        raise VideoStructuralOrientationDraftCorruptError(
            "algorithm_version must be a positive integer."
        )
    return VideoStructuralOrientationRunInputs(
        source_identity=VideoStructuralOrientationSourceIdentity(
            path=source_path,
            filename=source_filename,
        ),
        orientation=orientation,
        effective_oriented_crop=crop,
        nucleus_xy_px=nucleus,
        cell_region=cell_region,
        cutoff_boundary=cutoff,
        valid_mask=valid_mask,
        settings=settings,
        algorithm=algorithm,
        algorithm_version=algorithm_version,
    )


def _orientation_from_dict(payload: Any) -> OrientationState:
    data = _require_mapping(payload, label="orientation")
    _require_exact_keys(data, _ORIENTATION_KEYS, label="orientation")
    steps = data["manual_rotation_steps"]
    if not isinstance(steps, list) or any(not isinstance(step, str) for step in steps):
        raise VideoStructuralOrientationDraftCorruptError(
            "orientation.manual_rotation_steps must be a list of strings."
        )
    return OrientationState(
        rotation_angle_degrees=_require_finite_float(
            data["rotation_angle_degrees"],
            label="orientation.rotation_angle_degrees",
        ),
        flipped_180=_require_bool(data["flipped_180"], label="orientation.flipped_180"),
        mirror_y_axis=_require_bool(
            data["mirror_y_axis"],
            label="orientation.mirror_y_axis",
        ),
        manual_rotation_steps=list(steps),
    )


def _crop_from_dict(payload: Any) -> RectROI:
    data = _require_mapping(payload, label="effective_oriented_crop")
    _require_exact_keys(data, _CROP_KEYS, label="effective_oriented_crop")
    crop = RectROI(
        _require_int(data["x"], label="effective_oriented_crop.x"),
        _require_int(data["y"], label="effective_oriented_crop.y"),
        _require_int(data["width"], label="effective_oriented_crop.width"),
        _require_int(data["height"], label="effective_oriented_crop.height"),
    )
    if crop.width <= 0 or crop.height <= 0:
        raise VideoStructuralOrientationDraftCorruptError(
            "effective_oriented_crop width and height must be positive."
        )
    return crop


def _optional_nucleus_from_dict(payload: Any) -> tuple[float, float] | None:
    if payload is None:
        return None
    data = _require_mapping(payload, label="nucleus_reference")
    _require_exact_keys(data, _NUCLEUS_KEYS, label="nucleus_reference")
    space = _require_text(data["coordinate_space"], label="nucleus_reference.coordinate_space")
    if space != COORDINATE_SPACE_CROP_LOCAL_PIXELS:
        raise VideoStructuralOrientationDraftCorruptError(
            "nucleus_reference must use crop_local_pixels."
        )
    x = _require_finite_float(data["x_px"], label="nucleus_reference.x_px")
    y = _require_finite_float(data["y_px"], label="nucleus_reference.y_px")
    return (x, y)


def _mask_from_dict(payload: Any, *, crop: RectROI) -> np.ndarray | None:
    if payload is None:
        return None
    data = _require_mapping(payload, label="valid_mask")
    _require_exact_keys(data, _MASK_KEYS, label="valid_mask")
    shape = data["shape"]
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(not isinstance(item, int) or isinstance(item, bool) for item in shape)
    ):
        raise VideoStructuralOrientationDraftCorruptError(
            "valid_mask.shape must be two integers."
        )
    height, width = int(shape[0]), int(shape[1])
    if (height, width) != (int(crop.height), int(crop.width)):
        raise VideoStructuralOrientationDraftCorruptError(
            "valid_mask shape does not match the effective crop."
        )
    values = data["values"]
    if not isinstance(values, list) or len(values) != height:
        raise VideoStructuralOrientationDraftCorruptError(
            "valid_mask.values row count does not match shape."
        )
    rows: list[list[bool]] = []
    for row in values:
        if not isinstance(row, list) or len(row) != width:
            raise VideoStructuralOrientationDraftCorruptError(
                "valid_mask.values column count does not match shape."
            )
        parsed_row: list[bool] = []
        for item in row:
            parsed_row.append(_require_bool(item, label="valid_mask.values"))
        rows.append(parsed_row)
    return np.asarray(rows, dtype=np.bool_)


def _settings_from_dict(payload: Any) -> StructuralOrientationSettings:
    data = _require_mapping(payload, label="settings")
    _require_exact_keys(data, _SETTINGS_KEYS, label="settings")
    try:
        return StructuralOrientationSettings(
            threshold_percentile=_require_finite_float(
                data["threshold_percentile"],
                label="settings.threshold_percentile",
            ),
            tensor_window_size_px=_require_int(
                data["tensor_window_size_px"],
                label="settings.tensor_window_size_px",
            ),
            sample_spacing_px=_require_int(
                data["sample_spacing_px"],
                label="settings.sample_spacing_px",
            ),
            minimum_coherence=_require_finite_float(
                data["minimum_coherence"],
                label="settings.minimum_coherence",
            ),
            minimum_measurements=_require_int(
                data["minimum_measurements"],
                label="settings.minimum_measurements",
            ),
        )
    except ValueError as exc:
        raise VideoStructuralOrientationDraftCorruptError(str(exc)) from exc


def _video_result_from_dict(payload: Any) -> VideoStructuralOrientationResult:
    data = _require_mapping(payload, label="result")
    _require_exact_keys(data, _RESULT_KEYS, label="result")
    outcomes_data = data["frame_outcomes"]
    if not isinstance(outcomes_data, list):
        raise VideoStructuralOrientationDraftCorruptError(
            "result.frame_outcomes must be a list."
        )
    outcomes = tuple(_frame_outcome_from_dict(item) for item in outcomes_data)
    reported = data["reported_frame_count"]
    reported_frame_count = (
        None
        if reported is None
        else _require_int(reported, label="reported_frame_count")
    )
    if reported_frame_count is not None and reported_frame_count < 0:
        raise VideoStructuralOrientationDraftCorruptError(
            "reported_frame_count must be non-negative when present."
        )
    status = _require_nonempty_text(
        data["terminal_decoding_status"],
        label="terminal_decoding_status",
    )
    if status not in KNOWN_TERMINAL_DECODING_STATUSES:
        raise VideoStructuralOrientationDraftCorruptError(
            f"Unsupported terminal_decoding_status: {status!r}."
        )
    decoded_frame_count = _require_int(
        data["decoded_frame_count"],
        label="decoded_frame_count",
    )
    valid_count = _require_int(
        data["scientifically_valid_frame_count"],
        label="scientifically_valid_frame_count",
    )
    if decoded_frame_count < 0 or valid_count < 0:
        raise VideoStructuralOrientationDraftCorruptError(
            "Frame counts must be non-negative."
        )
    return VideoStructuralOrientationResult(
        sample_id=_require_text(data["sample_id"], label="result.sample_id"),
        frame_outcomes=outcomes,
        reported_frame_count=reported_frame_count,
        decoded_frame_count=decoded_frame_count,
        scientifically_valid_frame_count=valid_count,
        terminal_decoding_status=status,
        terminal_decoding_reason=_require_text(
            data["terminal_decoding_reason"],
            label="terminal_decoding_reason",
        ),
        failure_reason=_require_text(data["failure_reason"], label="failure_reason"),
    )


def _frame_outcome_from_dict(payload: Any) -> VideoStructuralFrameOutcome:
    data = _require_mapping(payload, label="frame_outcome")
    _require_exact_keys(data, _FRAME_OUTCOME_KEYS, label="frame_outcome")
    frame_index = _require_int(data["frame_index"], label="frame_index")
    if frame_index < 0:
        raise VideoStructuralOrientationDraftCorruptError(
            "frame_index must be a non-negative integer."
        )
    result = None
    if data["result"] is not None:
        result = _frame_result_from_dict(data["result"])
    return VideoStructuralFrameOutcome(
        frame_index=frame_index,
        method_eligible=_require_bool(data["method_eligible"], label="method_eligible"),
        decoded=_require_bool(data["decoded"], label="decoded"),
        scientifically_valid=_require_bool(
            data["scientifically_valid"],
            label="scientifically_valid",
        ),
        result=result,
        failure_reason=_require_text(data["failure_reason"], label="failure_reason"),
        exclusion_reason=_require_text(
            data["exclusion_reason"],
            label="exclusion_reason",
        ),
    )


def _frame_result_from_dict(payload: Any) -> StructuralOrientationResult:
    data = _require_mapping(payload, label="frame_result")
    _require_exact_keys(data, _FRAME_RESULT_KEYS, label="frame_result")
    measurements_data = data["measurements"]
    if not isinstance(measurements_data, list):
        raise VideoStructuralOrientationDraftCorruptError(
            "measurements must be a list."
        )
    measurements = [_measurement_from_dict(item) for item in measurements_data]
    measurement_count = _require_int(
        data["measurement_count"],
        label="measurement_count",
    )
    if measurement_count != len(measurements):
        raise VideoStructuralOrientationDraftCorruptError(
            "measurement_count does not match measurements."
        )
    nucleus = _optional_nucleus_from_dict(data["nucleus_reference"])
    return StructuralOrientationResult(
        has_valid_result=_require_bool(
            data["has_valid_result"],
            label="has_valid_result",
        ),
        failure_reason=_require_text(data["failure_reason"], label="failure_reason"),
        sample_id=_require_text(data["sample_id"], label="frame_result.sample_id"),
        reference_frame_index=_require_int(
            data["reference_frame_index"],
            label="reference_frame_index",
        ),
        nucleus_reference_xy_px=nucleus,
        settings=_settings_from_dict(data["settings"]),
        measurements=measurements,
        mean_angle_relative_nucleus_deg=_optional_finite_float(
            data["mean_angle_relative_nucleus_deg"],
            label="mean_angle_relative_nucleus_deg",
        ),
        median_angle_relative_nucleus_deg=_optional_finite_float(
            data["median_angle_relative_nucleus_deg"],
            label="median_angle_relative_nucleus_deg",
        ),
        std_angle_relative_nucleus_deg=_optional_finite_float(
            data["std_angle_relative_nucleus_deg"],
            label="std_angle_relative_nucleus_deg",
        ),
        mean_coherence=_optional_finite_float(
            data["mean_coherence"],
            label="mean_coherence",
        ),
        valid_pixel_count=_require_int(
            data["valid_pixel_count"],
            label="valid_pixel_count",
        ),
        foreground_pixel_count=_require_int(
            data["foreground_pixel_count"],
            label="foreground_pixel_count",
        ),
        analysis_timestamp_utc=_require_text(
            data["analysis_timestamp_utc"],
            label="analysis_timestamp_utc",
        ),
        analysis_run_id=_require_text(
            data["analysis_run_id"],
            label="analysis_run_id",
        ),
    )


def _measurement_from_dict(payload: Any) -> FilamentOrientationMeasurement:
    data = _require_mapping(payload, label="measurement")
    _require_exact_keys(data, _MEASUREMENT_KEYS, label="measurement")
    return FilamentOrientationMeasurement(
        x_px=_require_finite_float(data["x_px"], label="measurement.x_px"),
        y_px=_require_finite_float(data["y_px"], label="measurement.y_px"),
        angle_relative_nucleus_deg=_require_finite_float(
            data["angle_relative_nucleus_deg"],
            label="measurement.angle_relative_nucleus_deg",
        ),
        local_orientation_deg=_require_finite_float(
            data["local_orientation_deg"],
            label="measurement.local_orientation_deg",
        ),
        coherence=_require_finite_float(
            data["coherence"],
            label="measurement.coherence",
        ),
    )


def _validate_snapshot_types(snapshot: VideoStructuralOrientationSnapshot) -> None:
    _require_save_int(snapshot.schema_version, label="schema_version")
    _require_save_text(snapshot.sample_id, label="sample_id")
    _require_save_text(snapshot.run_id, label="run_id")
    run_inputs = snapshot.run_inputs
    _require_save_text(run_inputs.source_identity.path, label="source_identity.path")
    _require_save_text(
        run_inputs.source_identity.filename,
        label="source_identity.filename",
    )
    orientation = run_inputs.orientation
    _require_save_finite_number(
        orientation.rotation_angle_degrees,
        label="orientation.rotation_angle_degrees",
    )
    _require_save_bool(orientation.flipped_180, label="orientation.flipped_180")
    _require_save_bool(orientation.mirror_y_axis, label="orientation.mirror_y_axis")
    if not isinstance(orientation.manual_rotation_steps, list) or any(
        not isinstance(step, str) for step in orientation.manual_rotation_steps
    ):
        raise VideoStructuralOrientationPersistenceError(
            "orientation.manual_rotation_steps must be a list of strings."
        )
    crop = run_inputs.effective_oriented_crop
    _require_save_int(crop.x, label="effective_oriented_crop.x")
    _require_save_int(crop.y, label="effective_oriented_crop.y")
    _require_save_int(crop.width, label="effective_oriented_crop.width")
    _require_save_int(crop.height, label="effective_oriented_crop.height")
    if run_inputs.nucleus_xy_px is not None:
        if (
            not isinstance(run_inputs.nucleus_xy_px, tuple)
            or len(run_inputs.nucleus_xy_px) != 2
        ):
            raise VideoStructuralOrientationPersistenceError(
                "nucleus_xy_px must be a pair of finite coordinates."
            )
        _require_save_finite_number(
            run_inputs.nucleus_xy_px[0],
            label="nucleus_xy_px.x",
        )
        _require_save_finite_number(
            run_inputs.nucleus_xy_px[1],
            label="nucleus_xy_px.y",
        )
    if run_inputs.cell_region is not None and not isinstance(
        run_inputs.cell_region, CellRegion
    ):
        raise VideoStructuralOrientationPersistenceError(
            "cell_region must be a CellRegion or null."
        )
    if run_inputs.cutoff_boundary is not None and not isinstance(
        run_inputs.cutoff_boundary, CutoffBoundary
    ):
        raise VideoStructuralOrientationPersistenceError(
            "cutoff_boundary must be a CutoffBoundary or null."
        )
    if run_inputs.valid_mask is not None and not isinstance(
        run_inputs.valid_mask, np.ndarray
    ):
        raise VideoStructuralOrientationPersistenceError(
            "valid_mask must be a numpy array or null."
        )
    if not isinstance(run_inputs.settings, StructuralOrientationSettings):
        raise VideoStructuralOrientationPersistenceError(
            "settings must be StructuralOrientationSettings."
        )
    _require_save_text(run_inputs.algorithm, label="algorithm")
    _require_save_int(run_inputs.algorithm_version, label="algorithm_version")
    result = snapshot.result
    _require_save_text(result.sample_id, label="result.sample_id")
    if result.reported_frame_count is not None:
        _require_save_int(result.reported_frame_count, label="reported_frame_count")
    _require_save_int(result.decoded_frame_count, label="decoded_frame_count")
    _require_save_int(
        result.scientifically_valid_frame_count,
        label="scientifically_valid_frame_count",
    )
    _require_save_text(
        result.terminal_decoding_status,
        label="terminal_decoding_status",
    )
    _require_save_text(
        result.terminal_decoding_reason,
        label="terminal_decoding_reason",
    )
    _require_save_text(result.failure_reason, label="failure_reason")
    if not isinstance(result.frame_outcomes, tuple):
        raise VideoStructuralOrientationPersistenceError(
            "frame_outcomes must be a tuple."
        )
    for outcome in result.frame_outcomes:
        _require_save_int(outcome.frame_index, label="frame_index")
        _require_save_bool(outcome.method_eligible, label="method_eligible")
        _require_save_bool(outcome.decoded, label="decoded")
        _require_save_bool(outcome.scientifically_valid, label="scientifically_valid")
        _require_save_text(outcome.failure_reason, label="failure_reason")
        _require_save_text(outcome.exclusion_reason, label="exclusion_reason")
        if outcome.result is None:
            continue
        frame_result = outcome.result
        _require_save_bool(frame_result.has_valid_result, label="has_valid_result")
        _require_save_text(frame_result.failure_reason, label="failure_reason")
        _require_save_text(frame_result.sample_id, label="frame_result.sample_id")
        _require_save_int(
            frame_result.reference_frame_index,
            label="reference_frame_index",
        )
        _require_save_int(frame_result.valid_pixel_count, label="valid_pixel_count")
        _require_save_int(
            frame_result.foreground_pixel_count,
            label="foreground_pixel_count",
        )
        _require_save_text(
            frame_result.analysis_timestamp_utc,
            label="analysis_timestamp_utc",
        )
        _require_save_text(frame_result.analysis_run_id, label="analysis_run_id")


def _validate_snapshot_consistency(snapshot: VideoStructuralOrientationSnapshot) -> None:
    if snapshot.schema_version != SNAPSHOT_SCHEMA_VERSION:
        raise VideoStructuralOrientationPersistenceError(
            f"Unsupported video orientation snapshot version: {snapshot.schema_version}."
        )
    if snapshot.result.sample_id != snapshot.sample_id:
        raise VideoStructuralOrientationPersistenceError(
            "Result sample_id does not match snapshot sample_id."
        )
    run_inputs = snapshot.run_inputs
    _require_nonempty_text(run_inputs.source_identity.path, label="source_identity.path")
    _require_nonempty_text(run_inputs.algorithm, label="algorithm")
    if run_inputs.algorithm_version < 1:
        raise VideoStructuralOrientationPersistenceError(
            "algorithm_version must be a positive integer."
        )
    if run_inputs.nucleus_xy_px is not None:
        x, y = run_inputs.nucleus_xy_px
        if not math.isfinite(float(x)) or not math.isfinite(float(y)):
            raise VideoStructuralOrientationPersistenceError(
                "Nucleus coordinates must be finite."
            )
    crop = run_inputs.effective_oriented_crop
    if crop.width <= 0 or crop.height <= 0:
        raise VideoStructuralOrientationPersistenceError(
            "effective_oriented_crop width and height must be positive."
        )
    if run_inputs.cutoff_boundary is not None and not math.isfinite(
        float(run_inputs.cutoff_boundary.y)
    ):
        raise VideoStructuralOrientationPersistenceError(
            "cutoff_boundary y must be finite."
        )
    if run_inputs.valid_mask is not None:
        mask = np.asarray(run_inputs.valid_mask)
        if mask.ndim != 2 or mask.shape != (int(crop.height), int(crop.width)):
            raise VideoStructuralOrientationPersistenceError(
                "valid_mask shape does not match the effective crop."
            )
        if run_inputs.cell_region is not None or run_inputs.cutoff_boundary is not None:
            expected_mask = valid_mask_crop_local(
                crop,
                cell_region=run_inputs.cell_region,
                cutoff=run_inputs.cutoff_boundary,
            )
            if not np.array_equal(mask.astype(bool), expected_mask.astype(bool)):
                raise VideoStructuralOrientationPersistenceError(
                    "valid_mask does not match cell_region and cutoff provenance."
                )
    elif run_inputs.cell_region is not None or run_inputs.cutoff_boundary is not None:
        raise VideoStructuralOrientationPersistenceError(
            "Region or cutoff provenance requires an exact valid_mask snapshot."
        )

    result = snapshot.result
    status = result.terminal_decoding_status
    if status not in KNOWN_TERMINAL_DECODING_STATUSES:
        raise VideoStructuralOrientationPersistenceError(
            f"Unsupported terminal_decoding_status: {status!r}."
        )
    seen: set[int] = set()
    decoded = 0
    valid = 0
    indices: list[int] = []
    for outcome in result.frame_outcomes:
        if outcome.frame_index in seen:
            raise VideoStructuralOrientationPersistenceError(
                "Duplicate frame indices are not allowed."
            )
        if outcome.frame_index < 0:
            raise VideoStructuralOrientationPersistenceError(
                "Frame index must be a non-negative integer."
            )
        seen.add(outcome.frame_index)
        indices.append(outcome.frame_index)
        if outcome.decoded:
            decoded += 1
        if outcome.scientifically_valid:
            valid += 1
        if outcome.method_eligible and not outcome.decoded:
            raise VideoStructuralOrientationPersistenceError(
                "Method-eligible frames must be decoded."
            )
        if outcome.scientifically_valid and (
            not outcome.decoded or not outcome.method_eligible
        ):
            raise VideoStructuralOrientationPersistenceError(
                "Scientifically valid frames must be decoded and method-eligible."
            )
        if outcome.scientifically_valid and (
            outcome.result is None or not outcome.result.has_valid_result
        ):
            raise VideoStructuralOrientationPersistenceError(
                "Scientifically valid frames must carry a valid per-frame result."
            )
        if outcome.result is not None:
            _validate_frame_result(
                outcome,
                sample_id=snapshot.sample_id,
                run_inputs=run_inputs,
            )
    if result.decoded_frame_count != decoded:
        raise VideoStructuralOrientationPersistenceError(
            "decoded_frame_count does not match decoded frame outcomes."
        )
    if result.scientifically_valid_frame_count != valid:
        raise VideoStructuralOrientationPersistenceError(
            "scientifically_valid_frame_count does not match valid frame outcomes."
        )
    if status == DECODE_STATUS_COMPLETE:
        reported = result.reported_frame_count
        if reported is None or reported <= 0:
            raise VideoStructuralOrientationPersistenceError(
                "complete decoding requires a positive reported frame count."
            )
        if reported != result.decoded_frame_count:
            raise VideoStructuralOrientationPersistenceError(
                "complete decoding requires reported count to match decoded count."
            )
        if indices != list(range(reported)):
            raise VideoStructuralOrientationPersistenceError(
                "complete decoding requires contiguous zero-based frame indices."
            )
        if any(not outcome.decoded for outcome in result.frame_outcomes):
            raise VideoStructuralOrientationPersistenceError(
                "complete decoding requires every frame to be decoded."
            )


def _validate_frame_result(
    outcome: VideoStructuralFrameOutcome,
    *,
    sample_id: str,
    run_inputs: VideoStructuralOrientationRunInputs,
) -> None:
    result = outcome.result
    assert result is not None
    if result.sample_id != sample_id:
        raise VideoStructuralOrientationPersistenceError(
            "Per-frame sample_id does not match snapshot sample_id."
        )
    if result.reference_frame_index != outcome.frame_index:
        raise VideoStructuralOrientationPersistenceError(
            "Per-frame reference_frame_index does not match frame_index."
        )
    if result.settings != run_inputs.settings:
        raise VideoStructuralOrientationPersistenceError(
            "Per-frame settings do not match run inputs."
        )
    if result.nucleus_reference_xy_px != run_inputs.nucleus_xy_px:
        raise VideoStructuralOrientationPersistenceError(
            "Per-frame nucleus does not match run inputs."
        )
    if result.has_valid_result != outcome.scientifically_valid:
        raise VideoStructuralOrientationPersistenceError(
            "Per-frame scientific validity is inconsistent."
        )
    for value in (
        result.mean_angle_relative_nucleus_deg,
        result.median_angle_relative_nucleus_deg,
        result.std_angle_relative_nucleus_deg,
        result.mean_coherence,
    ):
        if value is not None and not math.isfinite(float(value)):
            raise VideoStructuralOrientationPersistenceError(
                "Per-frame summary values must be finite."
            )
    for measurement in result.measurements:
        for value in (
            measurement.x_px,
            measurement.y_px,
            measurement.angle_relative_nucleus_deg,
            measurement.local_orientation_deg,
            measurement.coherence,
        ):
            if not math.isfinite(float(value)):
                raise VideoStructuralOrientationPersistenceError(
                    "Per-frame measurements must be finite."
                )


def _require_mapping(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise VideoStructuralOrientationDraftCorruptError(f"{label} must be an object.")
    return value


def _require_exact_keys(
    data: dict[str, Any],
    expected: frozenset[str],
    *,
    label: str,
) -> None:
    keys = frozenset(data)
    if keys != expected:
        raise VideoStructuralOrientationDraftCorruptError(
            f"{label} keys are incomplete or unsupported."
        )


def _require_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise VideoStructuralOrientationDraftCorruptError(f"{label} must be a string.")
    return value


def _require_nonempty_text(value: Any, *, label: str) -> str:
    text = _require_text(value, label=label)
    if not text:
        raise VideoStructuralOrientationPersistenceError(f"{label} must be non-empty.")
    return text


def _require_bool(value: Any, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise VideoStructuralOrientationDraftCorruptError(f"{label} must be a boolean.")
    return value


def _require_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise VideoStructuralOrientationDraftCorruptError(
            f"{label} must be an integer."
        )
    return value


def _require_finite_float(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VideoStructuralOrientationDraftCorruptError(
            f"{label} must be a finite number."
        )
    number = float(value)
    if not math.isfinite(number):
        raise VideoStructuralOrientationDraftCorruptError(
            f"{label} must be a finite number."
        )
    return number


def _optional_finite_float(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    return _require_finite_float(value, label=label)


def _require_save_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise VideoStructuralOrientationPersistenceError(f"{label} must be a string.")
    return value


def _require_save_bool(value: Any, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise VideoStructuralOrientationPersistenceError(f"{label} must be a boolean.")
    return value


def _require_save_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise VideoStructuralOrientationPersistenceError(f"{label} must be an integer.")
    return value


def _require_save_finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VideoStructuralOrientationPersistenceError(
            f"{label} must be a finite number."
        )
    number = float(value)
    if not math.isfinite(number):
        raise VideoStructuralOrientationPersistenceError(
            f"{label} must be a finite number."
        )
    return number
