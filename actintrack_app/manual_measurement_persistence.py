"""Versioned atomic per-sample manual measurement snapshots."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from actintrack_app.manual_measurement_run import ManualMeasurementRunInputs
from actintrack_app.manual_measurements import (
    ManualCoverageRow,
    ManualFilamentFrameResult,
    ManualFrameSummary,
    ManualLocalMeasurement,
    ManualTrackSummary,
    ManualVideoMeasurementResult,
    ManualVideoSummary,
)
from actintrack_app.manual_tracks import _require_safe_id
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.sample_load_reads import (
    cached_sample_load_read,
    file_identity,
    invalidate_sample_load_read,
    store_sample_load_read,
)
from actintrack_app.schema_compat import draft_manual_measurements_path
from actintrack_app.utils import METADATA_DIR

SNAPSHOT_SCHEMA_VERSION = 1
SNAPSHOT_KIND = "manual_measurements"


class ManualMeasurementPersistenceError(ValueError):
    """Raised when a manual measurement snapshot cannot be saved or loaded."""


class ManualMeasurementDraftCorruptError(ManualMeasurementPersistenceError):
    """Raised when a snapshot exists but cannot be trusted."""


@dataclass(frozen=True)
class ManualMeasurementSnapshot:
    schema_version: int
    sample_id: str
    run_id: str
    run_inputs: ManualMeasurementRunInputs
    result: ManualVideoMeasurementResult


def save_manual_measurement_snapshot(
    root: Path,
    sample_id: str,
    result: ManualVideoMeasurementResult,
    *,
    run_id: str,
    run_inputs: ManualMeasurementRunInputs,
) -> Path:
    sid = _safe_sample_id(sample_id)
    snapshot = ManualMeasurementSnapshot(
        schema_version=SNAPSHOT_SCHEMA_VERSION,
        sample_id=sid,
        run_id=_require_text(run_id, label="run_id"),
        run_inputs=run_inputs,
        result=result,
    )
    payload = _snapshot_to_dict(snapshot)
    parsed = _snapshot_from_dict(payload, expected_sample_id=sid)
    path = _resolved_draft_path(root, sid)
    _atomic_write_json(path, _snapshot_to_dict(parsed))
    invalidate_sample_load_read("manual_measurement_snapshot", path)
    return path


def load_manual_measurement_snapshot(
    root: Path,
    sample_id: str,
) -> ManualMeasurementSnapshot | None:
    sid = _safe_sample_id(sample_id)
    path = _resolved_draft_path(root, sid)
    hit, cached = cached_sample_load_read("manual_measurement_snapshot", path)
    if hit:
        return cached
    expected_identity = file_identity(path)
    if not path.is_file():
        store_sample_load_read(
            "manual_measurement_snapshot",
            path,
            None,
            expected_identity=expected_identity,
        )
        return None
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManualMeasurementDraftCorruptError(
            f"Manual measurement snapshot could not be read: {path}"
        ) from exc
    try:
        snapshot = _snapshot_from_dict(payload, expected_sample_id=sid)
    except ManualMeasurementDraftCorruptError:
        raise
    except (TypeError, ValueError, KeyError) as exc:
        raise ManualMeasurementDraftCorruptError(str(exc)) from exc
    store_sample_load_read(
        "manual_measurement_snapshot",
        path,
        snapshot,
        expected_identity=expected_identity,
    )
    return snapshot


def delete_manual_measurement_snapshot(root: Path, sample_id: str) -> None:
    path = draft_manual_measurements_path(root, sample_id)
    if path.is_file():
        path.unlink()
    invalidate_sample_load_read("manual_measurement_snapshot", path)


def _snapshot_to_dict(snapshot: ManualMeasurementSnapshot) -> dict[str, Any]:
    inputs = snapshot.run_inputs
    return {
        "schema_version": snapshot.schema_version,
        "kind": SNAPSHOT_KIND,
        "sample_id": snapshot.sample_id,
        "run_id": snapshot.run_id,
        "run_inputs": {
            "source_identity": {
                "path": inputs.source_path,
                "filename": inputs.source_filename,
            },
            "source_frame_count": inputs.source_frame_count,
            "raw_width": inputs.raw_width,
            "raw_height": inputs.raw_height,
            "orientation": inputs.orientation.as_dict(),
            "nucleus_xy_oriented": list(inputs.nucleus_xy_oriented),
            "nucleus_xy_raw": list(inputs.nucleus_xy_raw),
            "spacing_value": inputs.spacing_value,
            "spacing_unit": inputs.spacing_unit,
            "microns_per_pixel": inputs.microns_per_pixel,
            "restrict_to_analysis_region": inputs.restrict_to_analysis_region,
            "crop": None if inputs.crop is None else inputs.crop.as_dict(),
            "geometry_fingerprint": _jsonify(inputs.geometry_fingerprint),
            "valid_mask": _mask_to_dict(inputs.valid_mask),
        },
        "result": _result_to_dict(snapshot.result),
    }


def _snapshot_from_dict(
    payload: Any,
    *,
    expected_sample_id: str,
) -> ManualMeasurementSnapshot:
    data = _require_mapping(payload, label="snapshot")
    if data.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise ManualMeasurementDraftCorruptError("Unsupported manual measurement schema.")
    if data.get("kind") != SNAPSHOT_KIND:
        raise ManualMeasurementDraftCorruptError("Manual measurement snapshot kind is invalid.")
    sample_id = _safe_sample_id(str(data.get("sample_id", "")))
    if sample_id != expected_sample_id:
        raise ManualMeasurementDraftCorruptError("Snapshot sample_id does not match.")
    inputs = _inputs_from_dict(data.get("run_inputs"), sample_id=sample_id)
    result = _result_from_dict(data.get("result"), sample_id=sample_id)
    return ManualMeasurementSnapshot(
        schema_version=SNAPSHOT_SCHEMA_VERSION,
        sample_id=sample_id,
        run_id=_require_text(data.get("run_id"), label="run_id"),
        run_inputs=inputs,
        result=result,
    )


def _inputs_from_dict(payload: Any, *, sample_id: str) -> ManualMeasurementRunInputs:
    data = _require_mapping(payload, label="run_inputs")
    identity = _require_mapping(data.get("source_identity"), label="source_identity")
    crop_payload = data.get("crop")
    crop = None if crop_payload in (None, "") else RectROI.from_dict(crop_payload)
    mask = _mask_from_dict(data.get("valid_mask"))
    fingerprint = data.get("geometry_fingerprint")
    if not isinstance(fingerprint, list):
        raise ManualMeasurementDraftCorruptError("geometry_fingerprint must be a list.")
    return ManualMeasurementRunInputs(
        sample_id=sample_id,
        source_path=_require_text(identity.get("path"), label="source path"),
        source_filename=_require_text(identity.get("filename"), label="source filename"),
        source_frame_count=_require_positive_int(
            data.get("source_frame_count"), label="source_frame_count"
        ),
        raw_width=_require_positive_int(data.get("raw_width"), label="raw_width"),
        raw_height=_require_positive_int(data.get("raw_height"), label="raw_height"),
        orientation=OrientationState.from_dict(data.get("orientation") or {}),
        nucleus_xy_oriented=_xy(data.get("nucleus_xy_oriented"), label="nucleus_xy_oriented"),
        nucleus_xy_raw=_xy(data.get("nucleus_xy_raw"), label="nucleus_xy_raw"),
        spacing_value=_require_positive_float(data.get("spacing_value"), label="spacing_value"),
        spacing_unit=_require_text(data.get("spacing_unit"), label="spacing_unit"),
        microns_per_pixel=_optional_float(data.get("microns_per_pixel")),
        restrict_to_analysis_region=bool(data.get("restrict_to_analysis_region")),
        crop=crop,
        geometry_fingerprint=_tupleize(fingerprint),
        valid_mask=mask,
    )


def _result_to_dict(result: ManualVideoMeasurementResult) -> dict[str, Any]:
    return {
        "sample_id": result.sample_id,
        "source_frame_count": result.source_frame_count,
        "spacing_px": result.spacing_px,
        "nucleus_xy_raw": list(result.nucleus_xy_raw),
        "filament_frames": [_filament_to_dict(item) for item in result.filament_frames],
        "coverage": [
            {
                "track_id": row.track_id,
                "frame_index": row.frame_index,
                "status": row.status,
                "reason": row.reason,
            }
            for row in result.coverage
        ],
        "frames": [
            {
                "frame_index": item.frame_index,
                "pooled_median_deg": item.pooled_median_deg,
                "equal_filament_median_deg": item.equal_filament_median_deg,
                "contributing_track_ids": list(item.contributing_track_ids),
                "accepted_local_count": item.accepted_local_count,
            }
            for item in result.frames
        ],
        "tracks": [
            {
                "track_id": item.track_id,
                "pooled_median_deg": item.pooled_median_deg,
                "equal_frame_median_deg": item.equal_frame_median_deg,
                "contributing_frame_indices": list(item.contributing_frame_indices),
                "accepted_local_count": item.accepted_local_count,
            }
            for item in result.tracks
        ],
        "video": {
            "pooled_median_deg": result.video.pooled_median_deg,
            "equal_filament_hierarchy_median_deg": result.video.equal_filament_hierarchy_median_deg,
            "equal_frame_hierarchy_median_deg": result.video.equal_frame_hierarchy_median_deg,
            "contributing_frame_indices": list(result.video.contributing_frame_indices),
            "contributing_track_ids": list(result.video.contributing_track_ids),
            "accepted_local_count": result.video.accepted_local_count,
        },
        "selected_track_ids": list(result.selected_track_ids),
        "frame_start": result.frame_start,
        "frame_end": result.frame_end,
    }


def _result_from_dict(payload: Any, *, sample_id: str) -> ManualVideoMeasurementResult:
    data = _require_mapping(payload, label="result")
    if str(data.get("sample_id")) != sample_id:
        raise ManualMeasurementDraftCorruptError("Result sample_id does not match.")
    video = _require_mapping(data.get("video"), label="video")
    return ManualVideoMeasurementResult(
        sample_id=sample_id,
        source_frame_count=_require_positive_int(
            data.get("source_frame_count"), label="result.source_frame_count"
        ),
        spacing_px=_require_positive_float(data.get("spacing_px"), label="spacing_px"),
        nucleus_xy_raw=_xy(data.get("nucleus_xy_raw"), label="result.nucleus_xy_raw"),
        filament_frames=tuple(
            _filament_from_dict(item) for item in _require_list(data.get("filament_frames"))
        ),
        coverage=tuple(_coverage_from_dict(item) for item in _require_list(data.get("coverage"))),
        frames=tuple(_frame_from_dict(item) for item in _require_list(data.get("frames"))),
        tracks=tuple(_track_from_dict(item) for item in _require_list(data.get("tracks"))),
        video=ManualVideoSummary(
            pooled_median_deg=_optional_float(video.get("pooled_median_deg")),
            equal_filament_hierarchy_median_deg=_optional_float(
                video.get("equal_filament_hierarchy_median_deg")
            ),
            equal_frame_hierarchy_median_deg=_optional_float(
                video.get("equal_frame_hierarchy_median_deg")
            ),
            contributing_frame_indices=tuple(
                int(value) for value in _require_list(video.get("contributing_frame_indices"))
            ),
            contributing_track_ids=tuple(
                str(value) for value in _require_list(video.get("contributing_track_ids"))
            ),
            accepted_local_count=int(video.get("accepted_local_count", 0)),
        ),
        selected_track_ids=tuple(
            str(value) for value in _require_list(data.get("selected_track_ids"))
        ),
        frame_start=int(data.get("frame_start", 0)),
        frame_end=int(data.get("frame_end", 0)),
    )


def _filament_to_dict(item: ManualFilamentFrameResult) -> dict[str, Any]:
    return {
        "track_id": item.track_id,
        "track_name": item.track_name,
        "frame_index": item.frame_index,
        "status": item.status,
        "measured": item.measured,
        "locals": [
            {
                "track_id": sample.track_id,
                "frame_index": sample.frame_index,
                "sample_index": sample.sample_index,
                "s_px": sample.s_px,
                "x_px": sample.x_px,
                "y_px": sample.y_px,
                "tangent_xy": None if sample.tangent_xy is None else list(sample.tangent_xy),
                "local_orientation_deg": sample.local_orientation_deg,
                "angle_relative_nucleus_deg": sample.angle_relative_nucleus_deg,
                "included": sample.included,
                "exclusion_reason": sample.exclusion_reason,
            }
            for sample in item.locals
        ],
        "accepted_angles_deg": list(item.accepted_angles_deg),
        "median_angle_relative_nucleus_deg": item.median_angle_relative_nucleus_deg,
        "exclusion_reason": item.exclusion_reason,
        "confirmation_method": item.confirmation_method,
        "source_frame": item.source_frame,
    }


def _filament_from_dict(payload: Any) -> ManualFilamentFrameResult:
    data = _require_mapping(payload, label="filament_frame")
    locals_ = []
    for sample in _require_list(data.get("locals")):
        row = _require_mapping(sample, label="local")
        tangent = row.get("tangent_xy")
        locals_.append(
            ManualLocalMeasurement(
                track_id=str(row["track_id"]),
                frame_index=int(row["frame_index"]),
                sample_index=int(row["sample_index"]),
                s_px=float(row["s_px"]),
                x_px=float(row["x_px"]),
                y_px=float(row["y_px"]),
                tangent_xy=None if tangent in (None, "") else (float(tangent[0]), float(tangent[1])),
                local_orientation_deg=_optional_float(row.get("local_orientation_deg")),
                angle_relative_nucleus_deg=_optional_float(row.get("angle_relative_nucleus_deg")),
                included=bool(row.get("included")),
                exclusion_reason=str(row.get("exclusion_reason") or ""),
            )
        )
    return ManualFilamentFrameResult(
        track_id=str(data["track_id"]),
        track_name=str(data.get("track_name") or data["track_id"]),
        frame_index=int(data["frame_index"]),
        status=str(data["status"]),
        measured=bool(data.get("measured")),
        locals=tuple(locals_),
        accepted_angles_deg=tuple(float(value) for value in _require_list(data.get("accepted_angles_deg"))),
        median_angle_relative_nucleus_deg=_optional_float(
            data.get("median_angle_relative_nucleus_deg")
        ),
        exclusion_reason=str(data.get("exclusion_reason") or ""),
        confirmation_method=None
        if data.get("confirmation_method") in (None, "")
        else str(data.get("confirmation_method")),
        source_frame=None if data.get("source_frame") is None else int(data.get("source_frame")),
    )


def _coverage_from_dict(payload: Any) -> ManualCoverageRow:
    data = _require_mapping(payload, label="coverage")
    return ManualCoverageRow(
        track_id=str(data["track_id"]),
        frame_index=int(data["frame_index"]),
        status=str(data["status"]),
        reason=str(data.get("reason") or ""),
    )


def _frame_from_dict(payload: Any) -> ManualFrameSummary:
    data = _require_mapping(payload, label="frame")
    return ManualFrameSummary(
        frame_index=int(data["frame_index"]),
        pooled_median_deg=_optional_float(data.get("pooled_median_deg")),
        equal_filament_median_deg=_optional_float(data.get("equal_filament_median_deg")),
        contributing_track_ids=tuple(
            str(value) for value in _require_list(data.get("contributing_track_ids"))
        ),
        accepted_local_count=int(data.get("accepted_local_count", 0)),
    )


def _track_from_dict(payload: Any) -> ManualTrackSummary:
    data = _require_mapping(payload, label="track")
    return ManualTrackSummary(
        track_id=str(data["track_id"]),
        pooled_median_deg=_optional_float(data.get("pooled_median_deg")),
        equal_frame_median_deg=_optional_float(data.get("equal_frame_median_deg")),
        contributing_frame_indices=tuple(
            int(value) for value in _require_list(data.get("contributing_frame_indices"))
        ),
        accepted_local_count=int(data.get("accepted_local_count", 0)),
    )


def _mask_to_dict(mask: np.ndarray | None) -> dict[str, Any] | None:
    if mask is None:
        return None
    array = np.asarray(mask, dtype=bool)
    return {"shape": [int(array.shape[0]), int(array.shape[1])], "values": array.astype(int).tolist()}


def _mask_from_dict(payload: Any) -> np.ndarray | None:
    if payload in (None, ""):
        return None
    data = _require_mapping(payload, label="valid_mask")
    shape = data.get("shape")
    values = data.get("values")
    if not isinstance(shape, list) or len(shape) != 2 or not isinstance(values, list):
        raise ManualMeasurementDraftCorruptError("valid_mask is invalid.")
    mask = np.asarray(values, dtype=bool)
    if mask.shape != (int(shape[0]), int(shape[1])):
        raise ManualMeasurementDraftCorruptError("valid_mask shape does not match values.")
    return mask


def _jsonify(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonify(item) for item in value]
    if isinstance(value, list):
        return [_jsonify(item) for item in value]
    return value


def _tupleize(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tupleize(item) for item in value)
    return value


def _safe_sample_id(sample_id: str) -> str:
    try:
        return _require_safe_id(sample_id, label="sample_id")
    except Exception as exc:
        raise ManualMeasurementPersistenceError(str(exc)) from exc


def _resolved_draft_path(root: Path, sample_id: str) -> Path:
    root_resolved = Path(root).resolve()
    draft_dir = (root_resolved / METADATA_DIR / "draft_manual_measurements").resolve()
    path = draft_manual_measurements_path(root_resolved, sample_id).resolve()
    try:
        path.relative_to(draft_dir)
    except ValueError as exc:
        raise ManualMeasurementPersistenceError(
            "Manual measurement path escaped the draft directory."
        ) from exc
    return path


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


def _reject_json_constant(value: str) -> None:
    raise ManualMeasurementDraftCorruptError(
        f"Manual measurement snapshot contains non-finite JSON constant {value}."
    )


def _require_mapping(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ManualMeasurementDraftCorruptError(f"{label} must be an object.")
    return value


def _require_list(value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise ManualMeasurementDraftCorruptError("Expected a list.")
    return value


def _require_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManualMeasurementDraftCorruptError(f"{label} must be a non-empty string.")
    return value


def _require_positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ManualMeasurementDraftCorruptError(f"{label} must be a positive integer.")
    return value


def _require_positive_float(value: Any, *, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ManualMeasurementDraftCorruptError(f"{label} must be positive and finite.")
    return number


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ManualMeasurementDraftCorruptError("Numeric snapshot values must be finite.")
    return number


def _xy(value: Any, *, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ManualMeasurementDraftCorruptError(f"{label} must be an [x, y] pair.")
    x = float(value[0])
    y = float(value[1])
    if not math.isfinite(x) or not math.isfinite(y):
        raise ManualMeasurementDraftCorruptError(f"{label} must be finite.")
    return x, y
