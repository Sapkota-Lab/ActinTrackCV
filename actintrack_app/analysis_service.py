"""Read-only aggregation of tracking/index results by Breed and Sample."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from actintrack_app.explorer_sidebar import sample_sidebar_display_label
from actintrack_app.sample_registry import (
    list_samples,
    sanitize_sample_name,
    sync_registry_from_data_files,
)
from actintrack_app.export_naming import motion_index_summary_json_path
from actintrack_app.metadata import load_samples_csv
from actintrack_app.project_manager import get_processed_batch_dir
from actintrack_app.condition_group_manager import list_condition_group_records
from actintrack_app.timing_provenance import implied_px_per_frame
from actintrack_app.utils import (
    METADATA_DIR,
    SAMPLES_CSV,
    STATUS_MOTION_INDEX_FAILED,
    STATUS_MOTION_INDEX_GENERATED,
)

DRAFT_TRACKING_DIR = "draft_tracking"


def _optional_number(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def analysis_run_calibration_from_payload(
    data: dict[str, Any] | None,
) -> tuple[Optional[float], Optional[float]]:
    """Return (seconds_per_frame, microns_per_pixel) from a persisted analysis run.

    Uses only values stored with that run. Does not read current sample settings
    or apply legacy defaults.
    """
    if not isinstance(data, dict):
        return None, None
    cal = data.get("scientific_calibration")
    params = data.get("parameters") or data.get("settings") or {}
    tracking = data.get("tracking_result")
    tracking_params = (
        tracking.get("parameters") if isinstance(tracking, dict) else None
    )
    timing = data.get("timing_provenance") or data.get("timing") or {}

    def _first(*values: Any) -> Optional[float]:
        for value in values:
            number = _optional_number(value)
            if number is not None and number > 0:
                return number
        return None

    seconds = _first(
        cal.get("acquisition_interval_s") if isinstance(cal, dict) else None,
        timing.get("analysis_seconds_per_frame") if isinstance(timing, dict) else None,
        timing.get("seconds_per_frame") if isinstance(timing, dict) else None,
        params.get("seconds_per_frame") if isinstance(params, dict) else None,
        tracking_params.get("seconds_per_frame")
        if isinstance(tracking_params, dict)
        else None,
    )
    microns = _first(
        cal.get("microns_per_pixel") if isinstance(cal, dict) else None,
        params.get("microns_per_pixel") if isinstance(params, dict) else None,
        tracking_params.get("microns_per_pixel")
        if isinstance(tracking_params, dict)
        else None,
    )
    return seconds, microns


def general_movement_px_from_payload(
    data: dict[str, Any] | None,
    general_movement_um_s: Optional[float] = None,
) -> Optional[float]:
    """Existing sparse-tracking px/frame: persisted mean displacement, else run inversion."""
    if not isinstance(data, dict):
        return None
    tracking = data.get("tracking_result") or {}
    summary = tracking.get("summary") if isinstance(tracking, dict) else None
    if isinstance(summary, dict):
        px = _optional_number(summary.get("mean_displacement_px_per_frame"))
        if px is not None:
            return px
    px = _optional_number(data.get("mean_displacement_px_per_frame"))
    if px is not None:
        return px
    if general_movement_um_s is None:
        general_movement_um_s = _optional_number(
            data.get(
                "absolute_velocity_index_um_per_s",
                data.get("general_movement_index_um_per_s"),
            )
        )
    seconds, microns = analysis_run_calibration_from_payload(data)
    if (
        general_movement_um_s is None
        or seconds is None
        or microns is None
    ):
        return None
    try:
        return implied_px_per_frame(
            general_movement_um_s,
            seconds_per_frame=seconds,
            microns_per_pixel=microns,
        )
    except ValueError:
        return None


def optical_flow_px_from_payload(data: dict[str, Any] | None) -> Optional[float]:
    """Existing optical-flow px/frame from the persisted mean magnitude."""
    if not isinstance(data, dict):
        return None
    return _optional_number(data.get("mean_magnitude_px_frame"))


def _nucleus_xy_from_payload(data: dict[str, Any]) -> tuple[float, float] | None:
    for candidate in (
        data.get("nucleus_reference"),
        (data.get("tracking_result") or {}).get("nucleus_reference")
        if isinstance(data.get("tracking_result"), dict)
        else None,
    ):
        if not isinstance(candidate, dict):
            continue
        x = _optional_number(candidate.get("x_px"))
        y = _optional_number(candidate.get("y_px"))
        if x is not None and y is not None:
            return x, y
    return None


def toward_nucleus_px_from_tracks(data: dict[str, Any] | None) -> Optional[float]:
    """Time-weighted signed toward-nucleus displacement in px/frame from persisted tracks."""
    if not isinstance(data, dict):
        return None
    nucleus = _nucleus_xy_from_payload(data)
    tracking = data.get("tracking_result")
    if nucleus is None or not isinstance(tracking, dict):
        return None
    tracks = tracking.get("tracks") or []
    total_toward_px = 0.0
    total_intervals = 0
    used = False
    nx, ny = nucleus
    for track in tracks:
        if not isinstance(track, dict):
            continue
        points = track.get("points") or []
        if len(points) < 2:
            continue
        for prev, curr in zip(points, points[1:]):
            if not isinstance(prev, dict) or not isinstance(curr, dict):
                continue
            px0 = _optional_number(prev.get("x_px"))
            py0 = _optional_number(prev.get("y_px"))
            px1 = _optional_number(curr.get("x_px"))
            py1 = _optional_number(curr.get("y_px"))
            if None in (px0, py0, px1, py1):
                continue
            gap = 1
            prev_frame = prev.get("frame_index")
            curr_frame = curr.get("frame_index")
            try:
                if prev_frame is not None and curr_frame is not None:
                    gap = max(1, int(curr_frame) - int(prev_frame))
            except (TypeError, ValueError):
                gap = 1
            previous_distance = math.hypot(px0 - nx, py0 - ny)
            current_distance = math.hypot(px1 - nx, py1 - ny)
            total_toward_px += previous_distance - current_distance
            total_intervals += gap
            used = True
    if not used or total_intervals <= 0:
        return None
    return total_toward_px / float(total_intervals)


def toward_nucleus_px_from_payload(data: dict[str, Any] | None) -> Optional[float]:
    """Toward Nucleus px/frame from a persisted tracking run.

    Prefers reconstruction from stored pixel coordinates. Falls back to inverting
    the persisted µm/s result with that run's calibration. Never uses rounded UI
    values or current sample settings.
    """
    if not isinstance(data, dict):
        return None
    stored = _optional_number(data.get("toward_nucleus_velocity_px_per_frame"))
    if stored is not None:
        return stored
    reconstructed = toward_nucleus_px_from_tracks(data)
    if reconstructed is not None:
        return reconstructed
    um_s = _optional_number(data.get("toward_nucleus_velocity_um_per_s"))
    seconds, microns = analysis_run_calibration_from_payload(data)
    if um_s is None or seconds is None or microns is None:
        return None
    try:
        return implied_px_per_frame(
            um_s,
            seconds_per_frame=seconds,
            microns_per_pixel=microns,
        )
    except ValueError:
        return None


def sample_analysis_display_name(
    batch: dict[str, Any],
    data_rows: list[dict[str, Any]],
) -> str:
    """Explorer-consistent sample name for Analysis tables."""
    if data_rows:
        row = dict(data_rows[0])
        if not str(row.get("batch_name", "")).strip():
            row["batch_name"] = str(batch.get("batch_name", "")).strip()
        return sample_sidebar_display_label(row)
    batch_name = str(batch.get("batch_name", "")).strip()
    if batch_name:
        return sample_sidebar_display_label(
            {
                "batch_name": batch_name,
                "original_filename": "",
                "sample_id": "",
            }
        )
    return "Sample"


@dataclass(frozen=True)
class SampleMetrics:
    downward_velocity: Optional[float] = None
    general_movement: Optional[float] = None
    motion_index: Optional[float] = None
    valid_tracks: Optional[int] = None
    valid_steps: Optional[int] = None
    confidence: Optional[float] = None
    result_updated_at: Optional[str] = None
    has_valid_result: bool = False
    failure_reason: str = ""
    of_general_movement: Optional[float] = None
    of_downward_motion: Optional[float] = None
    of_net_y_velocity: Optional[float] = None
    of_directionality_ratio: Optional[float] = None
    of_valid_pixel_fraction: Optional[float] = None
    of_has_valid_result: bool = False
    of_failure_reason: str = ""
    toward_nucleus_velocity: Optional[float] = None
    general_movement_px_per_frame: Optional[float] = None
    of_general_movement_px_per_frame: Optional[float] = None
    toward_nucleus_px_per_frame: Optional[float] = None
    orientation_mean_deg: Optional[float] = None
    orientation_median_deg: Optional[float] = None
    orientation_measurement_count: Optional[int] = None
    orientation_mean_coherence: Optional[float] = None
    orientation_has_valid_result: bool = False
    orientation_failure_reason: str = ""
    video_orientation_pooled_median_deg: Optional[float] = None
    video_orientation_equal_frame_median_deg: Optional[float] = None
    video_orientation_has_valid_result: bool = False
    video_orientation_failure_reason: str = ""
    video_orientation_coverage_text: str = ""
    video_orientation_run_id: str = ""


@dataclass(frozen=True)
class SampleAnalysisRow:
    breed: str
    sample_label: str
    batch_name: str
    status: str
    data_status: str
    metrics: SampleMetrics = field(default_factory=SampleMetrics)
    sample_ids: tuple[str, ...] = ()
    condition_group_id: str = ""


@dataclass(frozen=True)
class BreedSummaryRow:
    breed: str
    sample_count: int
    samples_with_results: int
    avg_downward_velocity: Optional[float] = None
    avg_general_movement: Optional[float] = None
    avg_motion_index: Optional[float] = None
    std_downward_velocity: Optional[float] = None
    std_general_movement: Optional[float] = None
    avg_of_general_movement: Optional[float] = None
    avg_of_downward_motion: Optional[float] = None
    avg_of_net_y_velocity: Optional[float] = None
    avg_of_directionality_ratio: Optional[float] = None
    avg_of_valid_pixel_fraction: Optional[float] = None
    samples_with_of_results: int = 0
    avg_toward_nucleus_velocity: Optional[float] = None
    avg_orientation_median_deg: Optional[float] = None
    samples_with_orientation_results: int = 0
    avg_video_orientation_pooled_median_deg: Optional[float] = None
    avg_video_orientation_equal_frame_median_deg: Optional[float] = None
    samples_with_video_orientation_results: int = 0
    samples_with_toward_nucleus_results: int = 0
    avg_general_movement_px_per_frame: Optional[float] = None
    avg_of_general_movement_px_per_frame: Optional[float] = None
    avg_toward_nucleus_px_per_frame: Optional[float] = None
    samples_with_general_movement_px_results: int = 0
    samples_with_of_px_results: int = 0
    samples_with_toward_nucleus_px_results: int = 0
    condition_group_id: str = ""


@dataclass(frozen=True)
class BreedComparisonRow:
    rank: int
    breed: str
    avg_downward_velocity: Optional[float] = None
    avg_general_movement: Optional[float] = None
    avg_motion_index: Optional[float] = None
    avg_toward_nucleus_velocity: Optional[float] = None
    avg_orientation_median_deg: Optional[float] = None
    avg_video_orientation_pooled_median_deg: Optional[float] = None
    avg_video_orientation_equal_frame_median_deg: Optional[float] = None
    avg_of_general_movement: Optional[float] = None
    valid_sample_count: int = 0
    avg_general_movement_px_per_frame: Optional[float] = None
    avg_of_general_movement_px_per_frame: Optional[float] = None
    avg_toward_nucleus_px_per_frame: Optional[float] = None
    condition_group_id: str = ""


@dataclass(frozen=True)
class AnalysisReport:
    breed_summaries: list[BreedSummaryRow]
    sample_details: list[SampleAnalysisRow]
    breed_comparisons: list[BreedComparisonRow]
    empty_message: str = ""


def _draft_tracking_path(root: Path, data_id: str) -> Path | None:
    from actintrack_app.schema_compat import resolve_draft_tracking_path

    return resolve_draft_tracking_path(root, data_id)


def _draft_optical_flow_path(root: Path, data_id: str) -> Path | None:
    from actintrack_app.schema_compat import resolve_draft_optical_flow_path

    return resolve_draft_optical_flow_path(root, data_id)


def _motion_index_path_for_row(root: Path, row: dict[str, Any]) -> Optional[Path]:
    group = str(row.get("group", "")).strip()
    batch_name = str(row.get("batch_name", "")).strip()
    final_name = str(row.get("final_export_name", "")).strip()
    if not group or not batch_name or not final_name:
        return None
    path = motion_index_summary_json_path(
        get_processed_batch_dir(root, group, batch_name),
        final_name,
    )
    return path if path.is_file() else None


def _parse_tracking_payload(data: dict[str, Any], *, source_path: Path) -> SampleMetrics:
    tracks_used = int(data.get("num_tracks_with_valid_steps", 0) or 0)
    if tracks_used <= 0:
        reason = str(
            data.get("tracking_warning")
            or data.get("track_preview_error")
            or data.get("failure_reason")
            or ""
        ).strip()
        return SampleMetrics(
            has_valid_result=False,
            failure_reason=reason or "Tracking produced no valid steps.",
        )

    downward = float(data.get("downward_velocity_index_um_per_s", 0.0))
    general = float(
        data.get(
            "absolute_velocity_index_um_per_s",
            data.get("general_movement_index_um_per_s", 0.0),
        )
    )
    motion_index = float(data.get("primary_velocity_index_um_per_s", general))
    params = data.get("parameters") or {}
    confidence = None
    if isinstance(params, dict) and params.get("min_template_confidence") is not None:
        try:
            confidence = float(params["min_template_confidence"])
        except (TypeError, ValueError):
            pass

    updated = str(data.get("analysis_timestamp_utc", "")).strip()
    if not updated:
        try:
            mtime = source_path.stat().st_mtime
            updated = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
        except OSError:
            updated = None

    toward_um_s = _optional_number(data.get("toward_nucleus_velocity_um_per_s"))
    return SampleMetrics(
        downward_velocity=downward,
        general_movement=general,
        motion_index=motion_index,
        valid_tracks=tracks_used,
        valid_steps=int(data.get("total_valid_steps", 0) or 0),
        confidence=confidence,
        result_updated_at=updated,
        has_valid_result=True,
        toward_nucleus_velocity=toward_um_s,
        general_movement_px_per_frame=general_movement_px_from_payload(data, general),
        toward_nucleus_px_per_frame=(
            toward_nucleus_px_from_payload(data) if toward_um_s is not None else None
        ),
    )


def load_tracking_metrics_for_sample(
    root: Path,
    sample_id: str,
    sample_row: Optional[dict[str, Any]] = None,
) -> SampleMetrics:
    """Load saved tracking/index metrics for one sample_id (read-only, no recompute)."""
    root = Path(root).resolve()
    if sample_row is not None:
        finalized = _motion_index_path_for_row(root, sample_row)
        if finalized is not None:
            try:
                data = json.loads(finalized.read_text(encoding="utf-8"))
                return _parse_tracking_payload(data, source_path=finalized)
            except (OSError, json.JSONDecodeError):
                pass

    draft = _draft_tracking_path(root, sample_id)
    if draft is not None and draft.is_file():
        try:
            data = json.loads(draft.read_text(encoding="utf-8"))
            metrics = _parse_tracking_payload(data, source_path=draft)
            if metrics.has_valid_result:
                return metrics
            if metrics.failure_reason:
                return metrics
        except (OSError, json.JSONDecodeError):
            pass

    if sample_row is not None:
        proc_status = str(sample_row.get("processing_status", ""))
        if proc_status == STATUS_MOTION_INDEX_FAILED:
            return SampleMetrics(
                has_valid_result=False,
                failure_reason="Motion index generation failed.",
            )

    return SampleMetrics(has_valid_result=False)


def _parse_optical_flow_payload(data: dict[str, Any]) -> SampleMetrics:
    if not data.get("has_valid_result"):
        reason = str(data.get("failure_reason", "")).strip()
        return SampleMetrics(
            of_has_valid_result=False,
            of_failure_reason=reason or "Optical flow not computed.",
        )

    def _opt_float(key: str) -> Optional[float]:
        value = data.get(key)
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    return SampleMetrics(
        of_general_movement=_opt_float("optical_flow_general_movement_um_s"),
        of_downward_motion=_opt_float("optical_flow_downward_motion_um_s"),
        of_net_y_velocity=_opt_float("optical_flow_net_y_velocity_um_s"),
        of_directionality_ratio=_opt_float("optical_flow_directionality_ratio"),
        of_valid_pixel_fraction=_opt_float("optical_flow_valid_pixel_fraction"),
        of_has_valid_result=True,
        of_general_movement_px_per_frame=optical_flow_px_from_payload(data),
    )


def load_optical_flow_metrics_for_sample(root: Path, sample_id: str) -> SampleMetrics:
    root = Path(root).resolve()
    draft = _draft_optical_flow_path(root, sample_id)
    if draft is not None:
        try:
            data = json.loads(draft.read_text(encoding="utf-8"))
            return _parse_optical_flow_payload(data)
        except (OSError, json.JSONDecodeError):
            pass
    return SampleMetrics(of_has_valid_result=False)


def load_video_structural_orientation_metrics_for_sample(
    root: Path,
    sample_id: str,
    sample_row: dict[str, Any] | None = None,
) -> SampleMetrics:
    from actintrack_app.video_structural_orientation_display import (
        load_video_structural_summary_for_sample,
    )

    summary = load_video_structural_summary_for_sample(
        root, sample_id, sample_row, require_current=True
    )
    coverage = summary.coverage.text if summary.coverage is not None else ""
    if not summary.has_valid_result:
        return SampleMetrics(
            video_orientation_has_valid_result=False,
            video_orientation_failure_reason=summary.missing_reason,
            video_orientation_coverage_text=coverage,
            video_orientation_run_id=summary.run_id,
        )
    return SampleMetrics(
        video_orientation_pooled_median_deg=summary.pooled_median_deg,
        video_orientation_equal_frame_median_deg=summary.equal_frame_median_deg,
        video_orientation_has_valid_result=True,
        video_orientation_coverage_text=coverage,
        video_orientation_run_id=summary.run_id,
    )


def load_structural_orientation_metrics_for_sample(
    root: Path,
    sample_id: str,
) -> SampleMetrics:
    from actintrack_app.schema_compat import (
        resolve_draft_structural_orientation_path,
    )

    path = resolve_draft_structural_orientation_path(root, sample_id)
    if path is None:
        return SampleMetrics(orientation_has_valid_result=False)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return SampleMetrics(
            orientation_has_valid_result=False,
            orientation_failure_reason="Structural orientation result is unreadable.",
        )
    if not data.get("has_valid_result"):
        return SampleMetrics(
            orientation_has_valid_result=False,
            orientation_failure_reason=str(data.get("failure_reason", "")),
        )
    return SampleMetrics(
        orientation_mean_deg=_optional_number(
            data.get("mean_angle_relative_nucleus_deg")
        ),
        orientation_median_deg=_optional_number(
            data.get("median_angle_relative_nucleus_deg")
        ),
        orientation_measurement_count=int(data.get("measurement_count", 0) or 0),
        orientation_mean_coherence=_optional_number(data.get("mean_coherence")),
        orientation_has_valid_result=True,
    )


def _merge_sample_metrics(
    template: SampleMetrics,
    optical_flow: SampleMetrics,
    structural_orientation: SampleMetrics,
) -> SampleMetrics:
    return SampleMetrics(
        downward_velocity=template.downward_velocity,
        general_movement=template.general_movement,
        motion_index=template.motion_index,
        valid_tracks=template.valid_tracks,
        valid_steps=template.valid_steps,
        confidence=template.confidence,
        result_updated_at=template.result_updated_at,
        has_valid_result=template.has_valid_result,
        failure_reason=template.failure_reason,
        of_general_movement=optical_flow.of_general_movement,
        of_downward_motion=optical_flow.of_downward_motion,
        of_net_y_velocity=optical_flow.of_net_y_velocity,
        of_directionality_ratio=optical_flow.of_directionality_ratio,
        of_valid_pixel_fraction=optical_flow.of_valid_pixel_fraction,
        of_has_valid_result=optical_flow.of_has_valid_result,
        of_failure_reason=optical_flow.of_failure_reason,
        toward_nucleus_velocity=template.toward_nucleus_velocity,
        general_movement_px_per_frame=template.general_movement_px_per_frame,
        of_general_movement_px_per_frame=optical_flow.of_general_movement_px_per_frame,
        toward_nucleus_px_per_frame=template.toward_nucleus_px_per_frame,
        orientation_mean_deg=structural_orientation.orientation_mean_deg,
        orientation_median_deg=structural_orientation.orientation_median_deg,
        orientation_measurement_count=(
            structural_orientation.orientation_measurement_count
        ),
        orientation_mean_coherence=(
            structural_orientation.orientation_mean_coherence
        ),
        orientation_has_valid_result=(
            structural_orientation.orientation_has_valid_result
        ),
        orientation_failure_reason=(
            structural_orientation.orientation_failure_reason
        ),
        video_orientation_pooled_median_deg=(
            structural_orientation.video_orientation_pooled_median_deg
        ),
        video_orientation_equal_frame_median_deg=(
            structural_orientation.video_orientation_equal_frame_median_deg
        ),
        video_orientation_has_valid_result=(
            structural_orientation.video_orientation_has_valid_result
        ),
        video_orientation_failure_reason=(
            structural_orientation.video_orientation_failure_reason
        ),
        video_orientation_coverage_text=(
            structural_orientation.video_orientation_coverage_text
        ),
        video_orientation_run_id=structural_orientation.video_orientation_run_id,
    )


def _status_label(
    *,
    has_data: bool,
    metrics: SampleMetrics,
    processing_status: str,
) -> str:
    if not has_data:
        return "No data imported"
    if metrics.has_valid_result:
        if processing_status == STATUS_MOTION_INDEX_GENERATED:
            return "Motion index generated"
        return "Draft tracking result"
    if metrics.video_orientation_has_valid_result:
        return "Video structural orientation"
    if metrics.orientation_has_valid_result:
        return "F-actin Orientation"
    if metrics.failure_reason:
        return "Tracking failed"
    return "No result yet"


def _data_status_label(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No data"
    statuses = {str(r.get("processing_status", "")).strip() for r in rows}
    if len(statuses) == 1:
        return next(iter(statuses)) or "Imported"
    return "Mixed"


def compute_sample_analysis(
    root: Path,
    breed: str,
    batch: dict[str, Any],
    data_rows: list[dict[str, Any]],
    *,
    condition_group_id: str = "",
) -> SampleAnalysisRow:
    batch_name = str(batch.get("batch_name", ""))
    sample_label = sample_analysis_display_name(batch, data_rows)
    sample_ids = tuple(str(r.get("sample_id", "")).strip() for r in data_rows if r.get("sample_id"))
    group_id = str(condition_group_id or "").strip()

    if not data_rows:
        return SampleAnalysisRow(
            breed=breed,
            sample_label=sample_label,
            batch_name=batch_name,
            status="No data imported",
            data_status="No data",
            sample_ids=sample_ids,
            condition_group_id=group_id,
        )

    primary = data_rows[0]
    primary_id = str(primary.get("sample_id", "")).strip()
    from actintrack_app.media_capabilities import (
        SampleMediaType,
        media_type_from_sample_row,
    )

    media_type = media_type_from_sample_row(primary)
    caps_image = media_type is SampleMediaType.IMAGE

    if caps_image:
        # IMAGE samples contribute orientation only; never invent motion zeros.
        template_metrics = SampleMetrics(has_valid_result=False)
        of_metrics = SampleMetrics(of_has_valid_result=False)
        orientation_metrics = (
            load_structural_orientation_metrics_for_sample(root, primary_id)
            if primary_id
            else SampleMetrics(orientation_has_valid_result=False)
        )
    else:
        template_metrics = (
            load_tracking_metrics_for_sample(root, primary_id, primary)
            if primary_id
            else SampleMetrics(has_valid_result=False)
        )
        of_metrics = (
            load_optical_flow_metrics_for_sample(root, primary_id)
            if primary_id
            else SampleMetrics(of_has_valid_result=False)
        )
        # VIDEO samples do not contribute IMAGE F-actin Orientation.
        orientation_metrics = SampleMetrics(orientation_has_valid_result=False)
        video_metrics = (
            load_video_structural_orientation_metrics_for_sample(
                root, primary_id, primary
            )
            if primary_id
            else SampleMetrics(video_orientation_has_valid_result=False)
        )
        orientation_metrics = SampleMetrics(
            orientation_has_valid_result=False,
            video_orientation_pooled_median_deg=(
                video_metrics.video_orientation_pooled_median_deg
            ),
            video_orientation_equal_frame_median_deg=(
                video_metrics.video_orientation_equal_frame_median_deg
            ),
            video_orientation_has_valid_result=(
                video_metrics.video_orientation_has_valid_result
            ),
            video_orientation_failure_reason=(
                video_metrics.video_orientation_failure_reason
            ),
            video_orientation_coverage_text=(
                video_metrics.video_orientation_coverage_text
            ),
            video_orientation_run_id=video_metrics.video_orientation_run_id,
        )
    metrics = _merge_sample_metrics(
        template_metrics,
        of_metrics,
        orientation_metrics,
    )
    proc_status = str(primary.get("processing_status", "")).strip()
    return SampleAnalysisRow(
        breed=breed,
        sample_label=sample_label,
        batch_name=batch_name,
        status=_status_label(
            has_data=True,
            metrics=metrics,
            processing_status=proc_status,
        ),
        data_status=_data_status_label(data_rows),
        metrics=metrics,
        sample_ids=sample_ids,
        condition_group_id=group_id,
    )


def _mean(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _std(values: list[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    return statistics.stdev(values)


def compute_breed_analysis(
    breed: str,
    sample_rows: list[SampleAnalysisRow],
    *,
    condition_group_id: str = "",
) -> BreedSummaryRow:
    valid = [r for r in sample_rows if r.metrics.has_valid_result]
    downward = [
        r.metrics.downward_velocity
        for r in valid
        if r.metrics.downward_velocity is not None
    ]
    general = [r.metrics.general_movement for r in valid if r.metrics.general_movement is not None]
    motion = [r.metrics.motion_index for r in valid if r.metrics.motion_index is not None]
    of_valid = [r for r in sample_rows if r.metrics.of_has_valid_result]
    of_general = [
        r.metrics.of_general_movement for r in of_valid if r.metrics.of_general_movement is not None
    ]
    of_downward = [
        r.metrics.of_downward_motion for r in of_valid if r.metrics.of_downward_motion is not None
    ]
    of_net_y = [
        r.metrics.of_net_y_velocity for r in of_valid if r.metrics.of_net_y_velocity is not None
    ]
    of_dir = [
        r.metrics.of_directionality_ratio
        for r in of_valid
        if r.metrics.of_directionality_ratio is not None
    ]
    of_valid_frac = [
        r.metrics.of_valid_pixel_fraction
        for r in of_valid
        if r.metrics.of_valid_pixel_fraction is not None
    ]
    toward_nucleus = [
        r.metrics.toward_nucleus_velocity
        for r in valid
        if r.metrics.toward_nucleus_velocity is not None
    ]
    general_px = [
        r.metrics.general_movement_px_per_frame
        for r in valid
        if r.metrics.general_movement_px_per_frame is not None
    ]
    of_px = [
        r.metrics.of_general_movement_px_per_frame
        for r in of_valid
        if r.metrics.of_general_movement_px_per_frame is not None
    ]
    toward_nucleus_px = [
        r.metrics.toward_nucleus_px_per_frame
        for r in valid
        if r.metrics.toward_nucleus_px_per_frame is not None
    ]
    orientation_valid = [
        r for r in sample_rows if r.metrics.orientation_has_valid_result
    ]
    orientation_medians = [
        r.metrics.orientation_median_deg
        for r in orientation_valid
        if r.metrics.orientation_median_deg is not None
    ]
    video_orientation_valid = [
        r for r in sample_rows if r.metrics.video_orientation_has_valid_result
    ]
    video_pooled = [
        r.metrics.video_orientation_pooled_median_deg
        for r in video_orientation_valid
        if r.metrics.video_orientation_pooled_median_deg is not None
    ]
    video_equal_frame = [
        r.metrics.video_orientation_equal_frame_median_deg
        for r in video_orientation_valid
        if r.metrics.video_orientation_equal_frame_median_deg is not None
    ]
    group_id = str(condition_group_id or "").strip()
    if not group_id and sample_rows:
        group_id = str(sample_rows[0].condition_group_id or "").strip()

    return BreedSummaryRow(
        breed=breed,
        sample_count=len(sample_rows),
        samples_with_results=len(valid),
        avg_downward_velocity=_mean(downward),
        avg_general_movement=_mean(general),
        avg_motion_index=_mean(motion),
        std_downward_velocity=_std(downward),
        std_general_movement=_std(general),
        avg_of_general_movement=_mean(of_general),
        avg_of_downward_motion=_mean(of_downward),
        avg_of_net_y_velocity=_mean(of_net_y),
        avg_of_directionality_ratio=_mean(of_dir),
        avg_of_valid_pixel_fraction=_mean(of_valid_frac),
        samples_with_of_results=len(of_valid),
        avg_toward_nucleus_velocity=_mean(toward_nucleus),
        avg_orientation_median_deg=_mean(orientation_medians),
        samples_with_orientation_results=len(orientation_valid),
        avg_video_orientation_pooled_median_deg=_mean(video_pooled),
        avg_video_orientation_equal_frame_median_deg=_mean(video_equal_frame),
        samples_with_video_orientation_results=len(video_orientation_valid),
        samples_with_toward_nucleus_results=len(toward_nucleus),
        avg_general_movement_px_per_frame=_mean(general_px),
        avg_of_general_movement_px_per_frame=_mean(of_px),
        avg_toward_nucleus_px_per_frame=_mean(toward_nucleus_px),
        samples_with_general_movement_px_results=len(general_px),
        samples_with_of_px_results=len(of_px),
        samples_with_toward_nucleus_px_results=len(toward_nucleus_px),
        condition_group_id=group_id,
    )


def _comparison_sort_key(row: BreedSummaryRow) -> tuple[float, float, float, str]:
    general = row.avg_general_movement if row.avg_general_movement is not None else float("-inf")
    downward = row.avg_downward_velocity if row.avg_downward_velocity is not None else float("-inf")
    motion = row.avg_motion_index if row.avg_motion_index is not None else float("-inf")
    return (general, motion, downward, row.breed)


def build_breed_comparisons(summaries: list[BreedSummaryRow]) -> list[BreedComparisonRow]:
    ranked = sorted(
        [s for s in summaries if s.samples_with_results > 0],
        key=_comparison_sort_key,
        reverse=True,
    )
    out: list[BreedComparisonRow] = []
    for idx, summary in enumerate(ranked, start=1):
        out.append(
            BreedComparisonRow(
                rank=idx,
                breed=summary.breed,
                avg_downward_velocity=summary.avg_downward_velocity,
                avg_general_movement=summary.avg_general_movement,
                avg_motion_index=summary.avg_motion_index,
                avg_toward_nucleus_velocity=(
                    summary.avg_toward_nucleus_velocity
                ),
                avg_orientation_median_deg=(
                    summary.avg_orientation_median_deg
                ),
                avg_video_orientation_pooled_median_deg=(
                    summary.avg_video_orientation_pooled_median_deg
                ),
                avg_video_orientation_equal_frame_median_deg=(
                    summary.avg_video_orientation_equal_frame_median_deg
                ),
                avg_of_general_movement=summary.avg_of_general_movement,
                valid_sample_count=summary.samples_with_results,
                avg_general_movement_px_per_frame=(
                    summary.avg_general_movement_px_per_frame
                ),
                avg_of_general_movement_px_per_frame=(
                    summary.avg_of_general_movement_px_per_frame
                ),
                avg_toward_nucleus_px_per_frame=(
                    summary.avg_toward_nucleus_px_per_frame
                ),
                condition_group_id=summary.condition_group_id,
            )
        )
    return out


def build_analysis_report(root: Path) -> AnalysisReport:
    """Aggregate tracking/index metrics for all breeds and samples in a workspace."""
    root = Path(root).resolve()
    sync_registry_from_data_files(root)
    df = load_samples_csv(root / METADATA_DIR / SAMPLES_CSV)

    breed_summaries: list[BreedSummaryRow] = []
    sample_details: list[SampleAnalysisRow] = []

    from actintrack_app.condition_group_manager import (
        get_condition_group_name,
        list_condition_group_records,
    )

    any_samples = False

    for record in list_condition_group_records(root):
        gid = record.id
        breed_display = record.name
        batches = list_samples(root, gid)
        if batches:
            any_samples = True

        breed_sample_rows: list[SampleAnalysisRow] = []
        for batch in batches:
            safe = sanitize_sample_name(str(batch.get("batch_name", "")))
            data_rows = []
            if not df.empty:
                if "condition_group_id" in df.columns:
                    sub = df[
                        (df["condition_group_id"].astype(str) == gid)
                        & (
                            df["batch_name"].astype(str).apply(sanitize_sample_name)
                            == safe
                        )
                    ]
                elif "group" in df.columns:
                    sub = df[
                        (df["group"].astype(str) == gid)
                        & (
                            df["batch_name"].astype(str).apply(sanitize_sample_name)
                            == safe
                        )
                    ]
                else:
                    sub = df.iloc[0:0]
                data_rows = [row.to_dict() for _, row in sub.iterrows()]
            row = compute_sample_analysis(
                root,
                breed_display,
                batch,
                data_rows,
                condition_group_id=gid,
            )
            breed_sample_rows.append(row)
            sample_details.append(row)

        breed_summaries.append(
            compute_breed_analysis(
                breed_display,
                breed_sample_rows,
                condition_group_id=gid,
            )
        )

    empty_message = ""
    if not any_samples:
        empty_message = (
            "No samples found in this workspace. Add condition groups and import "
            "videos to populate the Analysis view."
        )

    return AnalysisReport(
        breed_summaries=breed_summaries,
        sample_details=sample_details,
        breed_comparisons=build_breed_comparisons(breed_summaries),
        empty_message=empty_message,
    )
