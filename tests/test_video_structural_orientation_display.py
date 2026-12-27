"""VO-2D: compact video structural display and frame-specific inspection."""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QLabel

from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.metadata import save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.preview_workflow import DECODE_STATUS_UNKNOWN_COVERAGE
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.scientific_annotations import (
    CellRegion,
    CutoffBoundary,
    NucleusReference,
)
from actintrack_app.structural_orientation import (
    FilamentOrientationMeasurement,
    StructuralOrientationResult,
    StructuralOrientationSettings,
)
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.video_structural_orientation import (
    VideoStructuralFrameOutcome,
    VideoStructuralOrientationResult,
)
from actintrack_app.video_structural_orientation_display import (
    compact_sample_result_values,
    overlay_result_for_original_frame,
    source_frame_index_for_preview_slot,
    summarize_video_structural_snapshot,
)
from actintrack_app.video_structural_orientation_freshness import (
    FRESHNESS_CURRENT,
    FRESHNESS_STALE,
)
from actintrack_app.video_structural_orientation_persistence import (
    SNAPSHOT_SCHEMA_VERSION,
    VideoStructuralOrientationRunInputs,
    VideoStructuralOrientationSnapshot,
    VideoStructuralOrientationSourceIdentity,
    load_video_structural_orientation_snapshot,
)
from actintrack_app.workflow_state import build_sample_result_rows


def _cable_frame(angle_deg: float, shape: tuple[int, int] = (128, 128)) -> np.ndarray:
    rng = np.random.default_rng(909 + int(angle_deg * 10))
    frame = rng.normal(10.0, 3.0, shape).clip(0, 255).astype(np.uint8)
    height, width = shape
    center = np.array([width * 0.69, height * 0.50], dtype=np.float64)
    direction = np.array(
        [np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))]
    )
    p0 = tuple(np.round(center - direction * 25).astype(int))
    p1 = tuple(np.round(center + direction * 25).astype(int))
    cv2.line(frame, p0, p1, 220, 3, cv2.LINE_AA)
    gray = cv2.GaussianBlur(frame, (3, 3), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _write_video(path: Path, frames: list[np.ndarray]) -> bool:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        return False
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


def _measurement(angle: float) -> FilamentOrientationMeasurement:
    return FilamentOrientationMeasurement(
        x_px=10.0,
        y_px=12.0,
        angle_relative_nucleus_deg=angle,
        local_orientation_deg=20.0,
        coherence=0.8,
    )


def _frame_result(angle: float, *, valid: bool = True) -> StructuralOrientationResult:
    return StructuralOrientationResult(
        has_valid_result=valid,
        median_angle_relative_nucleus_deg=angle if valid else None,
        measurements=[_measurement(angle)] if valid else [],
        nucleus_reference_xy_px=(20.0, 48.0),
    )


def _outcome(
    frame_index: int,
    *,
    valid: bool,
    angle: float = 10.0,
    decoded: bool = True,
) -> VideoStructuralFrameOutcome:
    return VideoStructuralFrameOutcome(
        frame_index=frame_index,
        method_eligible=valid,
        decoded=decoded,
        scientifically_valid=valid,
        result=_frame_result(angle, valid=valid) if decoded else None,
        failure_reason="" if valid else "Frame is not scientifically valid.",
        exclusion_reason="" if valid else "Frame is not scientifically valid.",
    )


def _snapshot(
    outcomes: tuple[VideoStructuralFrameOutcome, ...],
    *,
    reported: int | None = 3,
    status: str = "complete",
    run_id: str = "run-1",
) -> VideoStructuralOrientationSnapshot:
    valid = sum(1 for item in outcomes if item.scientifically_valid)
    decoded = sum(1 for item in outcomes if item.decoded)
    result = VideoStructuralOrientationResult(
        sample_id="sample_1",
        frame_outcomes=outcomes,
        reported_frame_count=reported,
        decoded_frame_count=decoded,
        scientifically_valid_frame_count=valid,
        terminal_decoding_status=status,
    )
    crop = RectROI(8, 8, 96, 96)
    inputs = VideoStructuralOrientationRunInputs(
        source_identity=VideoStructuralOrientationSourceIdentity(
            path="/tmp/clip.avi",
            filename="clip.avi",
        ),
        orientation=OrientationState(),
        effective_oriented_crop=crop,
        nucleus_xy_px=(20.0, 48.0),
        cell_region=None,
        cutoff_boundary=None,
        valid_mask=np.ones((96, 96), dtype=bool),
        settings=StructuralOrientationSettings(),
    )
    return VideoStructuralOrientationSnapshot(
        schema_version=SNAPSHOT_SCHEMA_VERSION,
        sample_id="sample_1",
        run_id=run_id,
        run_inputs=inputs,
        result=result,
    )


class VideoStructuralDisplayHelperTests(unittest.TestCase):
    def test_overlay_uses_original_frame_and_does_not_fall_back(self) -> None:
        snapshot = _snapshot(
            (
                _outcome(0, valid=True, angle=11.0),
                _outcome(2, valid=True, angle=44.0),
            )
        )
        first = overlay_result_for_original_frame(snapshot, 0)
        missing = overlay_result_for_original_frame(snapshot, 1)
        later = overlay_result_for_original_frame(snapshot, 2)
        self.assertIsNotNone(first)
        self.assertIsNone(missing)
        self.assertIsNotNone(later)
        assert first is not None and later is not None
        self.assertEqual(first.median_angle_relative_nucleus_deg, 11.0)
        self.assertEqual(later.median_angle_relative_nucleus_deg, 44.0)

    def test_preview_slot_maps_to_original_index(self) -> None:
        self.assertEqual(source_frame_index_for_preview_slot((0, 2, 5), 1), 2)
        self.assertIsNone(source_frame_index_for_preview_slot((0, 2, 5), 9))
        self.assertIsNone(source_frame_index_for_preview_slot(None, 0))

    def test_unknown_and_partial_coverage_are_explicit(self) -> None:
        snapshot = _snapshot(
            (
                _outcome(0, valid=True, angle=10.0),
                _outcome(1, valid=False, decoded=False),
            ),
            reported=None,
            status=DECODE_STATUS_UNKNOWN_COVERAGE,
        )
        summary = summarize_video_structural_snapshot(
            snapshot,
            sample_id="sample_1",
            freshness=FRESHNESS_CURRENT,
        )
        self.assertIsNotNone(summary.coverage)
        assert summary.coverage is not None
        self.assertIn("unknown reported", summary.coverage.text)
        self.assertIn(DECODE_STATUS_UNKNOWN_COVERAGE, summary.coverage.text)
        self.assertFalse(summary.coverage.reported_frame_count_known)

    def test_stale_and_missing_values_are_not_zero(self) -> None:
        snapshot = _snapshot((_outcome(0, valid=True, angle=18.0),), reported=1)
        stale = summarize_video_structural_snapshot(
            snapshot,
            sample_id="sample_1",
            freshness=FRESHNESS_STALE,
        )
        equal_text, pooled_text, coverage_text, note = compact_sample_result_values(
            stale
        )
        self.assertEqual(equal_text, "—")
        self.assertEqual(pooled_text, "—")
        self.assertNotEqual(equal_text, "0.000°")
        self.assertIn("valid", coverage_text)
        self.assertIn("Outdated", note)
        missing = summarize_video_structural_snapshot(
            None, sample_id="sample_1"
        )
        equal_text, pooled_text, coverage_text, _note = compact_sample_result_values(
            missing
        )
        self.assertEqual(equal_text, "—")
        self.assertEqual(pooled_text, "—")
        self.assertEqual(coverage_text, "—")

    def test_unequal_frame_counts_change_pooled_but_not_equal_frame(self) -> None:
        snapshot = _snapshot(
            (
                VideoStructuralFrameOutcome(
                    frame_index=0,
                    method_eligible=True,
                    decoded=True,
                    scientifically_valid=True,
                    result=StructuralOrientationResult(
                        has_valid_result=True,
                        median_angle_relative_nucleus_deg=10.0,
                        measurements=[_measurement(10.0), _measurement(10.0), _measurement(10.0)],
                        nucleus_reference_xy_px=(20.0, 48.0),
                    ),
                ),
                VideoStructuralFrameOutcome(
                    frame_index=1,
                    method_eligible=True,
                    decoded=True,
                    scientifically_valid=True,
                    result=StructuralOrientationResult(
                        has_valid_result=True,
                        median_angle_relative_nucleus_deg=40.0,
                        measurements=[_measurement(40.0)],
                        nucleus_reference_xy_px=(20.0, 48.0),
                    ),
                ),
            ),
            reported=2,
        )
        summary = summarize_video_structural_snapshot(
            snapshot, sample_id="sample_1", freshness=FRESHNESS_CURRENT
        )
        self.assertEqual(summary.equal_frame_median_deg, 25.0)
        self.assertEqual(summary.pooled_median_deg, 10.0)

    def test_failed_rerun_note_keeps_saved_coverage(self) -> None:
        snapshot = _snapshot((_outcome(0, valid=True, angle=22.0),), reported=1)
        summary = summarize_video_structural_snapshot(
            snapshot, sample_id="sample_1", freshness=FRESHNESS_CURRENT
        )
        _equal, _pooled, coverage, note = compact_sample_result_values(
            summary, failed_rerun_reason="decode failed"
        )
        self.assertIn("1 valid", coverage)
        self.assertIn("Last orientation rerun failed: decode failed", note)
        self.assertIsNotNone(summary.equal_frame_median_deg)

    def test_sample_results_keep_motion_when_orientation_missing(self) -> None:
        rows = build_sample_result_rows(
            sparse_px=1.25,
            sparse_um_s=0.01,
            of_px=2.5,
            of_um_s=0.02,
            toward_nucleus_um_s=None,
            orientation_deg=None,
            tracks_used=3,
            tracks_requested=5,
            timing_label="60 s between frames",
            timing_confirmed=True,
            media_type=SampleMediaType.VIDEO,
            show_video_orientation=True,
            video_orientation_equal_frame_text="—",
            video_orientation_pooled_text="—",
        )
        labels = [row.label for row in rows]
        values = {row.label: row.primary for row in rows}
        self.assertIn("General Movement", labels)
        self.assertEqual(values["General Movement"], "1.250 px/frame")
        self.assertNotIn("Orientation coverage", labels)
        self.assertEqual(
            values["Video F-actin Orientation (equal-frame median)"], "—"
        )
        self.assertNotEqual(
            values["Video F-actin Orientation (equal-frame median)"], "0.000°"
        )


class VideoStructuralDisplayGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace_with_video(self, *, with_nucleus: bool) -> tuple[Path, str, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / "clip.avi"
        frames = [_cable_frame(angle) for angle in (15.0, 45.0, 75.0)]
        if not _write_video(source, frames):
            self.skipTest("MJPG encoder is unavailable")
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        crop = RectROI(8, 8, 112, 112)
        region = CellRegion.from_rect(crop)
        cutoff = CutoffBoundary(y=110.0)
        nucleus = NucleusReference(x=28.0, y=110.0) if with_nucleus else None
        stored = root / str(row["stored_path"])
        ann = build_sample_annotation(
            sample_id=sample_id,
            group=breed,
            batch_name=str(row.get("batch_name", "clip")),
            batch_id=str(row.get("batch_id", "")),
            original_file=str(row.get("original_filename", source.name)),
            stored_raw_path=str(row.get("stored_path", "")),
            reference_frame_index=0,
            orientation=OrientationState(),
            roi=crop,
            original_dimensions={"width": 128, "height": 128},
            oriented_dimensions={"width": 128, "height": 128},
            review_status="approved",
            nucleus_reference=nucleus,
            cutoff_boundary=cutoff,
            cell_region=region,
        )
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, ann)
        return root, sample_id, stored

    def _open(self, root: Path) -> MainWindow:
        with patch(
            "actintrack_app.gui.default_workspace_root", return_value=root
        ), patch("actintrack_app.gui.DEFAULT_SOURCE_ROOT", root):
            window = MainWindow()
        window._project_root = root
        return window

    def test_preview_paths_do_not_compute_video_orientation(self) -> None:
        self.assertNotIn(
            "compute_video_structural_orientation",
            inspect.getsource(MainWindow._resolve_metric_preview_analysis_for_sample),
        )
        self.assertNotIn(
            "compute_video_structural_orientation",
            inspect.getsource(MainWindow._resolve_video_structural_preview),
        )
        self.assertNotIn(
            "compute_structural_orientation",
            inspect.getsource(MainWindow._show_cropped_preview_frame),
        )

    def test_structural_only_sample_results_and_metric_analysis(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        try:
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "analyzed")
            snapshot = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            row = window._sample_row_for_id(sample_id)
            window._set_active_sample(row)
            window._load_sample_data_context()
            window._update_sample_results_panel()
            labels = [
                label.text()
                for label in window._sample_results_rows_host.findChildren(QLabel)
            ]
            joined = "\n".join(labels)
            self.assertIn("Video F-actin Orientation (equal-frame median)", joined)
            self.assertIn("Video F-actin Orientation (pooled median)", joined)
            self.assertNotIn("Orientation coverage", joined)
            self.assertNotIn("0.000°", joined)
            from actintrack_app.measurement_series import load_video_orientation_series

            series = load_video_orientation_series(
                root, sample_id, sample_label="clip"
            )
            coverage_notes = " ".join(series.notes)
            self.assertRegex(
                coverage_notes,
                r"Coverage: \d+ valid / \d+ decoded / (?:\d+|unknown) reported",
            )
            from actintrack_app.analysis_service import build_analysis_report
            from actintrack_app.analysis_view import AnalysisViewWidget

            report = build_analysis_report(root)
            analysis_view = AnalysisViewWidget()
            self.addCleanup(analysis_view.close)
            analysis_view.refresh(report)
            details = analysis_view.tbl_sample_details
            pooled_tip = details.item(0, 10).toolTip()
            equal_tip = details.item(0, 11).toolTip()
            self.assertRegex(
                pooled_tip,
                r"Coverage: \d+ valid / \d+ decoded / (?:\d+|unknown) reported",
            )
            self.assertRegex(
                equal_tip,
                r"Coverage: \d+ valid / \d+ decoded / (?:\d+|unknown) reported",
            )
            window._cropped_metric_mode = "orientation"
            analysis = window._resolve_metric_preview_analysis_for_sample(sample_id)
            self.assertIsNotNone(analysis)
            assert analysis is not None
            session = window._bind_metric_analysis_inspection(analysis)
            self.assertIsNotNone(session.video_structural_snapshot)
            self.assertEqual(
                session.nucleus_xy_crop,
                snapshot.run_inputs.nucleus_xy_px if snapshot is not None else None,
            )
            self.assertTrue(
                np.array_equal(session.valid_mask, snapshot.run_inputs.valid_mask)
            )
            self.assertTrue(session.preview_source_frame_indices)
            window._metric_analysis_session = session
            window._cropped_preview = analysis
            window._show_cropped_preview_frame(0)
            first_index = session.preview_source_frame_indices[0]
            if len(analysis.frames) > 1:
                window._show_cropped_preview_frame(1)
                second_index = session.preview_source_frame_indices[1]
                self.assertNotEqual(first_index, second_index)
            self.assertTrue(window._inspection_mode_has_result("orientation"))
            self.assertFalse(
                window._inspection_mode_has_result("template")
                and analysis.num_tracks_with_valid_steps > 0
            )
        finally:
            window.close()

    def _bind_structural_inspection(self, window: MainWindow, sample_id: str):
        row = window._sample_row_for_id(sample_id)
        window._set_active_sample(row)
        window._load_sample_data_context()
        window._cropped_metric_mode = "orientation"
        analysis = window._resolve_metric_preview_analysis_for_sample(sample_id)
        self.assertIsNotNone(analysis)
        assert analysis is not None
        session = window._bind_metric_analysis_inspection(analysis)
        window._metric_analysis_session = session
        window._cropped_preview = analysis
        return analysis, session

    def test_inactive_view_rerun_invalidates_structural_inspection_cache(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        try:
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
            first = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(first)
            assert first is not None
            _analysis, session = self._bind_structural_inspection(window, sample_id)
            self.assertEqual(session.video_structural_snapshot.run_id, first.run_id)
            window._metric_analysis_view_active = False
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
            disk = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(disk)
            assert disk is not None
            self.assertNotEqual(disk.run_id, first.run_id)
            cached = window._current_video_structural_snapshot_for_inspection(sample_id)
            self.assertIsNotNone(cached)
            assert cached is not None
            self.assertEqual(cached.run_id, disk.run_id)
            leftover = window._metric_analysis_session
            if leftover is not None:
                self.assertEqual(
                    leftover.video_structural_snapshot.run_id, disk.run_id
                )
        finally:
            window.close()

    def test_active_view_rerun_rebinds_structural_inspection_cache(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        try:
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
            first = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(first)
            assert first is not None
            self._bind_structural_inspection(window, sample_id)
            window._metric_analysis_view_active = True
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
            disk = load_video_structural_orientation_snapshot(root, sample_id)
            cached = window._current_video_structural_snapshot_for_inspection(sample_id)
            self.assertIsNotNone(disk)
            self.assertIsNotNone(cached)
            assert disk is not None and cached is not None
            self.assertNotEqual(disk.run_id, first.run_id)
            self.assertEqual(cached.run_id, disk.run_id)
        finally:
            window.close()

    def test_failed_rerun_does_not_keep_old_inspection_session_as_current(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        try:
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
            first = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(first)
            assert first is not None
            self._bind_structural_inspection(window, sample_id)
            window._metric_analysis_view_active = False
            with patch.object(
                window, "_timing_from_sample_video", return_value=None
            ), patch(
                "actintrack_app.gui.compute_and_persist_video_structural_orientation",
                side_effect=OSError("orientation failure"),
            ):
                self.assertEqual(window.run_metrics_for_sample_id(sample_id), "error")
            kept = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(kept)
            assert kept is not None
            self.assertEqual(kept.run_id, first.run_id)
            self.assertIsNone(window._metric_analysis_session)
            cached = window._current_video_structural_snapshot_for_inspection(sample_id)
            self.assertIsNotNone(cached)
            assert cached is not None
            self.assertEqual(cached.run_id, kept.run_id)
        finally:
            window.close()

    def test_bound_inspection_does_not_reload_snapshot_json_per_frame(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        try:
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
            analysis, session = self._bind_structural_inspection(window, sample_id)
            window._metric_analysis_view_active = True
            with patch(
                "actintrack_app.video_structural_orientation_freshness.load_video_structural_orientation_snapshot"
            ) as load_snapshot:
                window._show_cropped_preview_frame(0)
                if len(analysis.frames) > 1:
                    window._show_cropped_preview_frame(1)
                cached = window._current_video_structural_snapshot_for_inspection(
                    sample_id
                )
            load_snapshot.assert_not_called()
            self.assertIs(cached, session.video_structural_snapshot)
        finally:
            window.close()

    def test_motion_results_remain_when_orientation_snapshot_missing(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=False)
        window = self._open(root)
        try:
            status = window.run_metrics_for_sample_id(sample_id)
            self.assertIn(status, {"analyzed", "error"})
            row = window._sample_row_for_id(sample_id)
            window._set_active_sample(row)
            window._load_sample_data_context()
            window._update_sample_results_panel()
            labels = [
                label.text()
                for label in window._sample_results_rows_host.findChildren(QLabel)
            ]
            joined = "\n".join(labels)
            self.assertIn("General Movement", joined)
            self.assertIn("Video F-actin Orientation", joined)
            self.assertIn("Set the nucleus to run F-actin Orientation", joined)
        finally:
            window.close()
