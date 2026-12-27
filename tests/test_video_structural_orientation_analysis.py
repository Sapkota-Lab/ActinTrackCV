"""VO-2E: separate video structural Analysis results and CSV export."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication

from actintrack_app.analysis_service import build_analysis_report
from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.measurement_export import measurements_to_csv
from actintrack_app.measurement_series import (
    load_metric_measurement_series,
    load_orientation_series,
    load_video_orientation_series,
)
from actintrack_app.media_capabilities import MetricId
from actintrack_app.metadata import get_sample_annotation, save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.preview_workflow import DECODE_STATUS_UNKNOWN_COVERAGE
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import draft_structural_orientation_path
from actintrack_app.scientific_annotations import (
    CellRegion,
    CutoffBoundary,
    NucleusReference,
)
from actintrack_app.scientific_calibration import (
    SampleScientificCalibration,
    merge_calibration_into_annotation,
)
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.video_structural_orientation_display import (
    filter_by_source_frame_range,
    load_video_structural_summary_for_sample,
    summarize_video_structural_snapshot,
)
from actintrack_app.video_structural_orientation_freshness import FRESHNESS_CURRENT
from actintrack_app.video_structural_orientation_persistence import (
    load_video_structural_orientation_snapshot,
)
from tests.test_video_structural_orientation_display import (
    _cable_frame,
    _outcome,
    _snapshot,
    _write_video,
)


class VideoStructuralSummaryExportTests(unittest.TestCase):
    def test_missing_frames_are_excluded_from_medians(self) -> None:
        snapshot = _snapshot(
            (
                _outcome(0, valid=True, angle=12.0),
                _outcome(1, valid=False, decoded=False),
                _outcome(3, valid=True, angle=36.0),
            ),
            reported=4,
        )
        summary = summarize_video_structural_snapshot(
            snapshot, sample_id="sample_1", freshness=FRESHNESS_CURRENT
        )
        self.assertEqual(summary.equal_frame_median_deg, 24.0)
        self.assertEqual(summary.pooled_median_deg, 24.0)
        missing = [item for item in summary.frame_summaries if item.frame_index == 1][0]
        self.assertFalse(missing.scientifically_valid)
        self.assertTrue(missing.missing_reason)
        self.assertIsNone(missing.median_angle_relative_nucleus_deg)

    def test_range_filter_uses_original_source_index(self) -> None:
        snapshot = _snapshot(
            (
                _outcome(0, valid=True, angle=10.0),
                _outcome(2, valid=True, angle=20.0),
                _outcome(5, valid=True, angle=30.0),
            ),
            reported=6,
        )
        summary = summarize_video_structural_snapshot(
            snapshot, sample_id="sample_1", freshness=FRESHNESS_CURRENT
        )
        filtered = filter_by_source_frame_range(
            summary.local_values, start_frame_index=2, end_frame_index=5
        )
        self.assertEqual([item.frame_index for item in filtered], [2, 5])

    def test_partial_unknown_coverage_stays_visible(self) -> None:
        snapshot = _snapshot(
            (_outcome(0, valid=True, angle=15.0),),
            reported=None,
            status=DECODE_STATUS_UNKNOWN_COVERAGE,
        )
        summary = summarize_video_structural_snapshot(
            snapshot, sample_id="sample_1", freshness=FRESHNESS_CURRENT
        )
        self.assertIsNotNone(summary.coverage)
        assert summary.coverage is not None
        self.assertIn("unknown reported", summary.coverage.text)


class VideoStructuralAnalysisGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace(self) -> tuple[Path, str, dict]:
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
            nucleus_reference=NucleusReference(x=28.0, y=110.0),
            cutoff_boundary=CutoffBoundary(y=110.0),
            cell_region=CellRegion.from_rect(crop),
        )
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, ann)
        return root, sample_id, row.to_dict() if hasattr(row, "to_dict") else dict(row)

    def _open(self, root: Path) -> MainWindow:
        with patch(
            "actintrack_app.gui.default_workspace_root", return_value=root
        ), patch("actintrack_app.gui.DEFAULT_SOURCE_ROOT", root):
            window = MainWindow()
        window._project_root = root
        return window

    def test_analysis_and_export_use_saved_video_summary(self) -> None:
        root, sample_id, row = self._workspace()
        window = self._open(root)
        try:
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "analyzed")
        finally:
            window.close()

        snapshot = load_video_structural_orientation_snapshot(root, sample_id)
        self.assertIsNotNone(snapshot)
        report = build_analysis_report(root)
        sample = report.sample_details[0]
        self.assertFalse(sample.metrics.orientation_has_valid_result)
        self.assertIsNone(sample.metrics.orientation_median_deg)
        self.assertTrue(sample.metrics.video_orientation_has_valid_result)
        self.assertIsNotNone(sample.metrics.video_orientation_pooled_median_deg)
        self.assertIsNotNone(sample.metrics.video_orientation_equal_frame_median_deg)
        self.assertTrue(sample.metrics.video_orientation_coverage_text)
        summary = report.breed_summaries[0]
        self.assertEqual(summary.samples_with_orientation_results, 0)
        self.assertEqual(summary.samples_with_video_orientation_results, 1)
        self.assertIsNone(summary.avg_orientation_median_deg)

        series = load_video_orientation_series(
            root, sample_id, sample_row=row, sample_label="clip"
        )
        self.assertTrue(series.available)
        self.assertEqual(series.analysis_run_id, snapshot.run_id if snapshot else "")
        self.assertTrue(series.rows)
        self.assertNotIn("time_s", series.rows[0])
        csv_text = measurements_to_csv(series)
        self.assertIn("Sample ID", csv_text)
        self.assertIn("Run ID", csv_text)
        self.assertIn("0-based original decode index", csv_text)
        angle = series.rows[0]["angle_deg"]
        self.assertIn(repr(float(angle)), csv_text)
        self.assertIsNotNone(series.frame_summary_series)
        assert series.frame_summary_series is not None
        frame_csv = measurements_to_csv(series.frame_summary_series)
        self.assertIn("Frame median", frame_csv)
        self.assertIn("Missing reason", frame_csv)

        reopened = load_video_structural_summary_for_sample(root, sample_id, row)
        self.assertTrue(reopened.has_valid_result)
        self.assertEqual(reopened.run_id, series.analysis_run_id)

        image_series = load_orientation_series(root, sample_id)
        self.assertFalse(image_series.available)
        motion = load_metric_measurement_series(
            root, sample_id, MetricId.GENERAL_MOVEMENT
        )
        self.assertFalse(motion.available)

    def test_verified_interval_adds_time_and_stale_hides_medians(self) -> None:
        root, sample_id, row = self._workspace()
        window = self._open(root)
        try:
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                window.run_metrics_for_sample_id(sample_id)
        finally:
            window.close()

        ann = get_sample_annotation(root, sample_id) or {}
        calibrated = merge_calibration_into_annotation(
            ann,
            SampleScientificCalibration().with_acquisition_interval(30.0),
        )
        save_sample_crop_annotation(
            root / METADATA_DIR / CROP_METADATA_JSON, sample_id, calibrated
        )
        series = load_video_orientation_series(root, sample_id, sample_row=row)
        self.assertTrue(series.available)
        self.assertEqual(series.rows[0]["time_s"], 0.0)
        later = [item for item in series.rows if item["frame_index"] == 1]
        if later:
            self.assertEqual(later[0]["time_s"], 30.0)

        changed = dict(calibrated)
        changed_crop = RectROI(10, 8, 112, 112)
        stale_ann = build_sample_annotation(
            sample_id=sample_id,
            group=str(row.get("condition_group_id") or row.get("group") or ""),
            batch_name=str(row.get("batch_name", "clip")),
            batch_id=str(row.get("batch_id", "")),
            original_file=str(row.get("original_filename", "clip.avi")),
            stored_raw_path=str(row.get("stored_path", "")),
            reference_frame_index=0,
            orientation=OrientationState(),
            roi=changed_crop,
            original_dimensions={"width": 128, "height": 128},
            oriented_dimensions={"width": 128, "height": 128},
            review_status="approved",
            nucleus_reference=NucleusReference(x=28.0, y=110.0),
            cutoff_boundary=CutoffBoundary(y=110.0),
            cell_region=CellRegion.from_rect(changed_crop),
        )
        save_sample_crop_annotation(
            root / METADATA_DIR / CROP_METADATA_JSON, sample_id, stale_ann
        )
        stale = load_video_structural_summary_for_sample(root, sample_id, row)
        self.assertFalse(stale.has_valid_result)
        self.assertIsNone(stale.pooled_median_deg)
        self.assertIsNone(stale.equal_frame_median_deg)
        report = build_analysis_report(root)
        metrics = report.sample_details[0].metrics
        self.assertFalse(metrics.video_orientation_has_valid_result)
        self.assertIsNone(metrics.video_orientation_pooled_median_deg)
        self.assertNotEqual(metrics.video_orientation_pooled_median_deg, 0.0)

    def test_image_orientation_export_is_unchanged(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        path = draft_structural_orientation_path(root, "img1")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            """
            {
              "has_valid_result": true,
              "analysis_run_id": "img-run",
              "median_angle_relative_nucleus_deg": 21.5,
              "measurements": [
                {"angle_relative_nucleus_deg": 21.5, "x_px": 1.0, "y_px": 2.0, "coherence": 0.7}
              ]
            }
            """.strip(),
            encoding="utf-8",
        )
        series = load_orientation_series(root, "img1")
        self.assertTrue(series.available)
        self.assertEqual(series.metric_id, MetricId.ORIENTATION)
        self.assertEqual(series.summary_value, 21.5)
        self.assertNotIn("frame_index", series.rows[0])
