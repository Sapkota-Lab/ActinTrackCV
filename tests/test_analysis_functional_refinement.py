"""Functional Analysis view refinements: names, filter, px/frame, ranking."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtWidgets import QApplication, QPushButton

from actintrack_app.analysis_service import (
    SampleAnalysisRow,
    SampleMetrics,
    BreedSummaryRow,
    analysis_run_calibration_from_payload,
    build_analysis_report,
    build_breed_comparisons,
    compute_breed_analysis,
    general_movement_px_from_payload,
    toward_nucleus_px_from_payload,
)
from actintrack_app.analysis_view import (
    ALL_CONDITION_GROUPS_LABEL,
    COMPARISON_HEADERS,
    PRIMARY_SUMMARY_HEADERS,
    SAMPLE_DETAIL_HEADERS,
    AnalysisViewWidget,
)
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.explorer_sidebar import sample_sidebar_display_label
from actintrack_app.gui import MainWindow
from actintrack_app.gui_styles import PANEL_MARGIN, apply_application_design_system
from actintrack_app.gui_window_chrome import titlebar_content_inset
from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import (
    draft_optical_flow_path,
    draft_structural_orientation_path,
    draft_tracking_path,
)
from actintrack_app.timing_provenance import implied_px_per_frame
from actintrack_app.workflow_state import (
    build_sample_result_rows,
    format_sample_results_summary,
)


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _write_video(path: Path, frames: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (32, 32),
    )
    for i in range(frames):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :] = (i * 40, 0, 0)
        writer.write(frame)
    writer.release()


def _write_jpg(path: Path) -> None:
    frame = np.zeros((24, 24, 3), dtype=np.uint8)
    frame[:, :] = (40, 180, 180)
    cv2.imwrite(str(path), frame)


def _headers(table) -> list[str]:
    return [
        table.horizontalHeaderItem(i).text() for i in range(table.columnCount())
    ]


def _sample_row(
    *,
    breed: str,
    label: str,
    group_id: str,
    sample_id: str,
    metrics: SampleMetrics,
) -> SampleAnalysisRow:
    return SampleAnalysisRow(
        breed=breed,
        sample_label=label,
        batch_name=label,
        status="Draft tracking result",
        data_status="ok",
        metrics=metrics,
        sample_ids=(sample_id,),
        condition_group_id=group_id,
    )


class AnalysisPayloadPxTests(unittest.TestCase):
    def test_general_movement_px_prefers_persisted_mean_displacement(self) -> None:
        payload = {
            "absolute_velocity_index_um_per_s": 9.99,
            "parameters": {"seconds_per_frame": 60.0, "microns_per_pixel": 0.265},
            "tracking_result": {
                "summary": {"mean_displacement_px_per_frame": 1.25},
            },
        }
        self.assertEqual(general_movement_px_from_payload(payload, 9.99), 1.25)

    def test_toward_nucleus_px_reconstructs_signed_track_geometry(self) -> None:
        payload = {
            "toward_nucleus_velocity_um_per_s": -0.265,
            "parameters": {"seconds_per_frame": 2.0, "microns_per_pixel": 0.5},
            "nucleus_reference": {"x_px": 0.0, "y_px": 0.0},
            "tracking_result": {
                "tracks": [
                    {
                        "points": [
                            {"frame_index": 0, "x_px": 10.0, "y_px": 0.0},
                            {"frame_index": 1, "x_px": 12.0, "y_px": 0.0},
                        ]
                    }
                ]
            },
        }
        px = toward_nucleus_px_from_payload(payload)
        self.assertIsNotNone(px)
        self.assertAlmostEqual(px or 0.0, -2.0)

    def test_toward_nucleus_px_inverts_run_calibration_when_tracks_missing(self) -> None:
        payload = {
            "toward_nucleus_velocity_um_per_s": -0.53,
            "scientific_calibration": {
                "acquisition_interval_s": 2.0,
                "microns_per_pixel": 0.265,
            },
        }
        px = toward_nucleus_px_from_payload(payload)
        expected = implied_px_per_frame(
            -0.53, seconds_per_frame=2.0, microns_per_pixel=0.265
        )
        self.assertAlmostEqual(px or 0.0, expected)
        self.assertLess(px or 0.0, 0.0)

    def test_toward_nucleus_px_does_not_use_missing_calibration(self) -> None:
        payload = {"toward_nucleus_velocity_um_per_s": 0.4}
        self.assertIsNone(toward_nucleus_px_from_payload(payload))
        seconds, microns = analysis_run_calibration_from_payload(payload)
        self.assertIsNone(seconds)
        self.assertIsNone(microns)


class AnalysisAggregationTests(unittest.TestCase):
    def test_group_px_means_use_sample_px_not_converted_um_means(self) -> None:
        first = _sample_row(
            breed="Control",
            label="clip_a.mp4",
            group_id="cg_a",
            sample_id="S1",
            metrics=SampleMetrics(
                general_movement=0.10,
                general_movement_px_per_frame=2.0,
                of_general_movement=0.20,
                of_general_movement_px_per_frame=4.0,
                toward_nucleus_velocity=0.05,
                toward_nucleus_px_per_frame=1.0,
                has_valid_result=True,
                of_has_valid_result=True,
            ),
        )
        second = _sample_row(
            breed="Control",
            label="clip_b.mp4",
            group_id="cg_a",
            sample_id="S2",
            metrics=SampleMetrics(
                general_movement=0.40,
                general_movement_px_per_frame=8.0,
                of_general_movement=0.10,
                of_general_movement_px_per_frame=1.0,
                toward_nucleus_velocity=-0.02,
                toward_nucleus_px_per_frame=-0.5,
                has_valid_result=True,
                of_has_valid_result=True,
            ),
        )
        summary = compute_breed_analysis(
            "Control", [first, second], condition_group_id="cg_a"
        )
        self.assertAlmostEqual(summary.avg_general_movement or 0.0, 0.25)
        self.assertAlmostEqual(summary.avg_general_movement_px_per_frame or 0.0, 5.0)
        self.assertEqual(summary.samples_with_general_movement_px_results, 2)
        self.assertAlmostEqual(summary.avg_of_general_movement_px_per_frame or 0.0, 2.5)
        self.assertAlmostEqual(summary.avg_toward_nucleus_px_per_frame or 0.0, 0.25)
        converted_from_group_um = implied_px_per_frame(
            summary.avg_general_movement or 0.0,
            seconds_per_frame=60.0,
            microns_per_pixel=0.265,
        )
        self.assertNotAlmostEqual(
            summary.avg_general_movement_px_per_frame or 0.0,
            converted_from_group_um,
        )

    def test_missing_px_values_are_excluded_from_group_means(self) -> None:
        with_px = _sample_row(
            breed="Control",
            label="a.mp4",
            group_id="cg_a",
            sample_id="S1",
            metrics=SampleMetrics(
                general_movement=0.10,
                general_movement_px_per_frame=2.0,
                has_valid_result=True,
            ),
        )
        missing_px = _sample_row(
            breed="Control",
            label="b.mp4",
            group_id="cg_a",
            sample_id="S2",
            metrics=SampleMetrics(
                general_movement=0.30,
                general_movement_px_per_frame=None,
                has_valid_result=True,
            ),
        )
        summary = compute_breed_analysis("Control", [with_px, missing_px])
        self.assertAlmostEqual(summary.avg_general_movement or 0.0, 0.20)
        self.assertAlmostEqual(summary.avg_general_movement_px_per_frame or 0.0, 2.0)
        self.assertEqual(summary.samples_with_results, 2)
        self.assertEqual(summary.samples_with_general_movement_px_results, 1)

    def test_comparison_ranking_still_uses_general_movement_um_s(self) -> None:
        slower_um_faster_px = BreedSummaryRow(
            breed="SlowUm",
            sample_count=1,
            samples_with_results=1,
            avg_general_movement=0.10,
            avg_motion_index=0.10,
            avg_downward_velocity=0.01,
            avg_general_movement_px_per_frame=20.0,
        )
        faster_um_slower_px = BreedSummaryRow(
            breed="FastUm",
            sample_count=1,
            samples_with_results=1,
            avg_general_movement=0.40,
            avg_motion_index=0.40,
            avg_downward_velocity=0.02,
            avg_general_movement_px_per_frame=1.0,
        )
        ranked = build_breed_comparisons(
            [slower_um_faster_px, faster_um_slower_px]
        )
        self.assertEqual([row.breed for row in ranked], ["FastUm", "SlowUm"])
        self.assertEqual(ranked[0].avg_general_movement_px_per_frame, 1.0)


class AnalysisReportNamingAndPxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        create_project_structure(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sample_details_use_explorer_filenames(self) -> None:
        group = create_condition_group(self.root, "WT")
        video = self.root / "WT550_0001.mp4"
        _write_video(video)
        _batch, row = create_sample_from_data(self.root, group.id, video)
        report = build_analysis_report(self.root)
        self.assertEqual(len(report.sample_details), 1)
        detail = report.sample_details[0]
        expected = sample_sidebar_display_label(
            row if isinstance(row, dict) else dict(row)
        )
        self.assertEqual(detail.sample_label, expected)
        self.assertEqual(detail.sample_label, "WT550_0001.mp4")
        self.assertNotRegex(detail.sample_label, r"^Sample \d+$")
        self.assertEqual(detail.condition_group_id, group.id)
        self.assertTrue(detail.sample_ids)

    def test_duplicate_filenames_keep_distinct_sample_ids(self) -> None:
        group_a = create_condition_group(self.root, "A")
        group_b = create_condition_group(self.root, "B")
        first = self.root / "src_a" / "clip.mp4"
        second = self.root / "src_b" / "clip.mp4"
        _write_video(first)
        _write_video(second)
        _batch_a, row_a = create_sample_from_data(self.root, group_a.id, first)
        _batch_b, row_b = create_sample_from_data(self.root, group_b.id, second)
        report = build_analysis_report(self.root)
        labels = [row.sample_label for row in report.sample_details]
        ids = [row.sample_ids[0] for row in report.sample_details]
        self.assertEqual(labels, ["clip.mp4", "clip.mp4"])
        self.assertEqual(len(set(ids)), 2)
        self.assertNotEqual(
            (row_a if isinstance(row_a, dict) else dict(row_a))["sample_id"],
            (row_b if isinstance(row_b, dict) else dict(row_b))["sample_id"],
        )

    def test_report_loads_px_frame_from_persisted_runs(self) -> None:
        group = create_condition_group(self.root, "WT")
        video = self.root / "cell.mp4"
        _write_video(video)
        _batch, row = create_sample_from_data(self.root, group.id, video)
        sample_id = str((row if isinstance(row, dict) else dict(row))["sample_id"])
        tracking = draft_tracking_path(self.root, sample_id)
        tracking.parent.mkdir(parents=True, exist_ok=True)
        tracking.write_text(
            json.dumps(
                {
                    "num_tracks_with_valid_steps": 1,
                    "total_valid_steps": 2,
                    "absolute_velocity_index_um_per_s": 0.53,
                    "general_movement_index_um_per_s": 0.53,
                    "downward_velocity_index_um_per_s": 0.1,
                    "toward_nucleus_velocity_um_per_s": -0.265,
                    "parameters": {
                        "seconds_per_frame": 2.0,
                        "microns_per_pixel": 0.265,
                    },
                    "scientific_calibration": {
                        "acquisition_interval_s": 2.0,
                        "microns_per_pixel": 0.265,
                    },
                    "tracking_result": {
                        "summary": {"mean_displacement_px_per_frame": 3.5},
                    },
                    "nucleus_reference": {"x_px": 0.0, "y_px": 0.0},
                }
            ),
            encoding="utf-8",
        )
        optical = draft_optical_flow_path(self.root, sample_id)
        optical.parent.mkdir(parents=True, exist_ok=True)
        optical.write_text(
            json.dumps(
                {
                    "has_valid_result": True,
                    "optical_flow_general_movement_um_s": 0.4,
                    "mean_magnitude_px_frame": 2.25,
                }
            ),
            encoding="utf-8",
        )
        report = build_analysis_report(self.root)
        metrics = report.sample_details[0].metrics
        self.assertAlmostEqual(metrics.general_movement or 0.0, 0.53)
        self.assertAlmostEqual(metrics.general_movement_px_per_frame or 0.0, 3.5)
        self.assertAlmostEqual(metrics.of_general_movement_px_per_frame or 0.0, 2.25)
        self.assertAlmostEqual(metrics.toward_nucleus_velocity or 0.0, -0.265)
        self.assertAlmostEqual(
            metrics.toward_nucleus_px_per_frame or 0.0,
            implied_px_per_frame(
                -0.265, seconds_per_frame=2.0, microns_per_pixel=0.265
            ),
        )
        summary = report.breed_summaries[0]
        self.assertAlmostEqual(summary.avg_general_movement_px_per_frame or 0.0, 3.5)
        self.assertEqual(summary.samples_with_general_movement_px_results, 1)

    def test_image_orientation_does_not_invent_motion_px(self) -> None:
        group = create_condition_group(self.root, "WT")
        image = self.root / "still.jpg"
        _write_jpg(image)
        _batch, row = create_sample_from_data(self.root, group.id, image)
        sample_id = str((row if isinstance(row, dict) else dict(row))["sample_id"])
        path = draft_structural_orientation_path(self.root, sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "has_valid_result": True,
                    "median_angle_relative_nucleus_deg": 41.0,
                    "measurement_count": 6,
                }
            ),
            encoding="utf-8",
        )
        report = build_analysis_report(self.root)
        metrics = report.sample_details[0].metrics
        self.assertTrue(metrics.orientation_has_valid_result)
        self.assertIsNone(metrics.general_movement)
        self.assertIsNone(metrics.general_movement_px_per_frame)
        self.assertIsNone(metrics.toward_nucleus_px_per_frame)
        self.assertEqual(report.sample_details[0].sample_label, "still.jpg")


class AnalysisViewFilterAndColumnsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = _qapp()

    def setUp(self) -> None:
        self.widget = AnalysisViewWidget()
        control = _sample_row(
            breed="Control",
            label="control_clip.mp4",
            group_id="cg_control",
            sample_id="S1",
            metrics=SampleMetrics(
                general_movement=0.12,
                general_movement_px_per_frame=1.5,
                of_general_movement=0.08,
                of_general_movement_px_per_frame=1.1,
                toward_nucleus_velocity=0.05,
                toward_nucleus_px_per_frame=0.4,
                orientation_median_deg=41.25,
                has_valid_result=True,
                of_has_valid_result=True,
                orientation_has_valid_result=True,
            ),
        )
        mutant = _sample_row(
            breed="Mutant",
            label="mutant_clip.mp4",
            group_id="cg_mutant",
            sample_id="S2",
            metrics=SampleMetrics(
                general_movement=0.30,
                general_movement_px_per_frame=2.5,
                of_general_movement=0.22,
                of_general_movement_px_per_frame=1.8,
                toward_nucleus_velocity=0.11,
                toward_nucleus_px_per_frame=0.9,
                has_valid_result=True,
                of_has_valid_result=True,
            ),
        )
        from actintrack_app.analysis_service import AnalysisReport

        self.report = AnalysisReport(
            breed_summaries=[
                BreedSummaryRow(
                    breed="Control",
                    sample_count=1,
                    samples_with_results=1,
                    avg_general_movement=0.12,
                    avg_general_movement_px_per_frame=1.5,
                    samples_with_general_movement_px_results=1,
                    condition_group_id="cg_control",
                ),
                BreedSummaryRow(
                    breed="Mutant",
                    sample_count=1,
                    samples_with_results=1,
                    avg_general_movement=0.30,
                    avg_general_movement_px_per_frame=2.5,
                    samples_with_general_movement_px_results=1,
                    condition_group_id="cg_mutant",
                ),
            ],
            sample_details=[control, mutant],
            breed_comparisons=[],
        )
        self.widget.refresh(self.report)

    def test_tables_show_separate_px_and_um_columns(self) -> None:
        self.assertEqual(_headers(self.widget.tbl_breed_summary), PRIMARY_SUMMARY_HEADERS)
        self.assertEqual(_headers(self.widget.tbl_sample_details), SAMPLE_DETAIL_HEADERS)
        self.assertEqual(_headers(self.widget.tbl_comparison), COMPARISON_HEADERS)
        self.assertFalse(
            self.widget.tbl_sample_details.horizontalHeader().stretchLastSection()
        )
        row = 0
        for r in range(self.widget.tbl_sample_details.rowCount()):
            if self.widget.tbl_sample_details.item(r, 1).text() == "control_clip.mp4":
                row = r
                break
        self.assertEqual(self.widget.tbl_sample_details.item(row, 3).text(), "1.5000")
        self.assertEqual(self.widget.tbl_sample_details.item(row, 4).text(), "0.1200")
        self.assertEqual(self.widget.tbl_sample_details.item(row, 7).text(), "0.4000")
        self.assertEqual(self.widget.tbl_sample_details.item(row, 8).text(), "0.0500")

    def test_condition_group_filter_only_changes_sample_details(self) -> None:
        self.assertEqual(
            self.widget.combo_sample_group_filter.itemText(0),
            ALL_CONDITION_GROUPS_LABEL,
        )
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 2)
        summary_before = self.widget.tbl_breed_summary.rowCount()
        index = self.widget.combo_sample_group_filter.findData("cg_mutant")
        self.widget.combo_sample_group_filter.setCurrentIndex(index)
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 1)
        self.assertEqual(
            self.widget.tbl_sample_details.item(0, 1).text(), "mutant_clip.mp4"
        )
        self.assertEqual(self.widget.tbl_breed_summary.rowCount(), summary_before)
        self.widget.refresh(self.report)
        self.assertEqual(
            self.widget.combo_sample_group_filter.currentData(), "cg_mutant"
        )
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 1)

    def test_refresh_drops_filter_when_group_disappears(self) -> None:
        index = self.widget.combo_sample_group_filter.findData("cg_mutant")
        self.widget.combo_sample_group_filter.setCurrentIndex(index)
        from actintrack_app.analysis_service import AnalysisReport

        remaining = AnalysisReport(
            breed_summaries=[self.report.breed_summaries[0]],
            sample_details=[self.report.sample_details[0]],
            breed_comparisons=[],
        )
        self.widget.refresh(remaining)
        self.assertEqual(
            self.widget.combo_sample_group_filter.currentData(), ""
        )
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 1)

    def test_missing_px_cells_stay_unavailable(self) -> None:
        missing = _sample_row(
            breed="Control",
            label="missing.mp4",
            group_id="cg_control",
            sample_id="S3",
            metrics=SampleMetrics(
                general_movement=0.12,
                has_valid_result=True,
            ),
        )
        from actintrack_app.analysis_service import AnalysisReport

        self.widget.refresh(
            AnalysisReport(
                breed_summaries=[],
                sample_details=[missing],
                breed_comparisons=[],
            )
        )
        self.assertEqual(self.widget.tbl_sample_details.item(0, 3).text(), "—")
        self.assertEqual(self.widget.tbl_sample_details.item(0, 4).text(), "0.1200")
        self.assertNotEqual(self.widget.tbl_sample_details.item(0, 3).text(), "0.0000")

    def test_header_menu_filters_by_condition_group_id(self) -> None:
        header = self.widget.tbl_sample_details.horizontalHeader()
        self.assertEqual(
            header.contextMenuPolicy(),
            Qt.ContextMenuPolicy.CustomContextMenu,
        )
        menu = self.widget.build_sample_group_header_menu()
        labels = [action.text() for action in menu.actions()]
        self.assertEqual(
            labels,
            [ALL_CONDITION_GROUPS_LABEL, "Control", "Mutant"],
        )
        checked = [action.text() for action in menu.actions() if action.isChecked()]
        self.assertEqual(checked, [ALL_CONDITION_GROUPS_LABEL])

        mutant = next(action for action in menu.actions() if action.text() == "Mutant")
        mutant.trigger()
        self.assertEqual(self.widget._sample_group_filter_id, "cg_mutant")
        self.assertEqual(
            self.widget.combo_sample_group_filter.currentData(), "cg_mutant"
        )
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 1)
        self.assertEqual(
            self.widget.tbl_sample_details.item(0, 1).text(), "mutant_clip.mp4"
        )
        self.assertEqual(self.widget.tbl_breed_summary.rowCount(), 2)
        self.assertEqual(self.widget.tbl_comparison.rowCount(), 0)

        synced = self.widget.build_sample_group_header_menu()
        checked = [action.text() for action in synced.actions() if action.isChecked()]
        self.assertEqual(checked, ["Mutant"])

        index = self.widget.combo_sample_group_filter.findData("cg_control")
        self.widget.combo_sample_group_filter.setCurrentIndex(index)
        self.assertEqual(self.widget._sample_group_filter_id, "cg_control")
        after_dropdown = self.widget.build_sample_group_header_menu()
        checked = [
            action.text() for action in after_dropdown.actions() if action.isChecked()
        ]
        self.assertEqual(checked, ["Control"])
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 1)
        self.assertEqual(
            self.widget.tbl_sample_details.item(0, 1).text(), "control_clip.mp4"
        )

        clear = next(
            action
            for action in self.widget.build_sample_group_header_menu().actions()
            if action.text() == ALL_CONDITION_GROUPS_LABEL
        )
        clear.trigger()
        self.assertEqual(self.widget._sample_group_filter_id, "")
        self.assertEqual(self.widget.combo_sample_group_filter.currentData(), "")
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 2)

    def test_header_filter_preserves_sorting_and_refresh(self) -> None:
        self.widget.tbl_sample_details.sortItems(1, Qt.SortOrder.DescendingOrder)
        names = [
            self.widget.tbl_sample_details.item(row, 1).text()
            for row in range(self.widget.tbl_sample_details.rowCount())
        ]
        self.assertEqual(names, ["mutant_clip.mp4", "control_clip.mp4"])

        self.widget.apply_sample_group_filter("cg_control")
        self.widget.refresh(self.report)
        self.assertEqual(
            self.widget.combo_sample_group_filter.currentData(), "cg_control"
        )
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 1)
        self.widget.tbl_sample_details.sortItems(1, Qt.SortOrder.AscendingOrder)
        self.assertEqual(
            self.widget.tbl_sample_details.item(0, 1).text(), "control_clip.mp4"
        )
        self.assertTrue(self.widget.tbl_sample_details.isSortingEnabled())
        self.assertEqual(self.widget.tbl_breed_summary.rowCount(), 2)


class SampleResultsTowardNucleusTests(unittest.TestCase):
    def test_toward_nucleus_shows_px_then_um(self) -> None:
        rows = build_sample_result_rows(
            sparse_px=1.0,
            sparse_um_s=2.0,
            of_px=3.0,
            of_um_s=4.0,
            toward_nucleus_um_s=-0.250,
            toward_nucleus_px=-1.5,
            orientation_deg=None,
            tracks_used=2,
            tracks_requested=2,
            timing_label="60 s between frames",
            timing_confirmed=True,
            has_nucleus=True,
        )
        toward = next(row for row in rows if row.label == "Toward Nucleus")
        self.assertEqual(toward.primary, "-1.500 px/frame")
        self.assertEqual(toward.secondary, "-0.250 µm/s")

    def test_image_results_omit_toward_nucleus_motion(self) -> None:
        text = format_sample_results_summary(
            sparse_px=1.0,
            sparse_um_s=2.0,
            of_px=3.0,
            of_um_s=4.0,
            toward_nucleus_um_s=5.0,
            toward_nucleus_px=6.0,
            orientation_deg=42.5,
            tracks_used=3,
            tracks_requested=5,
            timing_label="6.0 fps",
            timing_confirmed=True,
            has_nucleus=True,
            media_type=SampleMediaType.IMAGE,
        )
        self.assertIn("F-actin Orientation (median)", text)
        self.assertNotIn("Toward Nucleus", text)
        self.assertNotIn("px/frame", text)
        self.assertNotIn("General Movement", text)


class AnalysisNavigationChromeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _qapp()
        apply_application_design_system(cls.app)

    def _open(self, root: Path) -> MainWindow:
        create_project_structure(root)
        with patch(
            "actintrack_app.gui.default_workspace_root", return_value=root
        ), patch("actintrack_app.gui.DEFAULT_SOURCE_ROOT", root):
            return MainWindow()

    def test_analysis_buttons_sit_below_titlebar_inset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = self._open(Path(tmp) / "ws")
            try:
                win.resize(1280, 720)
                win.show()
                win.show_analysis_view()
                for _ in range(8):
                    self.app.processEvents()

                self.assertIsInstance(win.btn_refresh_analysis, QPushButton)
                self.assertTrue(win.btn_refresh_analysis.isVisible())
                self.assertTrue(win.btn_return_to_samples.isVisible())
                self.assertTrue(win.btn_refresh_analysis.isEnabled())
                self.assertTrue(win._analysis_view.isAncestorOf(win.btn_refresh_analysis))
                self.assertFalse(hasattr(win._analysis_view, "lbl_metric_hint"))

                inset = titlebar_content_inset(win)
                refresh_top = win.btn_refresh_analysis.mapTo(
                    win.centralWidget(), QPoint(0, 0)
                ).y()
                self.assertGreaterEqual(refresh_top, inset)
                page_top = win._analysis_page.layout().contentsMargins().top()
                self.assertEqual(page_top, inset + PANEL_MARGIN)

                win.btn_return_to_samples.click()
                for _ in range(4):
                    self.app.processEvents()
                self.assertEqual(win._center_stack.currentIndex(), 0)
            finally:
                win.close()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
