"""Inspector layout refinement: status, compact results, mode-specific settings."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication, QFrame, QLabel, QScrollArea, QScrollBar

from actintrack_app.gui import MainWindow
from actintrack_app.gui_layout_builders import (
    ROI_PREVIEW_PANEL_BASE_WIDTH,
    ROI_PREVIEW_PANEL_MAX_WIDTH,
    populate_sample_results_rows,
)
from actintrack_app.gui_styles import (
    COLOR_INSPECTOR_SCROLL_HANDLE,
    FONT_SIZE_HINT,
    INSPECTOR_BOTTOM_MARGIN,
    INSPECTOR_LEFT_MARGIN,
    INSPECTOR_NUMERIC_FIELD_WIDTH,
    INSPECTOR_RIGHT_CONTENT_INSET,
    INSPECTOR_RIGHT_MARGIN,
    INSPECTOR_SCROLL_OBJECT_NAME,
    INSPECTOR_SCROLLBAR_WIDTH,
    METRIC_STATUS_LABEL_SPACING,
    METRIC_STATUS_TOP_SPACING,
    SAMPLE_RESULTS_LABEL_VALUE_SPACING,
    SAMPLE_RESULTS_PAIR_SPACING,
    SAMPLE_RESULTS_ROW_SPACING,
    STYLE_INSPECTOR_SCROLL,
    STYLE_SAMPLE_RESULTS_LABEL,
    STYLE_SAMPLE_RESULTS_VALUE,
    apply_application_design_system,
)
from actintrack_app.gui_window_chrome import sync_sidebar_safe_area
from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.metric_display import (
    METRIC_STATUS_CAPTION,
    render_metric_status_value,
)
from actintrack_app.project_manager import create_project_structure
from actintrack_app.workflow_state import (
    SAMPLE_RESULT_MISSING,
    build_sample_result_rows,
    format_sample_result_number,
    format_sample_results_summary,
)


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class SampleResultsFormattingTests(unittest.TestCase):
    def test_three_decimal_measurements_keep_trailing_zeros(self) -> None:
        self.assertEqual(format_sample_result_number(5.34), "5.340")
        self.assertEqual(format_sample_result_number(0.02), "0.020")
        self.assertEqual(format_sample_result_number(0.0), "0.000")
        text = format_sample_results_summary(
            sparse_px=5.34,
            sparse_um_s=0.02,
            of_px=4.83,
            of_um_s=0.0,
            toward_nucleus_um_s=0.0,
            orientation_deg=41.1,
            tracks_used=8,
            tracks_requested=10,
            timing_label="60 s between frames",
            timing_confirmed=True,
        )
        self.assertIn("5.340 px/frame", text)
        self.assertIn("0.020 µm/s", text)
        self.assertIn("4.830 px/frame", text)
        self.assertIn("0.000 µm/s", text)
        self.assertIn("8 valid / 10 requested", text)
        self.assertIn("60 s between frames", text)
        self.assertNotIn("41.100°", text)

    def test_image_orientation_uses_three_decimals(self) -> None:
        text = format_sample_results_summary(
            sparse_px=None,
            sparse_um_s=None,
            of_px=None,
            of_um_s=None,
            toward_nucleus_um_s=None,
            orientation_deg=41.1,
            tracks_used=None,
            tracks_requested=None,
            timing_label="",
            timing_confirmed=True,
            has_nucleus=True,
            media_type=SampleMediaType.IMAGE,
        )
        self.assertIn("F-actin Orientation (median)", text)
        self.assertIn("41.100°", text)

    def test_missing_measurements_stay_unavailable(self) -> None:
        rows = build_sample_result_rows(
            sparse_px=None,
            sparse_um_s=None,
            of_px=None,
            of_um_s=None,
            toward_nucleus_um_s=None,
            orientation_deg=None,
            tracks_used=None,
            tracks_requested=None,
            timing_label="",
            timing_confirmed=True,
            has_nucleus=True,
        )
        values = [row.primary for row in rows] + [row.secondary for row in rows]
        self.assertIn(SAMPLE_RESULT_MISSING, values)
        self.assertNotIn("0.000 px/frame", values)
        self.assertNotIn("0.000 µm/s", values)

    def test_metric_status_value_preserves_supported_states(self) -> None:
        self.assertEqual(METRIC_STATUS_CAPTION, "Metric status")
        self.assertEqual(render_metric_status_value("not_analyzed"), "No Metrics")
        self.assertEqual(render_metric_status_value("analyzed"), "Analyzed")
        self.assertEqual(render_metric_status_value("stale"), "Stale")
        self.assertEqual(render_metric_status_value("running"), "Analyzing")
        self.assertEqual(render_metric_status_value("error"), "Error")
        self.assertEqual(render_metric_status_value("unavailable_no_roi"), "Not analyzed")


class InspectorRefinementGuiTests(unittest.TestCase):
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

    def test_status_results_and_compact_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = self._open(Path(tmp) / "ws")
            try:
                win.resize(1280, 720)
                win.show()
                for _ in range(4):
                    self.app.processEvents()

                inspector = win._inspector_host
                self.assertFalse(hasattr(win, "lbl_app_title"))
                self.assertEqual(win.lbl_metric_status_caption.text(), "Metric status")
                self.assertEqual(
                    win.lbl_metric_status.alignment() & Qt.AlignmentFlag.AlignRight,
                    Qt.AlignmentFlag.AlignRight,
                )
                self.assertEqual(win.lbl_sample_results.text(), "SAMPLE RESULTS")

                rows = build_sample_result_rows(
                    sparse_px=5.34,
                    sparse_um_s=0.02,
                    of_px=4.83,
                    of_um_s=0.0,
                    toward_nucleus_um_s=0.0,
                    orientation_deg=None,
                    tracks_used=8,
                    tracks_requested=10,
                    timing_label="60 s between frames",
                    timing_confirmed=True,
                    has_nucleus=True,
                )
                populate_sample_results_rows(win, rows)
                self.app.processEvents()
                texts = [
                    label.text()
                    for label in win._sample_results_rows_host.findChildren(QLabel)
                ]
                self.assertIn("General Movement", texts)
                self.assertIn("5.340 px/frame", texts)
                self.assertIn("0.020 µm/s", texts)
                self.assertIn("0.000 µm/s", texts)
                self.assertTrue(win._sample_results_rows_host.isVisible())
                self.assertFalse(win.lbl_sample_results_detail.isVisible())

                win._current_sample = {
                    "sample_id": "VID1",
                    "media_type": SampleMediaType.VIDEO.value,
                    "stored_path": "raw/cell.mp4",
                }
                win._current_sample_id = "VID1"
                win._base_frame = object()
                win._metric_analysis_view_active = True
                win._preview_mode = "cropped_tracking"
                win._cropped_metric_mode = "template"
                win._sync_media_workbench_visibility(win._workflow_snapshot_for_current())
                win._show_cropped_metric_settings_view()
                self.app.processEvents()
                self.assertEqual(win.spin_track_points.width(), INSPECTOR_NUMERIC_FIELD_WIDTH)
                self.assertEqual(win.spin_track_search.width(), INSPECTOR_NUMERIC_FIELD_WIDTH)
                self.assertGreater(win.combo_track_method.width(), INSPECTOR_NUMERIC_FIELD_WIDTH)
                start_label = next(
                    label
                    for label in win._metric_settings_host.findChildren(QLabel)
                    if label.text() == "Starting Points"
                )
                host = win._metric_settings_host
                label_y = start_label.mapTo(host, start_label.rect().center()).y()
                spin_y = win.spin_track_points.mapTo(
                    host, win.spin_track_points.rect().center()
                ).y()
                self.assertLessEqual(abs(label_y - spin_y), 8)
                self.assertLess(start_label.height(), 28)
                mode_labels = [
                    label.text()
                    for label in win._metric_settings_host.findChildren(QLabel)
                ]
                self.assertIn("Inspection Mode", mode_labels)
                self.assertNotIn("Display / Inspection Mode", mode_labels)

                scrolls = inspector.findChildren(QScrollArea)
                self.assertTrue(scrolls)
                for scroll in scrolls:
                    self.assertEqual(scroll.objectName(), INSPECTOR_SCROLL_OBJECT_NAME)
                    self.assertIn(COLOR_INSPECTOR_SCROLL_HANDLE, scroll.styleSheet())
                    self.assertIn(f"width: {INSPECTOR_SCROLLBAR_WIDTH}px", scroll.styleSheet())
                    bar = scroll.verticalScrollBar()
                    self.assertIsInstance(bar, QScrollBar)
                explorer_scrolls = win.tree_samples.findChildren(QScrollBar)
                for bar in explorer_scrolls:
                    self.assertNotIn(
                        COLOR_INSPECTOR_SCROLL_HANDLE,
                        bar.styleSheet() or "",
                    )
                self.assertNotIn(
                    INSPECTOR_SCROLL_OBJECT_NAME,
                    win.slider_sample_frame.styleSheet() or "",
                )
                self.assertIn("#909090", STYLE_INSPECTOR_SCROLL)
                self.assertIn("add-line:vertical", STYLE_INSPECTOR_SCROLL)
            finally:
                win.close()
                self.app.processEvents()

    def test_inspection_mode_settings_visibility_and_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = self._open(Path(tmp) / "ws")
            try:
                win.resize(1100, 640)
                win.show()
                self.app.processEvents()

                win.spin_track_points.setValue(17)
                win.spin_of_winsize.setValue(21)
                win._current_sample = {
                    "sample_id": "S1",
                    "media_type": SampleMediaType.VIDEO.value,
                    "stored_path": "raw/cell.mp4",
                }
                win._current_sample_id = "S1"
                win._base_frame = object()
                win._metric_analysis_view_active = True
                win._preview_mode = "cropped_tracking"
                win._cropped_metric_mode = "template"
                win._sync_media_workbench_visibility(win._workflow_snapshot_for_current())
                win._show_cropped_metric_settings_view()
                win._update_metric_analysis_button_visibility()
                self.app.processEvents()

                self.assertTrue(win._metric_settings_stack.isVisible())
                self.assertEqual(win._right_stack.currentIndex(), 0)
                self.assertTrue(win.spin_track_points.isVisible())
                self.assertFalse(win.spin_of_winsize.isVisible())
                self.assertEqual(win.spin_track_points.value(), 17)

                win._cropped_metric_mode = "optical_flow"
                win._show_cropped_metric_settings_view()
                self.app.processEvents()
                self.assertEqual(win._right_stack.currentIndex(), 1)
                self.assertTrue(win.spin_of_winsize.isVisible())
                self.assertFalse(win.spin_track_points.isVisible())
                self.assertEqual(win.spin_of_winsize.value(), 21)
                self.assertFalse(win.spin_track_lookahead.isVisible())

                win._cropped_metric_mode = "template"
                win._show_cropped_metric_settings_view()
                self.app.processEvents()
                self.assertEqual(win.spin_track_points.value(), 17)
                self.assertTrue(win.spin_track_points.isVisible())

                win._current_sample = {
                    "sample_id": "IMG1",
                    "media_type": SampleMediaType.IMAGE.value,
                    "stored_path": "raw/cell.jpg",
                }
                win._current_sample_id = "IMG1"
                win._cropped_metric_mode = "orientation"
                win._sync_media_workbench_visibility(win._workflow_snapshot_for_current())
                win._show_cropped_metric_settings_view()
                self.app.processEvents()
                self.assertFalse(win._metric_settings_stack.isVisible())
                self.assertFalse(win.spin_track_points.isVisible())
                self.assertFalse(win.spin_of_winsize.isVisible())
                self.assertEqual(win.combo_metric_mode.currentData(), "orientation")
                self.assertEqual(win.combo_metric_mode.count(), 2)

                actions_bottom = win._inspector_actions.mapTo(
                    win._inspector_host,
                    win._inspector_actions.rect().bottomLeft(),
                ).y()
                self.assertGreater(actions_bottom, win._inspector_host.height() - 40)
            finally:
                win.close()
                self.app.processEvents()


class SampleResultsSpacingTests(unittest.TestCase):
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

    def _row_hosts(self, win: MainWindow) -> list:
        layout = win._sample_results_rows_layout
        return [
            layout.itemAt(i).widget()
            for i in range(layout.count())
            if layout.itemAt(i).widget() is not None
        ]

    def _assert_row_spacing_and_alignment(self, win: MainWindow) -> None:
        hosts = self._row_hosts(win)
        self.assertGreaterEqual(len(hosts), 2)
        self.assertEqual(win._sample_results_rows_layout.spacing(), SAMPLE_RESULTS_ROW_SPACING)
        self.assertGreaterEqual(SAMPLE_RESULTS_ROW_SPACING, 10)
        self.assertLessEqual(SAMPLE_RESULTS_ROW_SPACING, 12)
        for first, second in zip(hosts, hosts[1:]):
            gap = second.mapTo(win._sample_results_rows_host, QPoint(0, 0)).y() - (
                first.mapTo(win._sample_results_rows_host, QPoint(0, first.height())).y()
            )
            self.assertGreaterEqual(gap, 10)
            self.assertLessEqual(gap, 12)
        for host in hosts:
            labels = host.findChildren(QLabel)
            metric_label = labels[0]
            value_labels = labels[1:]
            self.assertTrue(
                metric_label.alignment() & Qt.AlignmentFlag.AlignLeft
            )
            for value in value_labels:
                self.assertTrue(value.alignment() & Qt.AlignmentFlag.AlignRight)
            label_right = metric_label.mapTo(host, QPoint(metric_label.width(), 0)).x()
            value_left = value_labels[0].mapTo(host, QPoint(0, 0)).x()
            self.assertGreaterEqual(
                value_left - label_right,
                SAMPLE_RESULTS_LABEL_VALUE_SPACING - 1,
            )
            if len(value_labels) >= 2:
                primary = value_labels[0]
                secondary = value_labels[1]
                values_layout = primary.parentWidget().layout()
                if values_layout is not None:
                    self.assertEqual(values_layout.spacing(), SAMPLE_RESULTS_PAIR_SPACING)
                primary_bottom = primary.mapTo(host, QPoint(0, primary.height())).y()
                secondary_top = secondary.mapTo(host, QPoint(0, 0)).y()
                pair_gap = secondary_top - primary_bottom
                detail = (
                    f"{metric_label.text()}: gap={pair_gap} "
                    f"primary={primary.geometry().getRect()} "
                    f"hfw={primary.heightForWidth(primary.width())} "
                    f"secondary={secondary.geometry().getRect()} "
                    f"hfw={secondary.heightForWidth(secondary.width())} "
                    f"inspector={win._inspector_host.width()}"
                )
                self.assertGreaterEqual(pair_gap, 0, detail)
                self.assertLessEqual(pair_gap, SAMPLE_RESULTS_PAIR_SPACING + 1, detail)
                self.assertGreaterEqual(
                    primary.height(),
                    primary.heightForWidth(primary.width()),
                    detail,
                )
                self.assertGreaterEqual(
                    secondary.height(),
                    secondary.heightForWidth(secondary.width()),
                    detail,
                )
            self.assertIn(f"font-size: {FONT_SIZE_HINT}px", STYLE_SAMPLE_RESULTS_LABEL)
            self.assertIn(f"font-size: {FONT_SIZE_HINT}px", STYLE_SAMPLE_RESULTS_VALUE)

    def test_video_sample_results_spacing_in_preview_and_metric_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = self._open(Path(tmp) / "ws")
            try:
                win.resize(1280, 720)
                win.show()
                rows = build_sample_result_rows(
                    sparse_px=5.34,
                    sparse_um_s=0.02,
                    of_px=4.83,
                    of_um_s=0.0,
                    toward_nucleus_um_s=-0.25,
                    toward_nucleus_px=-1.5,
                    orientation_deg=None,
                    tracks_used=8,
                    tracks_requested=10,
                    timing_label="60 s between frames",
                    timing_confirmed=True,
                    has_nucleus=True,
                    media_type=SampleMediaType.VIDEO,
                )
                populate_sample_results_rows(win, rows)
                for _ in range(4):
                    self.app.processEvents()
                texts = [
                    label.text()
                    for label in win._sample_results_rows_host.findChildren(QLabel)
                ]
                self.assertIn("5.340 px/frame", texts)
                self.assertIn("Acquisition Interval", texts)
                self.assertIn("60 s between frames", texts)
                self.assertEqual(win.lbl_metric_status_caption.text(), "Metric status")
                self.assertTrue(win.lbl_last_analyzed.text().startswith("Last analyzed:"))
                self.assertEqual(
                    win._inspector_host.layout().contentsMargins().top(),
                    METRIC_STATUS_TOP_SPACING,
                )
                self.assertEqual(
                    win._inspector_host.layout().contentsMargins().left(),
                    INSPECTOR_LEFT_MARGIN,
                )
                self.assertEqual(
                    win._inspector_host.layout().contentsMargins().right(),
                    INSPECTOR_RIGHT_MARGIN,
                )
                status_host_layout = win._metric_status_host.layout()
                self.assertEqual(
                    status_host_layout.spacing(),
                    METRIC_STATUS_LABEL_SPACING,
                )
                self.assertEqual(
                    METRIC_STATUS_LABEL_SPACING,
                    SAMPLE_RESULTS_ROW_SPACING,
                )
                self._assert_row_spacing_and_alignment(win)

                win.resize(980, 640)
                win._inspector_host.setFixedWidth(220)
                for _ in range(4):
                    self.app.processEvents()
                self._assert_row_spacing_and_alignment(win)

                win._metric_analysis_view_active = True
                win._preview_mode = "cropped_tracking"
                populate_sample_results_rows(win, rows)
                for _ in range(4):
                    self.app.processEvents()
                self._assert_row_spacing_and_alignment(win)
            finally:
                win.close()
                self.app.processEvents()

    def test_image_sample_results_spacing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = self._open(Path(tmp) / "ws")
            try:
                win.resize(1100, 640)
                win.show()
                rows = build_sample_result_rows(
                    sparse_px=None,
                    sparse_um_s=None,
                    of_px=None,
                    of_um_s=None,
                    toward_nucleus_um_s=None,
                    orientation_deg=41.1,
                    tracks_used=None,
                    tracks_requested=None,
                    timing_label="",
                    timing_confirmed=True,
                    has_nucleus=True,
                    media_type=SampleMediaType.IMAGE,
                )
                populate_sample_results_rows(win, rows)
                for _ in range(4):
                    self.app.processEvents()
                texts = [
                    label.text()
                    for label in win._sample_results_rows_host.findChildren(QLabel)
                ]
                self.assertIn("F-actin Orientation (median)", texts)
                self.assertIn("41.100°", texts)
                self.assertNotIn("General Movement", texts)
                hosts = self._row_hosts(win)
                self.assertGreaterEqual(len(hosts), 1)
                self.assertEqual(
                    win._sample_results_rows_layout.spacing(),
                    SAMPLE_RESULTS_ROW_SPACING,
                )
                label = hosts[0].findChildren(QLabel)[0]
                value = hosts[0].findChildren(QLabel)[1]
                self.assertTrue(label.alignment() & Qt.AlignmentFlag.AlignLeft)
                self.assertTrue(value.alignment() & Qt.AlignmentFlag.AlignRight)
            finally:
                win.close()
                self.app.processEvents()


class InspectorRightMarginTests(unittest.TestCase):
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

    def _right_inset(self, inspector, widget) -> int:
        right = widget.mapTo(inspector, QPoint(widget.width(), 0)).x()
        return inspector.width() - right

    def _assert_inside_content_rect(self, inspector, widget) -> None:
        self.assertTrue(widget.isVisible())
        left = widget.mapTo(inspector, QPoint(0, 0)).x()
        right = widget.mapTo(inspector, QPoint(widget.width(), 0)).x()
        self.assertGreaterEqual(left, INSPECTOR_LEFT_MARGIN - 1)
        self.assertLessEqual(right, inspector.width() - INSPECTOR_RIGHT_MARGIN + 1)
        self.assertGreaterEqual(self._right_inset(inspector, widget), INSPECTOR_RIGHT_MARGIN - 1)

    def _assert_shared_inspector_margins(self, win: MainWindow) -> None:
        inspector = win._inspector_host
        margins = inspector.layout().contentsMargins()
        self.assertEqual(inspector.maximumWidth(), ROI_PREVIEW_PANEL_MAX_WIDTH)
        self.assertEqual(
            ROI_PREVIEW_PANEL_MAX_WIDTH,
            ROI_PREVIEW_PANEL_BASE_WIDTH + INSPECTOR_RIGHT_CONTENT_INSET,
        )
        self.assertEqual(margins.left(), INSPECTOR_LEFT_MARGIN)
        self.assertEqual(margins.right(), INSPECTOR_RIGHT_MARGIN)
        self.assertEqual(margins.top(), METRIC_STATUS_TOP_SPACING)
        self.assertEqual(margins.bottom(), INSPECTOR_BOTTOM_MARGIN)
        self.assertGreaterEqual(inspector.width(), inspector.minimumWidth())
        self.assertLessEqual(inspector.width(), ROI_PREVIEW_PANEL_MAX_WIDTH)
        content_width = inspector.width() - margins.left() - margins.right()
        previous_content_width = (
            inspector.width()
            - INSPECTOR_RIGHT_CONTENT_INSET
            - INSPECTOR_LEFT_MARGIN
            - (INSPECTOR_RIGHT_MARGIN - INSPECTOR_RIGHT_CONTENT_INSET)
        )
        self.assertEqual(content_width, previous_content_width)
        self.assertEqual(win._sample_results_host.width(), content_width)

    def _video_result_rows(self):
        return build_sample_result_rows(
            sparse_px=5.34,
            sparse_um_s=0.02,
            of_px=4.83,
            of_um_s=0.0,
            toward_nucleus_um_s=-0.25,
            toward_nucleus_px=-1.5,
            orientation_deg=None,
            tracks_used=8,
            tracks_requested=10,
            timing_label="60 s between frames",
            timing_confirmed=True,
            has_nucleus=True,
            media_type=SampleMediaType.VIDEO,
        )

    def _populate_video_results(self, win: MainWindow) -> None:
        win._current_sample = {
            "sample_id": "VID1",
            "media_type": SampleMediaType.VIDEO.value,
            "stored_path": "raw/cell.mp4",
        }
        win._current_sample_id = "VID1"
        win._base_frame = object()
        win._sync_media_workbench_visibility(win._workflow_snapshot_for_current())
        win._update_metric_analysis_button_visibility()
        populate_sample_results_rows(win, self._video_result_rows())

    def test_right_margin_is_shared_across_preview_and_metric_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = self._open(Path(tmp) / "ws")
            try:
                win.resize(1280, 720)
                win.show()
                self._populate_video_results(win)
                for _ in range(4):
                    self.app.processEvents()

                inspector = win._inspector_host
                self._assert_shared_inspector_margins(win)
                preview_width = inspector.width()
                preview_content = win._sample_results_host.width()
                sync_sidebar_safe_area(win)
                self.app.processEvents()
                self._assert_shared_inspector_margins(win)

                self._assert_inside_content_rect(inspector, win.lbl_metric_status)
                self._assert_inside_content_rect(inspector, win.lbl_last_analyzed)
                self._assert_inside_content_rect(inspector, win._sample_results_host)
                value = next(
                    label
                    for label in win._sample_results_rows_host.findChildren(QLabel)
                    if label.text() == "5.340 px/frame"
                )
                self._assert_inside_content_rect(inspector, value)
                self.assertGreaterEqual(
                    self._right_inset(inspector, value),
                    INSPECTOR_RIGHT_MARGIN - 1,
                )
                interval = next(
                    label
                    for label in win._sample_results_rows_host.findChildren(QLabel)
                    if label.text() == "60 s between frames"
                )
                self._assert_inside_content_rect(inspector, interval)
                self.assertLess(value.height(), 22)
                # Qt may wrap the interval with wider system fonts. Require
                # enough room for the text and at most two compact lines.
                line = interval.fontMetrics().height()
                needed = max(line, interval.heightForWidth(interval.width()))
                details = (interval.size(), interval.sizeHint(), line, needed)
                self.assertGreaterEqual(interval.height(), needed, details)
                self.assertLessEqual(interval.height(), 2 * max(line, interval.fontMetrics().lineSpacing()) + 1, details)
                self._assert_inside_content_rect(inspector, win.slider_cell_boundary)
                self._assert_inside_content_rect(inspector, win.edit_microns_per_pixel)
                self._assert_inside_content_rect(inspector, win.btn_metric_analysis)
                self._assert_inside_content_rect(inspector, win.btn_run_metrics)
                preview_scroll = win._roi_preview_host.findChild(QScrollArea)
                self.assertIsNotNone(preview_scroll)
                self._assert_inside_content_rect(inspector, preview_scroll)
                dividers = [
                    frame
                    for frame in inspector.findChildren(QFrame)
                    if frame.frameShape() == QFrame.Shape.HLine and frame.isVisible()
                ]
                self.assertTrue(dividers)
                for divider in dividers:
                    self._assert_inside_content_rect(inspector, divider)

                win._metric_analysis_view_active = True
                win._preview_mode = "cropped_tracking"
                win._cropped_metric_mode = "template"
                win._sync_media_workbench_visibility(win._workflow_snapshot_for_current())
                win._show_cropped_metric_settings_view()
                win._update_metric_analysis_button_visibility()
                populate_sample_results_rows(win, self._video_result_rows())
                for _ in range(4):
                    self.app.processEvents()
                self._assert_shared_inspector_margins(win)
                self.assertEqual(inspector.width(), preview_width)
                self.assertEqual(win._sample_results_host.width(), preview_content)
                self._assert_inside_content_rect(inspector, win.combo_metric_mode)
                self._assert_inside_content_rect(inspector, win.spin_track_points)
                self._assert_inside_content_rect(inspector, win.btn_return_full_preview)
                self._assert_inside_content_rect(inspector, win.btn_run_metrics)
                metric_scrolls = win._metric_settings_host.findChildren(QScrollArea)
                self.assertTrue(metric_scrolls)
                for scroll in metric_scrolls:
                    if scroll.isVisible():
                        self._assert_inside_content_rect(inspector, scroll)
                metric_dividers = [
                    frame
                    for frame in inspector.findChildren(QFrame)
                    if frame.frameShape() == QFrame.Shape.HLine and frame.isVisible()
                ]
                self.assertTrue(metric_dividers)
                for divider in metric_dividers:
                    self._assert_inside_content_rect(inspector, divider)

                import numpy as np

                win.canvas._frame = np.zeros((100, 200, 3), dtype=np.uint8)
                win.canvas._pixmap = QPixmap.fromImage(
                    QImage(200, 100, QImage.Format.Format_RGB888)
                )
                win.canvas._scale = 1.0
                win.canvas._offset_x = 0
                win.canvas._offset_y = 0
                mapped = win.canvas._image_to_widget(70, 50)
                self.assertEqual(win.canvas._widget_to_image(*mapped), (70, 50))
            finally:
                win.close()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
