"""Ownership of the unified right inspector and the image playback strip."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication, QScrollArea

from actintrack_app.gui import MainWindow
from actintrack_app.gui_styles import apply_application_design_system
from actintrack_app.project_manager import create_project_structure


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class InspectorOwnershipTests(unittest.TestCase):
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

    def test_inspector_owns_results_controls_and_actions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = self._open(Path(tmp) / "ws")
            try:
                win.resize(1280, 720)
                win.show()
                for _ in range(4):
                    self.app.processEvents()

                inspector = win._inspector_host
                image = win._image_column
                self.assertTrue(inspector.isAncestorOf(win.lbl_sample_results))
                self.assertFalse(hasattr(win, "lbl_roi_save_status"))
                self.assertTrue(win.lbl_sample_results.text().startswith("SAMPLE RESULTS"))
                self.assertFalse(hasattr(win, "lbl_app_title"))
                self.assertTrue(inspector.isAncestorOf(win.lbl_metric_status))
                self.assertTrue(inspector.isAncestorOf(win.lbl_metric_status_caption))
                self.assertTrue(inspector.isAncestorOf(win.lbl_last_analyzed))
                inspector_layout = inspector.layout()
                ordered = [
                    inspector_layout.itemAt(i).widget()
                    for i in range(inspector_layout.count())
                ]
                self.assertIs(ordered[0], win._metric_status_host)
                self.assertIs(ordered[1], win._sample_results_host)
                self.assertIs(ordered[-1], win._inspector_actions)
                self.assertTrue(inspector.isAncestorOf(win.slider_cell_boundary))
                self.assertTrue(inspector.isAncestorOf(win.btn_select_nucleus))
                self.assertTrue(inspector.isAncestorOf(win.edit_microns_per_pixel))
                self.assertTrue(inspector.isAncestorOf(win.combo_metric_mode))
                self.assertTrue(inspector.isAncestorOf(win.spin_track_points))
                self.assertTrue(inspector.isAncestorOf(win.spin_track_lookahead))
                self.assertTrue(inspector.isAncestorOf(win.btn_metric_analysis))
                self.assertTrue(inspector.isAncestorOf(win.btn_run_metrics))
                self.assertTrue(inspector.isAncestorOf(win.btn_return_full_preview))
                self.assertTrue(inspector.isAncestorOf(win._inspector_actions))

                self.assertTrue(image.isAncestorOf(win.canvas))
                self.assertTrue(image.isAncestorOf(win._sample_playback_host))
                self.assertTrue(image.isAncestorOf(win.btn_playback_toggle))
                self.assertTrue(image.isAncestorOf(win.slider_sample_frame))
                self.assertTrue(image.isAncestorOf(win.chk_playback_loop))
                self.assertFalse(win._sample_playback_host.isAncestorOf(win.btn_run_metrics))
                self.assertFalse(inspector.isAncestorOf(win.canvas))
                self.assertFalse(image.isAncestorOf(win.lbl_sample_results))

                for scroll in inspector.findChildren(QScrollArea):
                    self.assertFalse(scroll.isAncestorOf(win._inspector_actions))
                self.assertTrue(win._metric_settings_host.findChildren(QScrollArea))
                self.assertIsNone(win.__dict__.get("btn_advanced_cutoff"))
                self.assertIsNone(win.__dict__.get("btn_clear_cutoff"))
                self.assertIsNone(win.__dict__.get("btn_interval_30"))
                self.assertIsNone(win.__dict__.get("btn_interval_60"))
                self.assertFalse(win.lbl_nucleus_cutoff_hint.isVisible())
                self.assertEqual(win.slider_cell_boundary.objectName(), "cellBoundarySlider")
                self.assertEqual(
                    win.btn_metric_analysis.height(),
                    win.btn_run_metrics.height(),
                )
                self.assertEqual(
                    win._workbench_action_mode_slot.height(),
                    win.btn_metric_analysis.height(),
                )

                self.assertEqual(win._adjacent_panel_stack.currentIndex(), 0)
                win._show_tracking_settings_view()
                self.assertEqual(win._adjacent_panel_stack.currentIndex(), 1)
                self.assertEqual(win._right_stack.currentIndex(), 0)
                win._show_optical_flow_settings_view()
                self.assertEqual(win._right_stack.currentIndex(), 1)
                win._show_roi_controls_view()
                self.assertEqual(win._adjacent_panel_stack.currentIndex(), 0)

                central = win.centralWidget()
                self.assertAlmostEqual(
                    image.mapTo(central, QPoint(0, image.height())).y(),
                    inspector.mapTo(central, QPoint(0, inspector.height())).y(),
                    delta=2,
                )
                self.assertGreater(win.canvas.height(), 200)
                self.assertEqual(win._workspace_column.layout().contentsMargins().top(), 0)
                self.assertEqual(win.windowTitle(), "")
                self.assertEqual(win.accessibleName(), "ActinTrackCV")
                self.assertFalse(hasattr(win, "lbl_app_title"))
                self.assertFalse(hasattr(win, "_workspace_status_bar"))
            finally:
                win.close()
                self.app.processEvents()
