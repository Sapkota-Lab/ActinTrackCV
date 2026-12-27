"""Full-height sidebar layout and macOS title-bar chrome."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget

from actintrack_app.gui import MainWindow
from actintrack_app.gui_styles import (
    INSPECTOR_BOTTOM_MARGIN,
    INSPECTOR_LEFT_MARGIN,
    INSPECTOR_RIGHT_MARGIN,
    METRIC_STATUS_TOP_SPACING,
    PANEL_MARGIN,
    apply_application_design_system,
)
from actintrack_app.gui_window_chrome import (
    apply_main_window_chrome,
    sync_sidebar_safe_area,
    titlebar_content_inset,
    use_expanded_titlebar,
)
from actintrack_app.project_manager import create_project_structure


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class WindowChromeTests(unittest.TestCase):
    def test_expanded_titlebar_is_macos_only(self) -> None:
        self.assertEqual(use_expanded_titlebar(), sys.platform == "darwin")

    def test_non_darwin_keeps_standard_window_decorations(self) -> None:
        window = QMainWindow()
        with patch("actintrack_app.gui_window_chrome.sys.platform", "win32"):
            apply_main_window_chrome(window)
            self.assertEqual(titlebar_content_inset(window), 0)
        flags = window.windowFlags()
        self.assertFalse(flags & Qt.WindowType.ExpandedClientAreaHint)
        self.assertFalse(flags & Qt.WindowType.NoTitleBarBackgroundHint)
        self.assertFalse(flags & Qt.WindowType.FramelessWindowHint)
        self.assertFalse(
            window.testAttribute(Qt.WidgetAttribute.WA_LayoutOnEntireRect)
        )

    def test_linux_does_not_expand_the_client_area(self) -> None:
        window = QMainWindow()
        with patch("actintrack_app.gui_window_chrome.sys.platform", "linux"):
            apply_main_window_chrome(window)
        self.assertFalse(window.windowFlags() & Qt.WindowType.ExpandedClientAreaHint)
        self.assertFalse(window.windowFlags() & Qt.WindowType.FramelessWindowHint)

    def test_sync_insets_content_without_a_second_sidebar_section(self) -> None:
        host = QWidget()
        QVBoxLayout(host)
        column = QWidget()
        QVBoxLayout(column)
        image_column = QWidget()
        QVBoxLayout(image_column)
        inspector = QWidget()
        QVBoxLayout(inspector)
        analysis_page = QWidget()
        QVBoxLayout(analysis_page)
        window = QWidget()
        window._explorer_tree_host = host
        window._workspace_column = column
        window._image_column = image_column
        window._inspector_host = inspector
        window._analysis_page = analysis_page
        with patch(
            "actintrack_app.gui_window_chrome.titlebar_content_inset",
            return_value=28,
        ):
            sync_sidebar_safe_area(window)
        self.assertEqual(host.layout().contentsMargins().top(), 28 + PANEL_MARGIN)
        self.assertEqual(host.layout().contentsMargins().left(), 0)
        self.assertEqual(column.layout().contentsMargins().top(), 0)
        self.assertEqual(column.layout().contentsMargins().bottom(), 0)
        self.assertEqual(image_column.layout().contentsMargins().top(), 0)
        self.assertEqual(image_column.layout().contentsMargins().left(), 0)
        self.assertEqual(
            inspector.layout().contentsMargins().top(),
            METRIC_STATUS_TOP_SPACING,
        )
        self.assertEqual(
            inspector.layout().contentsMargins().left(),
            INSPECTOR_LEFT_MARGIN,
        )
        self.assertEqual(
            inspector.layout().contentsMargins().right(),
            INSPECTOR_RIGHT_MARGIN,
        )
        self.assertEqual(
            inspector.layout().contentsMargins().bottom(),
            INSPECTOR_BOTTOM_MARGIN,
        )
        self.assertEqual(
            analysis_page.layout().contentsMargins().top(),
            28 + PANEL_MARGIN,
        )


class SidebarGeometryTests(unittest.TestCase):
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

    def test_sidebar_reaches_workspace_bottom_beside_status_and_actions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = self._open(Path(tmp) / "ws")
            try:
                win.resize(1280, 720)
                win.show()
                for _ in range(6):
                    self.app.processEvents()

                sidebar = win._left_sidebar
                column = win._workspace_column
                central = win.centralWidget()

                self.assertFalse(hasattr(win, "_workspace_status_bar"))
                self.assertFalse(sidebar.isAncestorOf(win.btn_metric_analysis))
                self.assertFalse(sidebar.isAncestorOf(win.btn_run_metrics))
                self.assertFalse(win.lbl_workspace.isVisible())

                def bottom(widget: QWidget) -> int:
                    return widget.mapTo(central, QPoint(0, widget.height())).y()

                self.assertAlmostEqual(bottom(sidebar), bottom(column), delta=2)
                self.assertAlmostEqual(bottom(sidebar), central.height(), delta=2)
                self.assertAlmostEqual(sidebar.mapTo(central, QPoint(0, 0)).y(), 0, delta=2)
                self.assertAlmostEqual(win.canvas.mapTo(central, QPoint(0, 0)).y(), 0, delta=2)
                self.assertGreaterEqual(
                    win.canvas.mapTo(central, QPoint(0, 0)).x(),
                    sidebar.mapTo(central, QPoint(sidebar.width(), 0)).x(),
                )
                tree_top = win.tree_samples.mapTo(central, QPoint(0, 0)).y()
                self.assertGreaterEqual(tree_top, titlebar_content_inset(win))

                if sys.platform == "darwin":
                    flags = win.windowFlags()
                    self.assertTrue(flags & Qt.WindowType.ExpandedClientAreaHint)
                    self.assertTrue(flags & Qt.WindowType.NoTitleBarBackgroundHint)
                    self.assertFalse(flags & Qt.WindowType.FramelessWindowHint)
                    self.assertTrue(
                        win.testAttribute(Qt.WidgetAttribute.WA_LayoutOnEntireRect)
                    )
                else:
                    self.assertFalse(
                        win.windowFlags() & Qt.WindowType.ExpandedClientAreaHint
                    )

                for size in ((1100, 640), (1400, 860)):
                    win.resize(*size)
                    for _ in range(4):
                        self.app.processEvents()
                    self.assertAlmostEqual(bottom(sidebar), central.height(), delta=2)
                    self.assertAlmostEqual(bottom(column), central.height(), delta=2)
            finally:
                win.close()
                self.app.processEvents()
