"""Platform window chrome for the workbench sidebar.

macOS uses Qt's expanded client area so the Sample Explorer can paint into
the native title bar while the system traffic lights stay in place. Windows
and Linux keep the default window decorations.
"""

from __future__ import annotations

import sys

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMainWindow, QWidget

from actintrack_app.gui_styles import (
    INSPECTOR_BOTTOM_MARGIN,
    INSPECTOR_LEFT_MARGIN,
    INSPECTOR_RIGHT_MARGIN,
    METRIC_STATUS_TOP_SPACING,
    PANEL_MARGIN,
)


def use_expanded_titlebar() -> bool:
    """True only where Qt maps expanded client area onto the native title bar."""
    return sys.platform == "darwin"


def apply_main_window_chrome(window: QMainWindow) -> None:
    """Extend the macOS client area under the native title bar.

    Leaves Windows and Linux decorations unchanged. Does not remove the
    frame or replace the traffic-light controls.
    """
    if not use_expanded_titlebar():
        return
    window.setWindowFlag(Qt.WindowType.ExpandedClientAreaHint, True)
    window.setWindowFlag(Qt.WindowType.NoTitleBarBackgroundHint, True)
    # Let the sidebar paint through the title-bar area. Content insets are
    # applied separately so the file tree stays below the traffic lights.
    # Qt has no supported API that hides the drawn title text while keeping
    # windowTitle for the OS, accessibility, and window lists.
    window.setAttribute(Qt.WidgetAttribute.WA_LayoutOnEntireRect, True)


def titlebar_content_inset(window: QWidget) -> int:
    """Pixels of native title-bar overlap, or 0 when the client area is not expanded."""
    if not use_expanded_titlebar():
        return 0
    handle = window.windowHandle()
    if handle is None:
        return 0
    return max(0, int(handle.safeAreaMargins().top()))


def _set_layout_top(widget: QWidget | None, top: int, *, left: int, right: int, bottom: int) -> None:
    if widget is None or widget.layout() is None:
        return
    widget.layout().setContentsMargins(left, top, right, bottom)


def sync_sidebar_safe_area(window: QWidget) -> None:
    """Keep interactive content below the native title-bar controls.

    Sidebar, image, and inspector backgrounds fill the expanded client area.
    The explorer tree stays below the traffic lights. The image viewport
    extends to the top edge.
    """
    top = titlebar_content_inset(window)
    host = getattr(window, "_explorer_tree_host", None)
    if host is not None and host.layout() is not None:
        host.layout().setContentsMargins(0, top + PANEL_MARGIN, 0, 0)
    column = getattr(window, "_workspace_column", None)
    if column is not None and column.layout() is not None:
        column.layout().setContentsMargins(0, 0, 0, 0)
    # The viewport fills the expanded client area, including the title-bar
    # band. Traffic lights sit over the explorer, which stays inset.
    _set_layout_top(
        getattr(window, "_image_column", None),
        0,
        left=0,
        right=0,
        bottom=0,
    )
    # Metric status occupies the inspector's upper band after the title was
    # removed. Keep the same inset so native window controls stay clear.
    _set_layout_top(
        getattr(window, "_inspector_host", None),
        METRIC_STATUS_TOP_SPACING,
        left=INSPECTOR_LEFT_MARGIN,
        right=INSPECTOR_RIGHT_MARGIN,
        bottom=INSPECTOR_BOTTOM_MARGIN,
    )
    # Analysis hides the explorer, so the page occupies the title-bar band.
    # Keep navigation and tables below the native window controls.
    analysis_page = getattr(window, "_analysis_page", None)
    if analysis_page is not None and analysis_page.layout() is not None:
        analysis_page.layout().setContentsMargins(
            PANEL_MARGIN,
            top + PANEL_MARGIN,
            PANEL_MARGIN,
            PANEL_MARGIN,
        )
