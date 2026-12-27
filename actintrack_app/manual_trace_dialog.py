"""Dedicated Trace Filaments dialog for one video or still-image sample.

Uses PyQt6, matching the existing workbench. Does not compute scientific
measurements.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QIcon,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from actintrack_app.gui_canvas import numpy_bgr_to_qimage
from actintrack_app.gui_styles import (
    COLOR_CONTROL_BACKGROUND,
    COLOR_CONTROL_BACKGROUND_DISABLED,
    COLOR_CONTROL_BORDER,
    COLOR_CONTROL_TEXT,
    COLOR_CONTROL_TEXT_DISABLED,
    COLOR_EXPLORER_BACKGROUND,
    COLOR_EXPLORER_SELECTION,
    COLOR_FIELD_BACKGROUND,
    COLOR_FIELD_BORDER,
    COLOR_FIELD_TEXT,
    COLOR_WORKSPACE_BACKGROUND,
    apply_workbench_action_button,
)
from actintrack_app.manual_measurement_freshness import (
    FRESHNESS_CURRENT,
    FRESHNESS_STALE,
    evaluate_manual_measurement_freshness,
)
from actintrack_app.manual_measurement_run import (
    build_manual_measurement_freshness_inputs,
    evaluate_manual_measurement_setup,
)
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    SPACING_UNIT_UM,
    ManualMeasurementSettings,
    load_manual_measurement_settings,
    resolved_restrict_to_analysis_region,
    save_manual_measurement_settings,
)
from actintrack_app.manual_trace_decode import ManualTraceDecodeError, open_trace_source
from actintrack_app.media_capabilities import SampleMediaType, classify_media_path
from actintrack_app.manual_trace_session import ManualTraceSession, ManualTraceSessionError
from actintrack_app.manual_trace_view import (
    LetterboxView,
    display_curve_vertices,
    oriented_to_raw_point,
    raw_to_oriented_points,
)
from actintrack_app.manual_tracks import (
    STATUS_CONFIRMED,
    STATUS_FINISHED,
    STATUS_MISSING,
    STATUS_NOT_STARTED,
    STATUS_PENDING,
    ManualTrackError,
)
from actintrack_app.orientation import OrientationState, apply_orientation, oriented_frame_size

if TYPE_CHECKING:
    from actintrack_app.gui import MainWindow

HANDLE_RADIUS_PX = 7.0
TRACE_SIDE_PANE_WIDTH = 255
TRACE_DIALOG_OBJECT_NAME = "traceFilamentsDialog"
TRACE_SIDE_PANE_OBJECT_NAME = "traceFilamentsSidePane"
FINISH_BUTTON_OFFSET = (16, -28)
MANUAL_ANALYSIS_PATH = "Analysis → Manual Filament Orientation"
STATUS_LABELS = {
    STATUS_NOT_STARTED: "not started",
    STATUS_PENDING: "pending",
    STATUS_CONFIRMED: "confirmed",
    STATUS_MISSING: "missing",
    STATUS_FINISHED: "finished",
}


def _trace_dialog_stylesheet() -> str:
    return f"""
QDialog#{TRACE_DIALOG_OBJECT_NAME} {{
    background-color: {COLOR_WORKSPACE_BACKGROUND};
    color: {COLOR_CONTROL_TEXT};
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QWidget#{TRACE_SIDE_PANE_OBJECT_NAME} {{
    background-color: {COLOR_WORKSPACE_BACKGROUND};
    color: {COLOR_CONTROL_TEXT};
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QLabel {{
    color: {COLOR_FIELD_TEXT};
    background-color: transparent;
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QListWidget {{
    background-color: {COLOR_EXPLORER_BACKGROUND};
    color: {COLOR_CONTROL_TEXT};
    border: 1px solid {COLOR_CONTROL_BORDER};
    outline: none;
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QListWidget::item {{
    color: {COLOR_CONTROL_TEXT};
    padding: 3px 4px;
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QListWidget::item:selected {{
    background-color: {COLOR_EXPLORER_SELECTION};
    color: {COLOR_FIELD_TEXT};
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QLineEdit,
QDialog#{TRACE_DIALOG_OBJECT_NAME} QComboBox,
QDialog#{TRACE_DIALOG_OBJECT_NAME} QCheckBox,
QDialog#{TRACE_DIALOG_OBJECT_NAME} QSpinBox {{
    background-color: {COLOR_FIELD_BACKGROUND};
    color: {COLOR_FIELD_TEXT};
    border: 1px solid {COLOR_FIELD_BORDER};
    padding: 2px 4px;
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QPushButton#traceColorSwatch {{
    border: 1px solid {COLOR_CONTROL_BORDER};
    min-width: 18px;
    max-width: 18px;
    min-height: 18px;
    max-height: 18px;
    padding: 0px;
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QPushButton#traceFinishPoint {{
    background-color: {COLOR_CONTROL_BACKGROUND};
    color: {COLOR_FIELD_TEXT};
    border: 1px solid {COLOR_CONTROL_BORDER};
    padding: 2px 8px;
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QPushButton#traceConfirmTrace {{
    font-weight: 600;
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QSpinBox::up-button,
QDialog#{TRACE_DIALOG_OBJECT_NAME} QSpinBox::down-button {{
    width: 0px;
    height: 0px;
    border: none;
}}
QDialog#{TRACE_DIALOG_OBJECT_NAME} QPushButton:disabled {{
    color: {COLOR_CONTROL_TEXT_DISABLED};
    background-color: {COLOR_CONTROL_BACKGROUND_DISABLED};
}}
"""


def _status_text(status: str | None) -> str:
    if not status:
        return "no filament"
    return STATUS_LABELS.get(status, status.replace("_", " "))


def _fit_wrapped_label(label: QLabel) -> None:
    label.setWordWrap(True)
    policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    policy.setHeightForWidth(True)
    label.setSizePolicy(policy)


def _set_wrapped_text(label: QLabel, text: str) -> None:
    label.setText(text)
    label.updateGeometry()


def _swatch_icon(color: str) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


class TraceCanvas(QWidget):
    """Large oriented-frame canvas with letterbox, zoom, and pan mapping."""

    point_clicked = pyqtSignal(float, float)
    handle_moved = pyqtSignal(int, float, float)
    handle_deleted = pyqtSignal(int)
    insert_requested = pyqtSignal(int, float, float)
    trace_dragged = pyqtSignal(float, float)
    view_changed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._oriented: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._overlays: tuple = ()
        self._editing = False
        self._raw_width = 1
        self._raw_height = 1
        self._orientation = OrientationState()
        self._drag_handle: int | None = None
        self._drag_trace = False
        self._panning = False
        self._last_raw: tuple[float, float] | None = None
        self._last_pan: tuple[float, float] | None = None
        self.setStyleSheet(f"background-color: {COLOR_WORKSPACE_BACKGROUND};")

    def set_frame(
        self,
        oriented: np.ndarray,
        *,
        raw_width: int,
        raw_height: int,
        orientation: OrientationState,
    ) -> None:
        self._oriented = oriented
        self._raw_width = int(raw_width)
        self._raw_height = int(raw_height)
        self._orientation = orientation
        qimg = numpy_bgr_to_qimage(oriented)
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()
        self.view_changed.emit()

    def clear_frame(self) -> None:
        self._oriented = None
        self._pixmap = None
        self._overlays = ()
        self.update()
        self.view_changed.emit()

    def set_overlays(self, overlays: tuple, *, editing: bool) -> None:
        self._overlays = overlays
        self._editing = editing
        self.update()
        self.view_changed.emit()

    def view(self) -> LetterboxView | None:
        if self._oriented is None:
            return None
        height, width = self._oriented.shape[:2]
        return LetterboxView.fit(
            image_width=width,
            image_height=height,
            widget_width=self.width(),
            widget_height=self.height(),
            zoom=self._zoom,
            pan_x=self._pan_x,
            pan_y=self._pan_y,
        )

    def last_point_widget(self) -> tuple[float, float] | None:
        overlay = self._selected_overlay()
        view = self.view()
        if overlay is None or view is None or len(overlay.points) < 2:
            return None
        x, y = raw_to_oriented_points(
            overlay.points[-1:],
            raw_width=self._raw_width,
            raw_height=self._raw_height,
            orientation=self._orientation,
        )[0]
        return view.oriented_to_widget(x, y)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COLOR_WORKSPACE_BACKGROUND))
        view = self.view()
        if self._pixmap is None or view is None:
            return
        target_w = int(round(view.image_width * view.scale))
        target_h = int(round(view.image_height * view.scale))
        painter.drawPixmap(
            int(round(view.offset_x)),
            int(round(view.offset_y)),
            target_w,
            target_h,
            self._pixmap,
        )
        for overlay in self._overlays:
            self._paint_overlay(painter, view, overlay)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.view_changed.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        self._zoom = min(8.0, max(1.0, self._zoom * factor))
        self._clamp_pan()
        self.update()
        self.view_changed.emit()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._last_pan = (event.position().x(), event.position().y())
            return
        raw = self._event_raw(event)
        if raw is None:
            if event.button() == Qt.MouseButton.LeftButton:
                self._panning = True
                self._last_pan = (event.position().x(), event.position().y())
            return
        if self._editing and event.button() == Qt.MouseButton.RightButton:
            handle = self._hit_handle(event.position().x(), event.position().y())
            if handle is not None:
                self.handle_deleted.emit(handle)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._editing:
            handle = self._hit_handle(event.position().x(), event.position().y())
            if handle is not None:
                self._drag_handle = handle
                return
            segment = self._hit_segment(event.position().x(), event.position().y())
            if segment is not None:
                self.insert_requested.emit(segment, raw[0], raw[1])
                return
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier and self._hit_trace(
                event.position().x(), event.position().y()
            ):
                self._drag_trace = True
                self._last_raw = raw
                return
            self.point_clicked.emit(raw[0], raw[1])
            return
        self.point_clicked.emit(raw[0], raw[1])

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._panning and self._last_pan is not None:
            dx = event.position().x() - self._last_pan[0]
            dy = event.position().y() - self._last_pan[1]
            self._pan_x += dx
            self._pan_y += dy
            self._last_pan = (event.position().x(), event.position().y())
            self._clamp_pan()
            self.update()
            self.view_changed.emit()
            return
        raw = self._event_raw(event)
        if raw is None:
            return
        if self._drag_handle is not None:
            self.handle_moved.emit(self._drag_handle, raw[0], raw[1])
            return
        if self._drag_trace and self._last_raw is not None:
            self.trace_dragged.emit(raw[0] - self._last_raw[0], raw[1] - self._last_raw[1])
            self._last_raw = raw

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drag_handle = None
        self._drag_trace = False
        self._panning = False
        self._last_raw = None
        self._last_pan = None

    def _clamp_pan(self) -> None:
        if self._oriented is None:
            self._pan_x = 0.0
            self._pan_y = 0.0
            return
        height, width = self._oriented.shape[:2]
        fitted = LetterboxView.fit(
            image_width=width,
            image_height=height,
            widget_width=self.width(),
            widget_height=self.height(),
            zoom=self._zoom,
        )
        disp_w = fitted.image_width * fitted.scale
        disp_h = fitted.image_height * fitted.scale
        max_x = max(0.0, (disp_w - self.width()) / 2.0 + 24.0)
        max_y = max(0.0, (disp_h - self.height()) / 2.0 + 24.0)
        self._pan_x = min(max(self._pan_x, -max_x), max_x)
        self._pan_y = min(max(self._pan_y, -max_y), max_y)

    def _paint_overlay(self, painter: QPainter, view: LetterboxView, overlay) -> None:
        if len(overlay.points) < 1:
            return
        oriented = raw_to_oriented_points(
            overlay.points,
            raw_width=self._raw_width,
            raw_height=self._raw_height,
            orientation=self._orientation,
        )
        color = QColor(overlay.color)
        if overlay.guide:
            color.setAlpha(110)
        pen = QPen(color, 3.0 if overlay.selected else 2.0)
        painter.setPen(pen)
        vertices = display_curve_vertices(
            oriented,
            image_shape=(view.image_height, view.image_width),
        )
        if len(vertices) >= 2:
            for start, end in zip(vertices[:-1], vertices[1:]):
                x0, y0 = view.oriented_to_widget(float(start[0]), float(start[1]))
                x1, y1 = view.oriented_to_widget(float(end[0]), float(end[1]))
                painter.drawLine(QPoint(int(round(x0)), int(round(y0))), QPoint(int(round(x1)), int(round(y1))))
        if overlay.selected:
            painter.setBrush(color)
            for x, y in oriented:
                wx, wy = view.oriented_to_widget(x, y)
                painter.drawEllipse(QPoint(int(round(wx)), int(round(wy))), 4, 4)

    def _event_raw(self, event: QMouseEvent) -> tuple[float, float] | None:
        view = self.view()
        if view is None:
            return None
        oriented = view.widget_to_oriented(event.position().x(), event.position().y())
        if oriented is None:
            return None
        return oriented_to_raw_point(
            oriented[0],
            oriented[1],
            raw_width=self._raw_width,
            raw_height=self._raw_height,
            orientation=self._orientation,
        )

    def _selected_overlay(self):
        for overlay in self._overlays:
            if overlay.selected:
                return overlay
        return None

    def _hit_handle(self, wx: float, wy: float) -> int | None:
        overlay = self._selected_overlay()
        view = self.view()
        if overlay is None or view is None:
            return None
        oriented = raw_to_oriented_points(
            overlay.points,
            raw_width=self._raw_width,
            raw_height=self._raw_height,
            orientation=self._orientation,
        )
        for index, (x, y) in enumerate(oriented):
            hx, hy = view.oriented_to_widget(x, y)
            if (hx - wx) ** 2 + (hy - wy) ** 2 <= HANDLE_RADIUS_PX ** 2:
                return index
        return None

    def _hit_trace(self, wx: float, wy: float) -> bool:
        return self._hit_handle(wx, wy) is not None or self._hit_segment(wx, wy) is not None

    def _hit_segment(self, wx: float, wy: float) -> int | None:
        overlay = self._selected_overlay()
        view = self.view()
        if overlay is None or view is None or len(overlay.points) < 2:
            return None
        oriented = raw_to_oriented_points(
            overlay.points,
            raw_width=self._raw_width,
            raw_height=self._raw_height,
            orientation=self._orientation,
        )
        best_index = None
        best_dist = 8.0
        for index, ((x0, y0), (x1, y1)) in enumerate(zip(oriented[:-1], oriented[1:])):
            ax, ay = view.oriented_to_widget(x0, y0)
            bx, by = view.oriented_to_widget(x1, y1)
            dist = _point_segment_distance(wx, wy, ax, ay, bx, by)
            if dist < best_dist:
                best_dist = dist
                best_index = index
        return best_index


class TraceFilamentsDialog(QDialog):
    """Resizable tracing dialog for one video or still-image sample."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        root: Path,
        sample_id: str,
        video_path: Path | None = None,
        orientation: OrientationState | None = None,
        media_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(TRACE_DIALOG_OBJECT_NAME)
        self.setWindowTitle("Trace Filaments")
        self.setModal(True)
        self.resize(1180, 760)
        self.setStyleSheet(_trace_dialog_stylesheet())
        source = Path(media_path if media_path is not None else video_path)
        self._orientation = orientation or OrientationState()
        self._is_still_image = classify_media_path(source) is SampleMediaType.IMAGE
        self._reader = open_trace_source(source)
        raw_width, raw_height = self._reader.raw_size
        self.session = ManualTraceSession(
            root=root,
            sample_id=sample_id,
            source_path=str(source),
            source_filename=source.name,
            raw_width=raw_width,
            raw_height=raw_height,
            frame_count=self._reader.frame_count,
        )
        self._settings_commit_error: str | None = None
        self._build_ui()
        self._refresh()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.session.unfinished:
            QMessageBox.warning(
                self,
                "Unfinished Trace",
                "Finish or cancel the unfinished trace before closing.",
            )
            event.ignore()
            return
        self._reader.close()
        super().closeEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if self._text_edit_has_focus():
            super().keyPressEvent(event)
            return
        if event.isAutoRepeat() and event.key() in {
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
        }:
            event.accept()
            return
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter}:
            self._on_enter()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._run(self.session.cancel_edit)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Left:
            if not self._is_still_image:
                self._step(-1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            if not self._is_still_image:
                self._step(1)
            event.accept()
            return
        if event.key() in {Qt.Key.Key_Delete, Qt.Key.Key_Backspace}:
            self._delete_last_handle()
            event.accept()
            return
        super().keyPressEvent(event)

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        self.canvas = TraceCanvas(self)
        layout.addWidget(self.canvas, stretch=1)
        side = QWidget(self)
        side.setObjectName(TRACE_SIDE_PANE_OBJECT_NAME)
        side.setFixedWidth(TRACE_SIDE_PANE_WIDTH)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(8, 8, 8, 8)
        side_layout.setSpacing(6)
        self.lbl_status = QLabel("")
        _fit_wrapped_label(self.lbl_status)
        side_layout.addWidget(self.lbl_status)
        self.lbl_spacing = QLabel("Sample spacing")
        side_layout.addWidget(self.lbl_spacing)
        self.lbl_spacing_help = QLabel(
            "Distance between angle measurements along the trace. Example: 5 px."
        )
        _fit_wrapped_label(self.lbl_spacing_help)
        side_layout.addWidget(self.lbl_spacing_help)
        settings_row = QHBoxLayout()
        self.edit_spacing = QLineEdit()
        self.edit_spacing.setPlaceholderText("e.g. 5")
        self.combo_spacing_unit = QComboBox()
        self.combo_spacing_unit.addItem("px", SPACING_UNIT_PX)
        self.combo_spacing_unit.addItem("µm", SPACING_UNIT_UM)
        settings_row.addWidget(self.edit_spacing, stretch=1)
        settings_row.addWidget(self.combo_spacing_unit)
        side_layout.addLayout(settings_row)
        self.chk_restrict_region = QCheckBox("Limit to analysis region")
        self.chk_restrict_region.setToolTip(
            "Restrict measurements to the saved analysis region."
        )
        side_layout.addWidget(self.chk_restrict_region)
        self.lbl_measurement = QLabel("")
        _fit_wrapped_label(self.lbl_measurement)
        side_layout.addWidget(self.lbl_measurement)
        self.lbl_run_outcome = QLabel("")
        _fit_wrapped_label(self.lbl_run_outcome)
        self.lbl_run_outcome.hide()
        side_layout.addWidget(self.lbl_run_outcome)
        self.list_tracks = QListWidget()
        self.list_tracks.setMinimumHeight(48)
        self.list_tracks.currentItemChanged.connect(self._on_track_selected)
        self.list_tracks.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_tracks.customContextMenuRequested.connect(self._on_track_context_menu)
        side_layout.addWidget(self.list_tracks, stretch=1)
        name_row = QHBoxLayout()
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("Filament name")
        self.btn_color = QPushButton("")
        self.btn_color.setObjectName("traceColorSwatch")
        self.btn_color.setToolTip("Filament color")
        self.btn_color.setAutoDefault(False)
        self.btn_color.setDefault(False)
        name_row.addWidget(self.edit_name, stretch=1)
        name_row.addWidget(self.btn_color)
        side_layout.addLayout(name_row)
        self.btn_add = QPushButton("Add Filament")
        apply_workbench_action_button(self.btn_add, expanding=True)
        self.btn_add.setAutoDefault(False)
        self.btn_add.setDefault(False)
        side_layout.addWidget(self.btn_add)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        self.btn_missing = QPushButton("Missing")
        self.btn_finish_track = QPushButton("Finish Track")
        self.btn_reopen = QPushButton("Reopen")
        self.btn_cancel = QPushButton("Cancel Edit")
        self.btn_confirm = QPushButton("Confirm Trace")
        self.btn_accept_next = QPushButton("Accept && Next")
        self.btn_undo = QPushButton("Undo")
        self.btn_run_metrics = QPushButton("Run Metrics")
        actions = (
            (self.btn_missing, 0, 0),
            (self.btn_finish_track, 0, 1),
            (self.btn_reopen, 1, 0),
            (self.btn_cancel, 1, 1),
            (self.btn_accept_next, 3, 0),
            (self.btn_undo, 3, 1),
        )
        for button, row, column in actions:
            apply_workbench_action_button(button, expanding=True)
            button.setAutoDefault(False)
            button.setDefault(False)
            grid.addWidget(button, row, column)
        apply_workbench_action_button(self.btn_confirm, expanding=True)
        self.btn_confirm.setObjectName("traceConfirmTrace")
        self.btn_confirm.setAutoDefault(False)
        self.btn_confirm.setDefault(False)
        grid.addWidget(self.btn_confirm, 2, 0, 1, 2)
        apply_workbench_action_button(self.btn_run_metrics, expanding=True)
        self.btn_run_metrics.setAutoDefault(False)
        self.btn_run_metrics.setDefault(False)
        grid.addWidget(self.btn_run_metrics, 4, 0, 1, 2)
        side_layout.addLayout(grid)
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀")
        self.btn_next = QPushButton("▶")
        self.spin_frame = QSpinBox()
        self.spin_frame.setRange(1, max(1, self.session.frame_count))
        self.spin_frame.setPrefix("Frame ")
        self.spin_frame.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spin_frame.setKeyboardTracking(False)
        self.btn_prev.setAutoDefault(False)
        self.btn_next.setAutoDefault(False)
        self.btn_prev.setDefault(False)
        self.btn_next.setDefault(False)
        apply_workbench_action_button(self.btn_prev, min_width=36)
        apply_workbench_action_button(self.btn_next, min_width=36)
        for widget in (self.btn_prev, self.spin_frame, self.btn_next):
            nav.addWidget(widget)
        side_layout.addLayout(nav)
        self._nav_widgets = (self.btn_prev, self.spin_frame, self.btn_next)
        if self._is_still_image:
            for widget in (
                self.btn_missing,
                self.btn_finish_track,
                self.btn_reopen,
                self.btn_accept_next,
                *self._nav_widgets,
            ):
                widget.hide()
        layout.addWidget(side)
        self.btn_finish_point = QPushButton("Finish", self.canvas)
        self.btn_finish_point.setObjectName("traceFinishPoint")
        self.btn_finish_point.setAutoDefault(False)
        self.btn_finish_point.setDefault(False)
        self.btn_finish_point.hide()
        self.btn_add.clicked.connect(self._add_track)
        self.btn_color.clicked.connect(self._recolor)
        self.btn_missing.clicked.connect(lambda: self._run(self.session.mark_selected_missing))
        self.btn_finish_track.clicked.connect(
            lambda: self._run(self.session.finish_selected_tracking)
        )
        self.btn_reopen.clicked.connect(lambda: self._run(self.session.reopen_selected_tracking))
        self.btn_cancel.clicked.connect(lambda: self._run(self.session.cancel_edit))
        self.btn_confirm.clicked.connect(self._confirm_trace)
        self.btn_accept_next.clicked.connect(lambda: self._run(self.session.accept_and_next))
        self.btn_undo.clicked.connect(lambda: self._run(self.session.undo_last))
        self.btn_run_metrics.clicked.connect(self._run_metrics_from_editor)
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.btn_finish_point.clicked.connect(self._finish_from_canvas)
        self.spin_frame.valueChanged.connect(self._on_spin)
        self.canvas.point_clicked.connect(self._on_canvas_click)
        self.canvas.handle_moved.connect(self._on_handle_moved)
        self.canvas.handle_deleted.connect(self._on_handle_deleted)
        self.canvas.insert_requested.connect(self._on_insert)
        self.canvas.trace_dragged.connect(self._on_trace_dragged)
        self.canvas.view_changed.connect(self._place_finish_button)
        self.edit_spacing.editingFinished.connect(self._save_measurement_settings)
        self.combo_spacing_unit.currentIndexChanged.connect(self._save_measurement_settings)
        self.chk_restrict_region.toggled.connect(self._save_measurement_settings)
        self._load_measurement_settings()

    def _refresh(self) -> None:
        decode_ok = True
        try:
            raw = self._reader.frame(self.session.frame_index)
        except ManualTraceDecodeError as exc:
            decode_ok = False
            self.canvas.clear_frame()
            QMessageBox.critical(self, "Decode Failed", str(exc))
        else:
            oriented = apply_orientation(raw, self._orientation)
            expected = oriented_frame_size(
                self.session.raw_width, self.session.raw_height, self._orientation
            )
            if (oriented.shape[1], oriented.shape[0]) != expected:
                decode_ok = False
                self.canvas.clear_frame()
                QMessageBox.critical(
                    self,
                    "Orientation Failed",
                    "Oriented frame size does not match the orientation transform.",
                )
            else:
                self.canvas.set_frame(
                    oriented,
                    raw_width=self.session.raw_width,
                    raw_height=self.session.raw_height,
                    orientation=self._orientation,
                )
                self.canvas.set_overlays(self.session.overlays(), editing=self.session.editing)
        if not decode_ok:
            self.canvas.set_overlays((), editing=False)
        self.spin_frame.blockSignals(True)
        self.spin_frame.setValue(self.session.frame_index + 1)
        self.spin_frame.blockSignals(False)
        self._reload_track_list()
        self._update_status()
        self._update_controls()
        self._update_measurement_status()
        self._place_finish_button()

    def _update_status(self) -> None:
        status = _status_text(self.session.selected_status())
        guide = self.session.reference_frame()
        extra = ""
        if guide is not None:
            extra = f" · guide from frame {guide + 1}"
        unfinished = " · unfinished edit" if self.session.unfinished else ""
        if self._is_still_image:
            _set_wrapped_text(self.lbl_status, f"{status}{unfinished}")
            return
        _set_wrapped_text(
            self.lbl_status,
            f"Frame {self.session.frame_index + 1} of {self.session.frame_count}"
            f" · {status}{extra}{unfinished}",
        )

    def _update_controls(self) -> None:
        selected = self.session.selected_track_id is not None
        status = self.session.selected_status()
        editing = self.session.editing
        unfinished = self.session.unfinished
        finished = status == STATUS_FINISHED
        missing = status == STATUS_MISSING
        self.btn_add.setEnabled(not unfinished)
        self.btn_color.setEnabled(selected and not unfinished)
        video_controls = not self._is_still_image
        self.btn_missing.setEnabled(
            video_controls and selected and not unfinished and not finished
        )
        self.btn_finish_track.setEnabled(
            video_controls and selected and not unfinished and not finished
        )
        self.btn_reopen.setEnabled(
            video_controls and selected and not unfinished and finished
        )
        self.btn_cancel.setEnabled(editing)
        self.btn_confirm.setEnabled(editing and len(self.session.draft_points) >= 2)
        self.btn_accept_next.setEnabled(
            video_controls and self.session.has_eligible_pending()
        )
        self.btn_undo.setEnabled((not unfinished) and bool(self.session.document.undo_stack))
        at_start = self.session.frame_index <= 0
        at_end = self.session.frame_index >= self.session.frame_count - 1
        self.btn_prev.setEnabled(video_controls and (not unfinished) and not at_start)
        self.btn_next.setEnabled(video_controls and (not unfinished) and not at_end)
        self.spin_frame.setEnabled(video_controls and not unfinished)
        self.list_tracks.setEnabled(True)
        setup = self._manual_setup()
        input_error = self._current_settings_input_error()
        run_ready = bool(setup.eligible) and not unfinished and input_error is None
        self.btn_run_metrics.setEnabled(run_ready)
        if unfinished:
            self.btn_run_metrics.setToolTip(
                "Finish or cancel the unfinished trace before Run Metrics."
            )
        elif input_error is not None:
            self.btn_run_metrics.setToolTip(input_error)
        elif not setup.eligible:
            self.btn_run_metrics.setToolTip(self._setup_block_reason(setup))
        else:
            self.btn_run_metrics.setToolTip(
                "Compute saved metrics for this sample. Does not run automatically."
            )
        color = "#4fc3f7"
        if selected:
            for track in self.session.document.tracks:
                if track.track_id == self.session.selected_track_id:
                    color = track.color
                    break
        self.btn_color.setStyleSheet(
            f"background-color: {color}; border: 1px solid {COLOR_CONTROL_BORDER};"
        )

    def _place_finish_button(self) -> None:
        show = self.session.editing and len(self.session.draft_points) >= 2
        point = self.canvas.last_point_widget() if show else None
        if not show or point is None:
            self.btn_finish_point.hide()
            return
        self.btn_finish_point.adjustSize()
        width = self.btn_finish_point.width()
        height = self.btn_finish_point.height()
        x = int(round(point[0] + FINISH_BUTTON_OFFSET[0]))
        y = int(round(point[1] + FINISH_BUTTON_OFFSET[1]))
        x = min(max(4, x), max(4, self.canvas.width() - width - 4))
        y = min(max(4, y), max(4, self.canvas.height() - height - 4))
        self.btn_finish_point.move(x, y)
        self.btn_finish_point.show()
        self.btn_finish_point.raise_()

    def _reload_track_list(self) -> None:
        self.list_tracks.blockSignals(True)
        self.list_tracks.clear()
        selected_row = 0
        for index, track in enumerate(self.session.document.tracks):
            item = QListWidgetItem(_swatch_icon(track.color), track.name)
            item.setData(Qt.ItemDataRole.UserRole, track.track_id)
            self.list_tracks.addItem(item)
            if track.track_id == self.session.selected_track_id:
                selected_row = index
        if self.session.document.tracks:
            self.list_tracks.setCurrentRow(selected_row)
        self.list_tracks.blockSignals(False)

    def _run(self, action) -> None:
        try:
            action()
        except (ManualTraceSessionError, ManualTraceDecodeError, ManualTrackError) as exc:
            QMessageBox.warning(self, "Trace Filaments", str(exc))
        self._refresh()

    def _step(self, delta: int) -> None:
        self._run(lambda: self.session.step_frame(delta))

    def _on_spin(self, value: int) -> None:
        source_index = int(value) - 1
        if source_index == self.session.frame_index:
            return
        self._run(lambda: self.session.set_frame(source_index))

    def _on_track_selected(self, current: QListWidgetItem | None, _previous) -> None:
        if current is None:
            return
        track_id = str(current.data(Qt.ItemDataRole.UserRole))
        if track_id == self.session.selected_track_id:
            return
        self._run(lambda: self.session.select_track(track_id))

    def _add_track(self) -> None:
        name = self.edit_name.text().strip() or f"Filament {len(self.session.document.tracks) + 1}"
        self._run(lambda: self.session.add_named_track(name))
        self.edit_name.clear()

    def _on_track_context_menu(self, pos) -> None:
        item = self.list_tracks.itemAt(pos)
        if item is None:
            return
        track_id = str(item.data(Qt.ItemDataRole.UserRole))
        if self.session.unfinished and track_id != self.session.selected_track_id:
            QMessageBox.warning(
                self,
                "Trace Filaments",
                "Finish or cancel the unfinished trace before continuing.",
            )
            return
        if not self.session.unfinished:
            self._run(lambda: self.session.select_track(track_id))
            if self.session.selected_track_id != track_id:
                return
        status = self.session.selected_status()
        editing = self.session.editing
        finished = status == STATUS_FINISHED
        missing = status == STATUS_MISSING
        menu = QMenu(self)
        act_rename = menu.addAction("Rename…")
        act_edit = menu.addAction("Edit Trace")
        act_redraw = menu.addAction("Redraw Entire Trace")
        act_delete = menu.addAction("Delete Filament…")
        act_rename.setEnabled(not self.session.unfinished)
        act_edit.setEnabled(
            (not editing) and (not finished) and (not missing)
        )
        act_redraw.setEnabled(
            editing or (missing and not finished)
        )
        act_delete.setEnabled(not self.session.unfinished)
        chosen = menu.exec(self.list_tracks.mapToGlobal(pos))
        if chosen is act_rename:
            self._rename_clicked_track()
        elif chosen is act_edit:
            self._begin_or_confirm_guide()
        elif chosen is act_redraw:
            self._run(self.session.redraw)
        elif chosen is act_delete:
            self._delete_clicked_track()

    def _rename_clicked_track(self) -> None:
        current = ""
        if self.session.selected_track_id is not None:
            for track in self.session.document.tracks:
                if track.track_id == self.session.selected_track_id:
                    current = track.name
                    break
        name, accepted = QInputDialog.getText(
            self, "Rename Filament", "Filament name:", text=current
        )
        if not accepted:
            return
        cleaned = str(name).strip()
        if not cleaned:
            return
        self._run(lambda: self.session.rename_selected(cleaned))

    def _delete_clicked_track(self) -> None:
        if self.session.unfinished:
            QMessageBox.warning(
                self,
                "Trace Filaments",
                "Finish or cancel the unfinished trace before continuing.",
            )
            return
        track_id = self.session.selected_track_id
        name = ""
        if track_id is not None:
            for track in self.session.document.tracks:
                if track.track_id == track_id:
                    name = track.name
                    break
        if not name:
            return
        if not self._confirm_delete_filament(name):
            return
        self._run(self.session.delete_selected)

    def _confirm_delete_filament(self, name: str) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Delete Filament")
        box.setText(f'Delete filament "{name}"?')
        box.setInformativeText(
            "This deletes the entire track across all frames."
        )
        delete_btn = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        return box.clickedButton() is delete_btn

    def _recolor(self) -> None:
        color = QColorDialog.getColor(parent=self)
        if not color.isValid():
            return
        self._run(lambda: self.session.recolor_selected(color.name()))

    def _begin_or_confirm_guide(self) -> None:
        self._run(self.session.begin_edit)

    def _confirm_trace(self) -> None:
        self._run(self.session.confirm_edit)

    def _workbench(self):
        parent = self.parent()
        while parent is not None:
            if hasattr(parent, "run_metrics_for_sample_id"):
                return parent
            parent = parent.parent()
        return None

    def _run_metrics_from_editor(self) -> None:
        if self.session.unfinished:
            QMessageBox.warning(
                self,
                "Trace Filaments",
                "Finish or cancel the unfinished trace before Run Metrics.",
            )
            return
        if not self._save_measurement_settings():
            reason = (
                self._current_settings_input_error()
                or self.lbl_measurement.text()
                or "Manual measurement setup is incomplete."
            )
            _set_wrapped_text(self.lbl_measurement, reason)
            self._set_run_outcome("")
            QMessageBox.information(self, "Run Metrics", reason)
            self._update_controls()
            return
        setup = self._manual_setup()
        if not setup.eligible:
            reason = self._setup_block_reason(setup)
            _set_wrapped_text(self.lbl_measurement, reason)
            self._set_run_outcome("")
            QMessageBox.information(self, "Run Metrics", reason)
            self._update_controls()
            return
        workbench = self._workbench()
        if workbench is None:
            message = "Open Trace Filaments from the workbench to Run Metrics."
            self._set_run_outcome(message)
            QMessageBox.warning(self, "Run Metrics", message)
            return
        status = workbench.run_metrics_for_sample_id(
            self.session.sample_id, show_dialog_on_block=True
        )
        self._refresh()
        manual_ok = self._manual_result_is_current()
        method_errors = {}
        if workbench is not None:
            method_errors = (
                workbench.__dict__.get("_metric_method_errors_by_sample") or {}
            ).get(self.session.sample_id, {})
        automatic_failed = any(key != "manual" for key in method_errors)
        if status == "analyzed" and manual_ok and not automatic_failed:
            outcome = MANUAL_ANALYSIS_PATH
        elif manual_ok and (status == "error" or automatic_failed):
            outcome = f"Partial result. {MANUAL_ANALYSIS_PATH}"
        elif status == "analyzed" and not manual_ok:
            setup = self._manual_setup()
            outcome = self._setup_block_reason(setup) if not setup.eligible else (
                "Manual Filament Orientation did not complete."
            )
        elif status == "error":
            outcome = "Run Metrics finished with errors."
        elif status == "running":
            outcome = "Run Metrics is already running."
        else:
            outcome = "Run Metrics could not start."
        self._set_run_outcome(outcome)
        QMessageBox.information(self, "Run Metrics", outcome)

    def _on_canvas_click(self, x: float, y: float) -> None:
        if not self.session.editing:
            if self.session.selected_track_id is None:
                return
            try:
                self.session.begin_edit()
            except ManualTraceSessionError as exc:
                QMessageBox.warning(self, "Trace Filaments", str(exc))
                self._refresh()
                return
            if self.session.draft_points:
                self._refresh()
                return
        try:
            self.session.add_point(x, y)
        except ManualTraceSessionError as exc:
            QMessageBox.warning(self, "Trace Filaments", str(exc))
        self._refresh()

    def _on_handle_moved(self, index: int, x: float, y: float) -> None:
        try:
            self.session.move_handle(index, x, y)
        except (ManualTraceSessionError, IndexError) as exc:
            QMessageBox.warning(self, "Trace Filaments", str(exc))
        self._refresh()

    def _on_handle_deleted(self, index: int) -> None:
        self._run(lambda: self.session.delete_handle(index))

    def _on_insert(self, index: int, x: float, y: float) -> None:
        self._run(lambda: self.session.insert_after(index, x, y))

    def _on_trace_dragged(self, dx: float, dy: float) -> None:
        try:
            self.session.drag_trace(dx, dy)
        except ManualTraceSessionError as exc:
            QMessageBox.warning(self, "Trace Filaments", str(exc))
        self._refresh()

    def _finish_from_canvas(self) -> None:
        self._confirm_trace()

    def _delete_last_handle(self) -> None:
        if not self.session.editing or not self.session.draft_points:
            return
        self._run(lambda: self.session.delete_handle(len(self.session.draft_points) - 1))

    def _on_enter(self) -> None:
        if self.session.editing:
            if len(self.session.draft_points) >= 2:
                self._confirm_trace()
            return
        if (not self._is_still_image) and self.session.has_eligible_pending():
            self._run(self.session.accept_and_next)
        return

    def _load_measurement_settings(self) -> None:
        settings = load_manual_measurement_settings(
            self.session.root, self.session.sample_id
        )
        setup = self._manual_setup()
        self.edit_spacing.blockSignals(True)
        self.combo_spacing_unit.blockSignals(True)
        self.chk_restrict_region.blockSignals(True)
        self.edit_spacing.setText(
            "" if settings.spacing_value is None else repr(float(settings.spacing_value))
        )
        unit = settings.spacing_unit or SPACING_UNIT_PX
        index = self.combo_spacing_unit.findData(unit)
        self.combo_spacing_unit.setCurrentIndex(0 if index < 0 else index)
        self.chk_restrict_region.setChecked(
            resolved_restrict_to_analysis_region(
                settings, region_valid=setup.region_valid
            )
        )
        self.edit_spacing.blockSignals(False)
        self.combo_spacing_unit.blockSignals(False)
        self.chk_restrict_region.blockSignals(False)
        self._settings_commit_error = None

    def _parsed_spacing_field(self) -> tuple[float | None, str | None]:
        text = self.edit_spacing.text().strip()
        if not text:
            return None, None
        try:
            spacing = float(text)
        except ValueError:
            return None, "Spacing must be a positive number."
        if not math.isfinite(spacing) or spacing <= 0.0:
            return None, "Manual measurement spacing must be positive and finite."
        return spacing, None

    def _current_settings_input_error(self) -> str | None:
        _spacing, field_error = self._parsed_spacing_field()
        return field_error or self._settings_commit_error

    def _save_measurement_settings(self, *_args) -> bool:
        spacing, field_error = self._parsed_spacing_field()
        if field_error is not None:
            self._settings_commit_error = field_error
            _set_wrapped_text(self.lbl_measurement, field_error)
            self._set_run_outcome("")
            self._update_controls()
            return False
        unit = str(self.combo_spacing_unit.currentData() or SPACING_UNIT_PX)
        settings = ManualMeasurementSettings(
            spacing_value=spacing,
            spacing_unit=None if spacing is None else unit,
            restrict_to_analysis_region=bool(self.chk_restrict_region.isChecked()),
        )
        try:
            save_manual_measurement_settings(
                self.session.root, self.session.sample_id, settings
            )
        except (OSError, ValueError) as exc:
            self._settings_commit_error = str(exc)
            _set_wrapped_text(self.lbl_measurement, str(exc))
            self._set_run_outcome("")
            self._update_controls()
            return False
        self._settings_commit_error = None
        self._set_run_outcome("")
        self._update_measurement_status()
        self._update_controls()
        return True

    def _set_run_outcome(self, text: str) -> None:
        _set_wrapped_text(self.lbl_run_outcome, text)
        self.lbl_run_outcome.setVisible(bool(text))

    def _nucleus_pending_review(self) -> bool:
        workbench = self._workbench()
        checker = getattr(workbench, "_sample_nucleus_pending_review", None)
        if callable(checker):
            return bool(checker(self.session.sample_id))
        from actintrack_app.annotation_schema import scientific_annotations_from_annotation
        from actintrack_app.metadata import get_sample_annotation
        from actintrack_app.workflow_state import nucleus_requires_alignment_review

        try:
            ann = get_sample_annotation(self.session.root, self.session.sample_id) or {}
        except Exception:
            return False
        if str(ann.get("review_status", "")).strip().lower() == "pending" or bool(
            ann.get("requires_review")
        ):
            return True
        nucleus, cutoff = scientific_annotations_from_annotation(ann)
        return nucleus_requires_alignment_review(nucleus, cutoff)

    def _manual_setup(self):
        return evaluate_manual_measurement_setup(
            self.session.root,
            self.session.sample_id,
            document=self.session.document,
            nucleus_pending_review=self._nucleus_pending_review(),
        )

    def _setup_block_reason(self, setup) -> str:
        reason = setup.reason or "Manual measurement setup is incomplete."
        if reason.rstrip(".") == "Nucleus is pending review":
            return (
                "Nucleus is pending review. On the workbench, check the cell "
                "boundary, Measurement Cutoff, and nucleus, then click Approve Review."
            )
        return reason

    def _manual_result_is_current(self) -> bool:
        inputs = build_manual_measurement_freshness_inputs(
            self.session.root,
            self.session.sample_id,
            source_path=Path(self.session.source_path),
            fallback_frame_count=self.session.frame_count,
            nucleus_pending_review=self._nucleus_pending_review(),
        )
        freshness = evaluate_manual_measurement_freshness(
            self.session.root, self.session.sample_id, inputs
        )
        return (
            freshness.freshness == FRESHNESS_CURRENT
            and freshness.video_median_deg is not None
        )

    def _update_measurement_status(self) -> None:
        input_error = self._current_settings_input_error()
        if input_error is not None:
            _set_wrapped_text(self.lbl_measurement, input_error)
            return
        setup = self._manual_setup()
        if not setup.eligible:
            _set_wrapped_text(
                self.lbl_measurement,
                self._setup_block_reason(setup),
            )
            return
        inputs = build_manual_measurement_freshness_inputs(
            self.session.root,
            self.session.sample_id,
            source_path=Path(self.session.source_path),
            fallback_frame_count=self.session.frame_count,
            nucleus_pending_review=self._nucleus_pending_review(),
        )
        freshness = evaluate_manual_measurement_freshness(
            self.session.root, self.session.sample_id, inputs
        )
        if freshness.freshness == FRESHNESS_STALE:
            _set_wrapped_text(self.lbl_measurement, "Manual measurements are stale.")
            return
        if freshness.freshness != FRESHNESS_CURRENT:
            _set_wrapped_text(
                self.lbl_measurement,
                freshness.reason or "Manual measurements unavailable.",
            )
            return
        median = freshness.video_median_deg
        if median is None:
            _set_wrapped_text(self.lbl_measurement, "Manual measurements unavailable.")
            return
        _set_wrapped_text(self.lbl_measurement, f"Pooled median {float(median):.3f}°")

    def _text_edit_has_focus(self) -> bool:
        widget = self.focusWidget()
        return isinstance(widget, (QLineEdit, QAbstractSpinBox, QComboBox))


def _point_segment_distance(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    length2 = dx * dx + dy * dy
    if length2 <= 1e-12:
        return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
    qx = ax + t * dx
    qy = ay + t * dy
    return ((px - qx) ** 2 + (py - qy) ** 2) ** 0.5


def open_trace_filaments_dialog(window: "MainWindow") -> None:
    """Open the tracing dialog for the current video or still-image sample."""
    if window._project_root is None or window._current_sample is None:
        QMessageBox.information(window, "Trace Filaments", "Select a sample first.")
        return
    path = window._sample_file_path()
    if path is None or not Path(path).is_file():
        QMessageBox.warning(window, "Trace Filaments", "The sample media file is missing.")
        return
    sample_id = str(window._current_sample["sample_id"])
    orientation = window._orientation
    try:
        dialog = TraceFilamentsDialog(
            window,
            root=Path(window._project_root),
            sample_id=sample_id,
            media_path=Path(path),
            orientation=orientation,
        )
    except (ManualTraceDecodeError, ManualTraceSessionError) as exc:
        QMessageBox.critical(window, "Trace Filaments", str(exc))
        return
    dialog.exec()
    refresh_results = getattr(window, "_update_sample_results_panel", None)
    if callable(refresh_results):
        refresh_results()
    refresh_status = getattr(window, "_update_metric_freshness_label", None)
    if callable(refresh_status):
        refresh_status()
