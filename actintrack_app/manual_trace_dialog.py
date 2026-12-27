"""Dedicated Trace Filaments dialog for one video sample.

Uses PyQt6, matching the existing workbench. Does not compute scientific
measurements.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QColorDialog,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from actintrack_app.gui_canvas import numpy_bgr_to_qimage
from actintrack_app.gui_styles import (
    COLOR_CONTROL_TEXT,
    COLOR_WORKSPACE_BACKGROUND,
    apply_workbench_action_button,
)
from actintrack_app.manual_trace_decode import ManualTraceDecodeError, VerifiedVideoFrames
from actintrack_app.manual_trace_session import ManualTraceSession, ManualTraceSessionError
from actintrack_app.manual_trace_view import (
    LetterboxView,
    display_curve_vertices,
    oriented_to_raw_point,
    raw_to_oriented_points,
)
from actintrack_app.manual_tracks import STATUS_PENDING, ManualTrackError
from actintrack_app.orientation import OrientationState, apply_orientation, oriented_frame_size

if TYPE_CHECKING:
    from actintrack_app.gui import MainWindow

HANDLE_RADIUS_PX = 7.0
FINISH_RADIUS_PX = 10.0


class TraceCanvas(QWidget):
    """Large oriented-frame canvas with letterbox and zoom mapping."""

    point_clicked = pyqtSignal(float, float)
    handle_moved = pyqtSignal(int, float, float)
    handle_deleted = pyqtSignal(int)
    insert_requested = pyqtSignal(int, float, float)
    trace_dragged = pyqtSignal(float, float)
    finish_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._oriented: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._zoom = 1.0
        self._overlays: tuple = ()
        self._editing = False
        self._raw_width = 1
        self._raw_height = 1
        self._orientation = OrientationState()
        self._drag_handle: int | None = None
        self._drag_trace = False
        self._last_raw: tuple[float, float] | None = None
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

    def set_overlays(self, overlays: tuple, *, editing: bool) -> None:
        self._overlays = overlays
        self._editing = editing
        self.update()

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
        )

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

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        self._zoom = min(8.0, max(1.0, self._zoom * factor))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        raw = self._event_raw(event)
        if raw is None:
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
            if self._near_last_point(event.position().x(), event.position().y()):
                self.finish_requested.emit()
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
        self._last_raw = None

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

    def _near_last_point(self, wx: float, wy: float) -> bool:
        overlay = self._selected_overlay()
        view = self.view()
        if overlay is None or view is None or len(overlay.points) < 2:
            return False
        x, y = raw_to_oriented_points(
            overlay.points[-1:],
            raw_width=self._raw_width,
            raw_height=self._raw_height,
            orientation=self._orientation,
        )[0]
        hx, hy = view.oriented_to_widget(x, y)
        return (hx - wx) ** 2 + (hy - wy) ** 2 <= FINISH_RADIUS_PX ** 2

    def _hit_trace(self, wx: float, wy: float) -> bool:
        return self._hit_handle(wx, wy) is not None or self._selected_overlay() is not None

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
    """Resizable video tracing dialog."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        root: Path,
        sample_id: str,
        video_path: Path,
        orientation: OrientationState,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Trace Filaments")
        self.setModal(True)
        self.resize(1180, 760)
        self.setStyleSheet(
            f"QDialog {{ background-color: {COLOR_WORKSPACE_BACKGROUND}; color: {COLOR_CONTROL_TEXT}; }}"
        )
        self._orientation = orientation
        self._reader = VerifiedVideoFrames(video_path)
        raw_width, raw_height = self._reader.raw_size
        self.session = ManualTraceSession(
            root=root,
            sample_id=sample_id,
            source_path=str(video_path),
            source_filename=video_path.name,
            raw_width=raw_width,
            raw_height=raw_height,
            frame_count=self._reader.frame_count,
        )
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
            self._step(-1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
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
        side = QVBoxLayout()
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        side.addWidget(self.lbl_status)
        self.list_tracks = QListWidget()
        self.list_tracks.currentItemChanged.connect(self._on_track_selected)
        side.addWidget(self.list_tracks, stretch=1)
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("Track name")
        side.addWidget(self.edit_name)
        row = QHBoxLayout()
        self.btn_add = QPushButton("Add Track")
        self.btn_color = QPushButton("Color")
        self.btn_rename = QPushButton("Rename")
        for button in (self.btn_add, self.btn_color, self.btn_rename):
            apply_workbench_action_button(button)
            button.setAutoDefault(False)
            button.setDefault(False)
            row.addWidget(button)
        side.addLayout(row)
        self.btn_edit = QPushButton("Edit / Confirm Guide")
        self.btn_missing = QPushButton("Missing")
        self.btn_finish_track = QPushButton("Finish Tracking")
        self.btn_reopen = QPushButton("Reopen")
        self.btn_redraw = QPushButton("Redraw")
        self.btn_cancel = QPushButton("Cancel Edit")
        self.btn_confirm = QPushButton("Confirm")
        for button in (
            self.btn_edit,
            self.btn_missing,
            self.btn_finish_track,
            self.btn_reopen,
            self.btn_redraw,
            self.btn_cancel,
            self.btn_confirm,
        ):
            apply_workbench_action_button(button)
            button.setAutoDefault(False)
            button.setDefault(False)
            side.addWidget(button)
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀")
        self.btn_next = QPushButton("▶")
        self.spin_frame = QSpinBox()
        self.spin_frame.setRange(0, max(0, self.session.frame_count - 1))
        self.btn_prev.setAutoDefault(False)
        self.btn_next.setAutoDefault(False)
        self.btn_prev.setDefault(False)
        self.btn_next.setDefault(False)
        for widget in (self.btn_prev, self.spin_frame, self.btn_next):
            nav.addWidget(widget)
        side.addLayout(nav)
        layout.addLayout(side)
        self.btn_add.clicked.connect(self._add_track)
        self.btn_color.clicked.connect(self._recolor)
        self.btn_rename.clicked.connect(self._rename)
        self.btn_edit.clicked.connect(self._begin_or_confirm_guide)
        self.btn_missing.clicked.connect(lambda: self._run(self.session.mark_selected_missing))
        self.btn_finish_track.clicked.connect(
            lambda: self._run(self.session.finish_selected_tracking)
        )
        self.btn_reopen.clicked.connect(lambda: self._run(self.session.reopen_selected_tracking))
        self.btn_redraw.clicked.connect(lambda: self._run(self.session.redraw))
        self.btn_cancel.clicked.connect(lambda: self._run(self.session.cancel_edit))
        self.btn_confirm.clicked.connect(lambda: self._run(self.session.confirm_edit))
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.spin_frame.valueChanged.connect(self._on_spin)
        self.canvas.point_clicked.connect(self._on_canvas_click)
        self.canvas.handle_moved.connect(self._on_handle_moved)
        self.canvas.handle_deleted.connect(self._on_handle_deleted)
        self.canvas.insert_requested.connect(self._on_insert)
        self.canvas.trace_dragged.connect(self._on_trace_dragged)
        self.canvas.finish_requested.connect(self._finish_from_canvas)

    def _refresh(self) -> None:
        try:
            raw = self._reader.frame(self.session.frame_index)
        except ManualTraceDecodeError as exc:
            QMessageBox.critical(self, "Decode Failed", str(exc))
            return
        oriented = apply_orientation(raw, self._orientation)
        expected = oriented_frame_size(
            self.session.raw_width, self.session.raw_height, self._orientation
        )
        if (oriented.shape[1], oriented.shape[0]) != expected:
            QMessageBox.critical(
                self,
                "Orientation Failed",
                "Oriented frame size does not match the orientation transform.",
            )
            return
        self.canvas.set_frame(
            oriented,
            raw_width=self.session.raw_width,
            raw_height=self.session.raw_height,
            orientation=self._orientation,
        )
        self.canvas.set_overlays(self.session.overlays(), editing=self.session.editing)
        self.spin_frame.blockSignals(True)
        self.spin_frame.setValue(self.session.frame_index)
        self.spin_frame.blockSignals(False)
        self._reload_track_list()
        status = self.session.selected_status() or "no track"
        guide = self.session.reference_frame()
        extra = "" if guide is None else f" · guide from frame {guide}"
        unfinished = " · unfinished edit" if self.session.unfinished else ""
        self.lbl_status.setText(
            f"Frame {self.session.frame_index}/{self.session.frame_count - 1} · {status}{extra}{unfinished}"
        )

    def _reload_track_list(self) -> None:
        self.list_tracks.blockSignals(True)
        self.list_tracks.clear()
        selected_row = 0
        for index, track in enumerate(self.session.document.tracks):
            item = QListWidgetItem(f"{track.name}  [{track.color}]")
            item.setData(Qt.ItemDataRole.UserRole, track.track_id)
            item.setForeground(QColor(track.color))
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
        if value == self.session.frame_index:
            return
        self._run(lambda: self.session.set_frame(int(value)))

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

    def _rename(self) -> None:
        name = self.edit_name.text().strip()
        if not name:
            return
        self._run(lambda: self.session.rename_selected(name))

    def _recolor(self) -> None:
        color = QColorDialog.getColor(parent=self)
        if not color.isValid():
            return
        self._run(lambda: self.session.recolor_selected(color.name()))

    def _begin_or_confirm_guide(self) -> None:
        if self.session.selected_status() == STATUS_PENDING and not self.session.editing:
            self._run(self.session.begin_edit)
            return
        self._run(self.session.begin_edit)

    def _on_canvas_click(self, x: float, y: float) -> None:
        if not self.session.editing:
            if self.session.selected_track_id is None:
                return
            try:
                self.session.begin_edit()
            except ManualTraceSessionError as exc:
                QMessageBox.warning(self, "Trace Filaments", str(exc))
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
        self._run(self.session.confirm_edit)

    def _delete_last_handle(self) -> None:
        if not self.session.editing or not self.session.draft_points:
            return
        self._run(lambda: self.session.delete_handle(len(self.session.draft_points) - 1))

    def _on_enter(self) -> None:
        if self.session.editing:
            self._run(self.session.confirm_edit)
            return
        if self.session.has_eligible_pending():
            self._run(self.session.accept_and_next)
        return

    def _text_edit_has_focus(self) -> bool:
        widget = self.focusWidget()
        return isinstance(widget, (QLineEdit, QAbstractSpinBox))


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
    """Open the video-only tracing dialog for the current workbench sample."""
    if window._project_root is None or window._current_sample is None:
        QMessageBox.information(window, "Trace Filaments", "Select a video sample first.")
        return
    if not window._sample_supports_temporal_tracking():
        QMessageBox.information(
            window,
            "Trace Filaments",
            "Trace Filaments is available for video samples only.",
        )
        return
    path = window._sample_file_path()
    if path is None or not Path(path).is_file():
        QMessageBox.warning(window, "Trace Filaments", "The sample video file is missing.")
        return
    sample_id = str(window._current_sample["sample_id"])
    orientation = window._orientation
    try:
        dialog = TraceFilamentsDialog(
            window,
            root=Path(window._project_root),
            sample_id=sample_id,
            video_path=Path(path),
            orientation=orientation,
        )
    except (ManualTraceDecodeError, ManualTraceSessionError) as exc:
        QMessageBox.critical(window, "Trace Filaments", str(exc))
        return
    dialog.exec()
