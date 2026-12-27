"""Compact Analysis window for saved manual Filament Orientation results."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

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
    COLOR_WORKSPACE_DIVIDER,
)
from actintrack_app.manual_filament_orientation_display import (
    ACTION_MISSING,
    ManualFilamentOrientationDisplay,
    current_manual_track_names,
    load_manual_filament_orientation_display,
    manual_filament_orientation_copy_text,
    manual_filament_orientation_csv,
)
from actintrack_app.media_capabilities import SampleMediaType, classify_media_path

WINDOW_OBJECT_NAME = "manualFilamentOrientationWindow"
ALL_LOCATIONS_TOOLTIP = "Median of all accepted local samples in the applied selection."
EQUAL_FRAMES_TOOLTIP = (
    "Median of per-frame equal-filament summaries in the applied selection."
)
EQUAL_FILAMENTS_TOOLTIP = (
    "Median of per-track equal-frame summaries in the applied selection."
)
PENDING_FILTER_HINT = "Apply filter to update results, copy, and export."


class ManualFilamentOrientationWindow(QMainWindow):
    """Read-only Analysis view over one sample's saved manual snapshot."""

    def __init__(
        self,
        root: Path,
        sample_id: str,
        *,
        media_path: Path | None,
        sample_label: str = "",
        nucleus_pending_review: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(WINDOW_OBJECT_NAME)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setStyleSheet(_window_stylesheet())
        self._root = Path(root)
        self._sample_id = str(sample_id)
        self._media_path = None if media_path is None else Path(media_path)
        self._nucleus_pending_review = bool(nucleus_pending_review)
        self._is_still_image = bool(
            self._media_path is not None
            and classify_media_path(self._media_path) is SampleMediaType.IMAGE
        )
        self.setWindowTitle("Manual Filament Orientation")
        self.setMinimumSize(720, 480)
        self.resize(980, 700)
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        header = f"Sample: {sample_label or sample_id}"
        if not self._is_still_image:
            header += (
                "  ·  Source frames are 0-based original indices. "
                "Display frames are source index + 1."
            )
        self.lbl_header = QLabel(header)
        self.lbl_header.setWordWrap(True)
        layout.addWidget(self.lbl_header)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)
        filters = QHBoxLayout()
        filters.setSpacing(8)
        self.list_tracks = QListWidget()
        self.list_tracks.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.list_tracks.setMinimumHeight(88)
        self.list_tracks.setMaximumHeight(140)
        filters.addWidget(self.list_tracks, stretch=1)
        range_col = QVBoxLayout()
        range_col.setSpacing(2)
        self.lbl_frame_start = QLabel("Source frame start (0-based)")
        range_col.addWidget(self.lbl_frame_start)
        self.spin_start = QSpinBox()
        self.spin_start.setMinimum(0)
        self.spin_start.setMaximum(1_000_000)
        range_col.addWidget(self.spin_start)
        self.lbl_frame_end = QLabel("Source frame end (0-based, inclusive)")
        range_col.addWidget(self.lbl_frame_end)
        self.spin_end = QSpinBox()
        self.spin_end.setMinimum(0)
        self.spin_end.setMaximum(1_000_000)
        range_col.addWidget(self.spin_end)
        range_col.addStretch(1)
        filters.addLayout(range_col)
        layout.addLayout(filters)
        summaries = QHBoxLayout()
        summaries.setSpacing(16)
        self.lbl_all_locations = QLabel("All locations: —")
        self.lbl_all_locations.setToolTip(ALL_LOCATIONS_TOOLTIP)
        self.lbl_equal_frames = QLabel("Equal frames: —")
        self.lbl_equal_frames.setToolTip(EQUAL_FRAMES_TOOLTIP)
        self.lbl_equal_filaments = QLabel("Equal filaments: —")
        self.lbl_equal_filaments.setToolTip(EQUAL_FILAMENTS_TOOLTIP)
        summaries.addWidget(self.lbl_all_locations)
        summaries.addWidget(self.lbl_equal_frames)
        summaries.addWidget(self.lbl_equal_filaments)
        summaries.addStretch(1)
        layout.addLayout(summaries)
        if self._is_still_image:
            self.tbl_track_frames = _table(["Track", "Median (°)", "Count"])
            self.tbl_coverage = _table(["Track", "Status", "Reason"])
            self.tbl_frames = _table(
                ["All locations (°)", "Equal filaments (°)", "Count"]
            )
            self.tbl_tracks = _table(["Track", "Median (°)", "Count"])
        else:
            self.tbl_track_frames = _table(
                ["Track", "Source", "Display", "Median (°)", "Count"]
            )
            self.tbl_coverage = _table(["Track", "Source", "Status", "Reason"])
            self.tbl_frames = _table(
                ["Source", "All locations (°)", "Equal filaments (°)", "Count"]
            )
            self.tbl_tracks = _table(
                ["Track", "All locations (°)", "Equal frames (°)", "Count"]
            )
        self.tabs = QTabWidget()
        self.tabs.addTab(self.tbl_track_frames, "Filaments" if self._is_still_image else "Track-frames")
        self.tabs.addTab(self.tbl_coverage, "Coverage")
        self.tabs.addTab(self.tbl_frames, "Frames")
        self.tabs.addTab(self.tbl_tracks, "Tracks")
        if self._is_still_image:
            for widget in (
                self.lbl_frame_start,
                self.spin_start,
                self.lbl_frame_end,
                self.spin_end,
                self.lbl_equal_frames,
            ):
                widget.hide()
            self.tabs.setTabVisible(self.tabs.indexOf(self.tbl_frames), False)
        layout.addWidget(self.tabs, stretch=1)
        actions = QHBoxLayout()
        self.btn_apply = QPushButton("Apply filter")
        self.btn_copy = QPushButton("Copy")
        self.btn_csv = QPushButton("Export CSV")
        actions.addWidget(self.btn_apply)
        actions.addWidget(self.btn_copy)
        actions.addWidget(self.btn_csv)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.btn_apply.clicked.connect(self.refresh)
        self.btn_copy.clicked.connect(self.copy_summaries)
        self.btn_csv.clicked.connect(self.export_csv)
        self.list_tracks.itemSelectionChanged.connect(self._sync_export_buttons)
        self.spin_start.valueChanged.connect(self._sync_export_buttons)
        self.spin_end.valueChanged.connect(self._sync_export_buttons)
        self.tabs.currentChanged.connect(self._restretch_tables)
        self._display: ManualFilamentOrientationDisplay | None = None
        self._base: ManualFilamentOrientationDisplay | None = None
        self._populate_tracks()
        self.refresh()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._restretch_tables()

    def _restretch_tables(self, *_args: object) -> None:
        tables = (
            getattr(self, "tbl_track_frames", None),
            getattr(self, "tbl_coverage", None),
            getattr(self, "tbl_frames", None),
            getattr(self, "tbl_tracks", None),
        )
        for table in tables:
            if table is not None:
                _stretch_table_columns(table)

    def refresh(self) -> None:
        selected = self._pending_track_ids()
        display = load_manual_filament_orientation_display(
            self._root,
            self._sample_id,
            media_path=self._media_path,
            track_ids=selected if self.list_tracks.count() else None,
            source_frame_start=int(self.spin_start.value()),
            source_frame_end=int(self.spin_end.value()),
            nucleus_pending_review=self._nucleus_pending_review,
        )
        self._display = display
        self._base = display
        if not display.is_current:
            self._show_unavailable(display)
            return
        run_tip = f"Run {display.run_id}" if display.run_id else ""
        self.lbl_status.setText(
            f"Spacing {display.spacing_value} {display.spacing_unit}"
        )
        self.lbl_status.setToolTip(run_tip)
        self._set_summary_labels(
            display.video_pooled_median_deg,
            display.equal_frames_median_deg,
            display.equal_filaments_median_deg,
        )
        names = current_manual_track_names(
            self._root, self._sample_id, display.snapshot
        )
        if self._is_still_image:
            track_frame_rows = [
                [
                    item.track_name or names.get(item.track_id, item.track_id),
                    _ui_degrees(item.median_angle_relative_nucleus_deg),
                    str(item.valid_spatial_count),
                ]
                for item in display.track_frames
            ]
            coverage_rows = [
                [
                    names.get(row.track_id, row.track_id),
                    row.status,
                    row.reason,
                ]
                for row in display.coverage
            ]
            frame_rows = [
                [
                    _ui_degrees(item.pooled_median_deg),
                    _ui_degrees(item.equal_filament_median_deg),
                    str(item.accepted_local_count),
                ]
                for item in display.frames
            ]
            track_rows = [
                [
                    item.track_name or names.get(item.track_id, item.track_id),
                    _ui_degrees(item.pooled_median_deg),
                    str(item.accepted_local_count),
                ]
                for item in display.tracks
            ]
        else:
            track_frame_rows = [
                [
                    item.track_name or names.get(item.track_id, item.track_id),
                    str(item.source_frame_index),
                    str(item.display_frame),
                    _ui_degrees(item.median_angle_relative_nucleus_deg),
                    str(item.valid_spatial_count),
                ]
                for item in display.track_frames
            ]
            coverage_rows = [
                [
                    names.get(row.track_id, row.track_id),
                    str(row.frame_index),
                    row.status,
                    row.reason,
                ]
                for row in display.coverage
            ]
            frame_rows = [
                [
                    str(item.source_frame_index),
                    _ui_degrees(item.pooled_median_deg),
                    _ui_degrees(item.equal_filament_median_deg),
                    str(item.accepted_local_count),
                ]
                for item in display.frames
            ]
            track_rows = [
                [
                    item.track_name or names.get(item.track_id, item.track_id),
                    _ui_degrees(item.pooled_median_deg),
                    _ui_degrees(item.equal_frame_median_deg),
                    str(item.accepted_local_count),
                ]
                for item in display.tracks
            ]
        _fill(
            self.tbl_track_frames,
            track_frame_rows,
            tooltips=[item.track_id for item in display.track_frames],
        )
        _fill(
            self.tbl_coverage,
            coverage_rows,
            tooltips=[row.track_id for row in display.coverage],
        )
        _fill(self.tbl_frames, frame_rows)
        _fill(
            self.tbl_tracks,
            track_rows,
            tooltips=[item.track_id for item in display.tracks],
        )
        self._sync_export_buttons()

    def copy_summaries(self) -> None:
        if not self._results_ready_for_export():
            return
        assert self._display is not None
        QGuiApplication.clipboard().setText(
            manual_filament_orientation_copy_text(self._display)
        )

    def export_csv(self) -> None:
        if not self._results_ready_for_export():
            return
        assert self._display is not None
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "Export Manual Filament Orientation",
            f"{self._sample_id}_manual_filament_orientation.csv",
            "CSV (*.csv)",
        )
        if not path:
            return
        if not self._results_ready_for_export():
            return
        Path(path).write_text(
            manual_filament_orientation_csv(self._display),
            encoding="utf-8",
        )

    def _populate_tracks(self) -> None:
        display = load_manual_filament_orientation_display(
            self._root,
            self._sample_id,
            media_path=self._media_path,
            nucleus_pending_review=self._nucleus_pending_review,
        )
        self._base = display
        names = current_manual_track_names(
            self._root, self._sample_id, display.snapshot
        )
        self.list_tracks.blockSignals(True)
        self.list_tracks.clear()
        for track_id in display.available_track_ids:
            item = QListWidgetItem(names.get(track_id, track_id))
            item.setData(Qt.ItemDataRole.UserRole, track_id)
            item.setToolTip(track_id)
            self.list_tracks.addItem(item)
            item.setSelected(True)
        self.list_tracks.blockSignals(False)
        start = 0
        end = 0
        if display.snapshot is not None:
            start = int(display.snapshot.result.frame_start)
            end = int(display.snapshot.result.frame_end)
        elif display.source_frame_end is not None:
            end = int(display.source_frame_end)
        self.spin_start.blockSignals(True)
        self.spin_end.blockSignals(True)
        self.spin_start.setValue(max(0, start))
        self.spin_end.setValue(max(start, end))
        self.spin_start.blockSignals(False)
        self.spin_end.blockSignals(False)

    def _pending_track_ids(self) -> tuple[str, ...]:
        return tuple(
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in self.list_tracks.selectedItems()
        )

    def _pending_selection(self) -> tuple[tuple[str, ...], int, int]:
        return (
            self._pending_track_ids(),
            int(self.spin_start.value()),
            int(self.spin_end.value()),
        )

    def _selection_is_applied(self) -> bool:
        display = self._display
        if display is None or not display.is_current:
            return False
        selected, start, end = self._pending_selection()
        applied_ids = tuple(display.selected_track_ids)
        if self.list_tracks.count():
            applied_ids = tuple(
                track_id
                for track_id in (
                    str(self.list_tracks.item(index).data(Qt.ItemDataRole.UserRole))
                    for index in range(self.list_tracks.count())
                )
                if track_id in set(applied_ids)
            )
            selected = tuple(
                track_id
                for track_id in (
                    str(self.list_tracks.item(index).data(Qt.ItemDataRole.UserRole))
                    for index in range(self.list_tracks.count())
                )
                if track_id in set(selected)
            )
        return (
            selected == applied_ids
            and start == display.source_frame_start
            and end == display.source_frame_end
        )

    def _sync_export_buttons(self, *_args: object) -> None:
        ready = bool(
            self._display is not None
            and self._display.is_current
            and self._selection_is_applied()
        )
        self.btn_copy.setEnabled(ready)
        self.btn_csv.setEnabled(ready)
        if (
            self._display is not None
            and self._display.is_current
            and not self._selection_is_applied()
        ):
            spacing = (
                f"Spacing {self._display.spacing_value} {self._display.spacing_unit}"
            )
            self.lbl_status.setText(f"{spacing}  ·  {PENDING_FILTER_HINT}")

    def _results_ready_for_export(self) -> bool:
        if not self._selection_is_applied():
            self._sync_export_buttons()
            return False
        fresh = load_manual_filament_orientation_display(
            self._root,
            self._sample_id,
            media_path=self._media_path,
            track_ids=self._pending_track_ids() if self.list_tracks.count() else None,
            source_frame_start=int(self.spin_start.value()),
            source_frame_end=int(self.spin_end.value()),
            nucleus_pending_review=self._nucleus_pending_review,
        )
        if not fresh.is_current:
            self._display = fresh
            self._base = fresh
            self._show_unavailable(fresh)
            return False
        self._display = fresh
        return True

    def _show_unavailable(self, display: ManualFilamentOrientationDisplay) -> None:
        self.lbl_status.setText(
            f"{display.missing_reason}\n{display.action or ACTION_MISSING}"
        )
        self.lbl_status.setToolTip(f"Run {display.run_id}" if display.run_id else "")
        self._set_summary_labels(None, None, None)
        self.btn_copy.setEnabled(False)
        self.btn_csv.setEnabled(False)
        for table in (
            self.tbl_track_frames,
            self.tbl_coverage,
            self.tbl_frames,
            self.tbl_tracks,
        ):
            table.setRowCount(0)

    def _set_summary_labels(
        self,
        all_locations: float | None,
        equal_frames: float | None,
        equal_filaments: float | None,
    ) -> None:
        self.lbl_all_locations.setText(f"All locations: {_ui_degrees(all_locations)}")
        self.lbl_equal_frames.setText(f"Equal frames: {_ui_degrees(equal_frames)}")
        self.lbl_equal_filaments.setText(
            f"Equal filaments: {_ui_degrees(equal_filaments)}"
        )


def _window_stylesheet() -> str:
    return f"""
QMainWindow#{WINDOW_OBJECT_NAME} {{
    background-color: {COLOR_WORKSPACE_BACKGROUND};
    color: {COLOR_CONTROL_TEXT};
}}
QMainWindow#{WINDOW_OBJECT_NAME} QWidget {{
    background-color: {COLOR_WORKSPACE_BACKGROUND};
    color: {COLOR_CONTROL_TEXT};
}}
QMainWindow#{WINDOW_OBJECT_NAME} QLabel {{
    color: {COLOR_FIELD_TEXT};
    background-color: transparent;
}}
QMainWindow#{WINDOW_OBJECT_NAME} QListWidget {{
    background-color: {COLOR_EXPLORER_BACKGROUND};
    color: {COLOR_CONTROL_TEXT};
    border: 1px solid {COLOR_CONTROL_BORDER};
    outline: none;
}}
QMainWindow#{WINDOW_OBJECT_NAME} QListWidget::item {{
    color: {COLOR_CONTROL_TEXT};
    padding: 3px 4px;
}}
QMainWindow#{WINDOW_OBJECT_NAME} QListWidget::item:selected {{
    background-color: {COLOR_EXPLORER_SELECTION};
    color: {COLOR_FIELD_TEXT};
}}
QMainWindow#{WINDOW_OBJECT_NAME} QSpinBox {{
    background-color: {COLOR_FIELD_BACKGROUND};
    color: {COLOR_FIELD_TEXT};
    border: 1px solid {COLOR_FIELD_BORDER};
    padding: 2px 4px;
}}
QMainWindow#{WINDOW_OBJECT_NAME} QPushButton {{
    background-color: {COLOR_CONTROL_BACKGROUND};
    color: {COLOR_FIELD_TEXT};
    border: 1px solid {COLOR_CONTROL_BORDER};
    padding: 3px 10px;
}}
QMainWindow#{WINDOW_OBJECT_NAME} QPushButton:disabled {{
    color: {COLOR_CONTROL_TEXT_DISABLED};
    background-color: {COLOR_CONTROL_BACKGROUND_DISABLED};
}}
QMainWindow#{WINDOW_OBJECT_NAME} QTabWidget::pane {{
    border: 1px solid {COLOR_CONTROL_BORDER};
    background-color: {COLOR_WORKSPACE_BACKGROUND};
}}
QMainWindow#{WINDOW_OBJECT_NAME} QTabBar::tab {{
    background-color: {COLOR_CONTROL_BACKGROUND};
    color: {COLOR_CONTROL_TEXT};
    border: 1px solid {COLOR_CONTROL_BORDER};
    padding: 4px 10px;
}}
QMainWindow#{WINDOW_OBJECT_NAME} QTabBar::tab:selected {{
    background-color: {COLOR_EXPLORER_SELECTION};
    color: {COLOR_FIELD_TEXT};
}}
QMainWindow#{WINDOW_OBJECT_NAME} QTableWidget {{
    background-color: {COLOR_WORKSPACE_BACKGROUND};
    alternate-background-color: {COLOR_CONTROL_BACKGROUND};
    color: {COLOR_FIELD_TEXT};
    gridline-color: {COLOR_WORKSPACE_DIVIDER};
    border: none;
}}
QMainWindow#{WINDOW_OBJECT_NAME} QHeaderView::section {{
    background-color: {COLOR_CONTROL_BACKGROUND};
    color: {COLOR_FIELD_TEXT};
    border: 1px solid {COLOR_CONTROL_BORDER};
    padding: 4px 6px;
}}
"""


def _table(headers: list[str]) -> QTableWidget:
    table = QTableWidget()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    table.verticalHeader().setVisible(False)
    table.setAlternatingRowColors(True)
    header = table.horizontalHeader()
    header.setMinimumSectionSize(72)
    header.setDefaultAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )
    header.setStretchLastSection(False)
    _stretch_table_columns(table)
    return table


def _fill(
    table: QTableWidget,
    rows: list[list[str]],
    *,
    tooltips: list[str] | None = None,
) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem(value)
            if c == 0 and tooltips is not None and r < len(tooltips):
                item.setToolTip(tooltips[r])
            table.setItem(r, c, item)
    _stretch_table_columns(table)


def _stretch_table_columns(table: QTableWidget) -> None:
    """Fit headers and cell text, then share leftover width across columns."""
    header = table.horizontalHeader()
    header.setStretchLastSection(False)
    table.resizeColumnsToContents()
    fitted: list[int] = []
    for column in range(table.columnCount()):
        item = table.horizontalHeaderItem(column)
        label = "" if item is None else item.text()
        fitted.append(
            max(
                header.sectionSize(column),
                header.fontMetrics().horizontalAdvance(label) + 18,
                header.minimumSectionSize(),
            )
        )
    available = max(table.viewport().width(), sum(fitted))
    extra = max(0, available - sum(fitted))
    weights = [2 if column in {0, table.columnCount() - 1} else 1 for column in range(table.columnCount())]
    weight_total = sum(weights) or 1
    widths = [
        fitted[column] + (extra * weights[column]) // weight_total
        for column in range(table.columnCount())
    ]
    leftover = available - sum(widths)
    if widths:
        widths[-1] += leftover
    for column, width in enumerate(widths):
        header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
        table.setColumnWidth(column, width)


def _ui_degrees(value: float | None) -> str:
    return "—" if value is None else f"{float(value):.3f}°"
