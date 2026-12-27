"""Compact Analysis window for saved manual Filament Orientation results."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from actintrack_app.manual_filament_orientation_display import (
    ACTION_MISSING,
    ManualFilamentOrientationDisplay,
    load_manual_filament_orientation_display,
    manual_filament_orientation_copy_text,
    manual_filament_orientation_csv,
    summarize_saved_manual_snapshot,
)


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
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._root = Path(root)
        self._sample_id = str(sample_id)
        self._media_path = None if media_path is None else Path(media_path)
        self._nucleus_pending_review = bool(nucleus_pending_review)
        self.setWindowTitle("Manual Filament Orientation")
        self.resize(860, 620)
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        self.lbl_header = QLabel(
            f"Sample: {sample_label or sample_id}\n"
            "Source frames are 0-based original indices. "
            "Display frames are source index + 1."
        )
        self.lbl_header.setWordWrap(True)
        layout.addWidget(self.lbl_header)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)
        filters = QHBoxLayout()
        self.list_tracks = QListWidget()
        self.list_tracks.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.list_tracks.setMaximumHeight(90)
        filters.addWidget(self.list_tracks, stretch=1)
        range_col = QVBoxLayout()
        range_col.addWidget(QLabel("Source frame start (0-based)"))
        self.spin_start = QSpinBox()
        self.spin_start.setMinimum(0)
        self.spin_start.setMaximum(1_000_000)
        range_col.addWidget(self.spin_start)
        range_col.addWidget(QLabel("Source frame end (0-based, inclusive)"))
        self.spin_end = QSpinBox()
        self.spin_end.setMinimum(0)
        self.spin_end.setMaximum(1_000_000)
        range_col.addWidget(self.spin_end)
        filters.addLayout(range_col)
        layout.addLayout(filters)
        self.lbl_summaries = QLabel("")
        self.lbl_summaries.setWordWrap(True)
        layout.addWidget(self.lbl_summaries)
        self.tbl_track_frames = _table(
            ["Track", "Source frame", "Display frame", "Median (°)", "Valid spatial count"]
        )
        self.tbl_coverage = _table(["Track", "Source frame", "Status", "Reason"])
        self.tbl_frames = _table(
            ["Source frame", "Pooled median (°)", "Equal filaments (°)", "Valid spatial count"]
        )
        self.tbl_tracks = _table(
            ["Track", "Pooled median (°)", "Equal frames (°)", "Valid spatial count"]
        )
        layout.addWidget(self.tbl_track_frames, stretch=1)
        layout.addWidget(self.tbl_coverage, stretch=1)
        layout.addWidget(self.tbl_frames, stretch=1)
        layout.addWidget(self.tbl_tracks, stretch=1)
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
        self.list_tracks.itemSelectionChanged.connect(self.refresh)
        self._display: ManualFilamentOrientationDisplay | None = None
        self._base: ManualFilamentOrientationDisplay | None = None
        self._populate_tracks()
        self.refresh()

    def refresh(self) -> None:
        selected = tuple(
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in self.list_tracks.selectedItems()
        )
        if self.list_tracks.count() and not selected:
            selected = ()
        base = self._base
        if (
            base is not None
            and base.is_current
            and base.snapshot is not None
        ):
            display = summarize_saved_manual_snapshot(
                base.snapshot,
                track_ids=selected if self.list_tracks.count() else None,
                source_frame_start=int(self.spin_start.value()),
                source_frame_end=int(self.spin_end.value()),
            )
        else:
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
        if not display.is_current:
            self.lbl_status.setText(
                f"{display.missing_reason}\n{display.action or ACTION_MISSING}"
            )
            self.lbl_summaries.setText("Manual Filament Orientation: —")
            self.btn_copy.setEnabled(False)
            self.btn_csv.setEnabled(False)
            for table in (
                self.tbl_track_frames,
                self.tbl_coverage,
                self.tbl_frames,
                self.tbl_tracks,
            ):
                table.setRowCount(0)
            return
        self.lbl_status.setText(
            f"Run {display.run_id} · spacing {display.spacing_value} {display.spacing_unit}"
        )
        self.lbl_summaries.setText(
            "Video pooled median (°): "
            f"{_text(display.video_pooled_median_deg)}\n"
            "Equal frames (°), median of per-frame equal-filament summaries: "
            f"{_text(display.equal_frames_median_deg)}\n"
            "Equal filaments (°), median of per-track equal-frame summaries: "
            f"{_text(display.equal_filaments_median_deg)}"
        )
        self.btn_copy.setEnabled(True)
        self.btn_csv.setEnabled(True)
        _fill(
            self.tbl_track_frames,
            [
                [
                    item.track_id,
                    str(item.source_frame_index),
                    str(item.display_frame),
                    _text(item.median_angle_relative_nucleus_deg),
                    str(item.valid_spatial_count),
                ]
                for item in display.track_frames
            ],
        )
        _fill(
            self.tbl_coverage,
            [
                [row.track_id, str(row.frame_index), row.status, row.reason]
                for row in display.coverage
            ],
        )
        _fill(
            self.tbl_frames,
            [
                [
                    str(item.source_frame_index),
                    _text(item.pooled_median_deg),
                    _text(item.equal_filament_median_deg),
                    str(item.accepted_local_count),
                ]
                for item in display.frames
            ],
        )
        _fill(
            self.tbl_tracks,
            [
                [
                    item.track_id,
                    _text(item.pooled_median_deg),
                    _text(item.equal_frame_median_deg),
                    str(item.accepted_local_count),
                ]
                for item in display.tracks
            ],
        )

    def copy_summaries(self) -> None:
        if self._display is None or not self._display.is_current:
            return
        QGuiApplication.clipboard().setText(
            manual_filament_orientation_copy_text(self._display)
        )

    def export_csv(self) -> None:
        if self._display is None or not self._display.is_current:
            return
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "Export Manual Filament Orientation",
            f"{self._sample_id}_manual_filament_orientation.csv",
            "CSV (*.csv)",
        )
        if not path:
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
        self.list_tracks.blockSignals(True)
        self.list_tracks.clear()
        for track_id in display.available_track_ids:
            item = QListWidgetItem(track_id)
            item.setData(Qt.ItemDataRole.UserRole, track_id)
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


def _table(headers: list[str]) -> QTableWidget:
    table = QTableWidget()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    return table


def _fill(table: QTableWidget, rows: list[list[str]]) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.setItem(r, c, QTableWidgetItem(value))


def _text(value: float | None) -> str:
    return "—" if value is None else repr(float(value))
