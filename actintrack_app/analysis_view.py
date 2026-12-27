"""PyQt widgets for the read-only Analysis view."""

from __future__ import annotations

from typing import Any, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from actintrack_app.analysis_service import (
    AnalysisReport,
    BreedComparisonRow,
    BreedSummaryRow,
    SampleAnalysisRow,
)
from actintrack_app.gui_styles import (
    apply_hint_italic_style,
    apply_panel_inner_margins,
)
from actintrack_app.media_capabilities import MetricId

UNAVAILABLE = "—"
NUCLEUS_REQUIRED_TIP = "Requires nucleus annotation"
ORIENTATION_COLUMN_TOOLTIP = (
    "Sample values are medians of contributing angles. "
    "Condition Group values are means of capable sample medians."
)
SAMPLE_ORIENTATION_TOOLTIP = "Median of contributing angles."
ALL_CONDITION_GROUPS_LABEL = "All Condition Groups"
ALL_CONDITION_GROUPS_ID = ""

PRIMARY_SUMMARY_HEADERS = [
    "Condition Group",
    "Samples",
    "General Movement (px/frame)",
    "General Movement (µm/s)",
    "Optical Flow (px/frame)",
    "Optical Flow (µm/s)",
    "Toward Nucleus (px/frame)",
    "Toward Nucleus (µm/s)",
    "F-actin Orientation (°)",
]
SAMPLE_DETAIL_HEADERS = [
    "Condition Group",
    "Sample",
    "Status",
    "General Movement (px/frame)",
    "General Movement (µm/s)",
    "Optical Flow (px/frame)",
    "Optical Flow (µm/s)",
    "Toward Nucleus (px/frame)",
    "Toward Nucleus (µm/s)",
    "F-actin Orientation (°)",
]
# Column indices for primary metric cells in Sample Details.
SAMPLE_DETAIL_METRIC_COLUMNS: dict[int, MetricId] = {
    3: MetricId.GENERAL_MOVEMENT,
    4: MetricId.GENERAL_MOVEMENT,
    5: MetricId.OPTICAL_FLOW,
    6: MetricId.OPTICAL_FLOW,
    7: MetricId.TOWARD_NUCLEUS,
    8: MetricId.TOWARD_NUCLEUS,
    9: MetricId.ORIENTATION,
}
COMPARISON_HEADERS = [
    "Rank",
    "Condition Group",
    "General Movement (px/frame)",
    "General Movement (µm/s)",
    "Optical Flow (px/frame)",
    "Optical Flow (µm/s)",
    "Toward Nucleus (px/frame)",
    "Toward Nucleus (µm/s)",
    "F-actin Orientation (°)",
]
HISTORICAL_SUMMARY_HEADERS = [
    "Condition Group",
    "Tracking Downward (µm/s)",
    "Tracking Downward Std Dev (µm/s)",
    "OF Downward Motion (µm/s)",
    "OF Net Y Velocity (µm/s)",
    "OF Directionality Ratio",
]
HISTORICAL_SAMPLE_HEADERS = [
    "Condition Group",
    "Sample",
    "Tracking Downward (µm/s)",
    "OF Downward Motion (µm/s)",
    "OF Net Y Velocity (µm/s)",
    "OF Directionality Ratio",
]


def _fmt_float(value: Optional[float], *, places: int = 4) -> str:
    if value is None:
        return UNAVAILABLE
    return f"{value:.{places}f}"


def orientation_group_tooltip(count: int) -> str:
    """Condition Group Orientation is a mean of sample medians, not a median."""
    n = int(count)
    if n == 1:
        return "Mean of 1 capable sample median"
    return f"Mean of {n} capable sample medians"


def _fmt_group_metric(
    value: Optional[float],
    n: int,
    *,
    places: int = 4,
    missing_tip: str = "",
) -> tuple[str, str]:
    """Format a group mean without inventing a value when data are missing."""
    if value is None:
        return UNAVAILABLE, missing_tip
    count = int(n)
    text = f"{value:.{places}f}\nn={count}"
    noun = "sample" if count == 1 else "samples"
    return text, f"Mean of {count} {noun}"


def _set_table_cell(
    table: QTableWidget,
    row: int,
    col: int,
    text: str,
    *,
    sort_value: Any = None,
    numeric: bool = False,
    tooltip: str = "",
) -> None:
    item = QTableWidgetItem(text)
    if numeric:
        item.setTextAlignment(
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        )
        if sort_value is not None:
            item.setData(Qt.ItemDataRole.UserRole, sort_value)
        else:
            item.setData(Qt.ItemDataRole.UserRole, float("-inf"))
    if tooltip:
        item.setToolTip(tooltip)
    table.setItem(row, col, item)


class AnalysisViewWidget(QWidget):
    """Read-only tables for condition-group summaries, sample details, and comparison."""

    # sample_id, condition_group, sample_label, metric_id
    show_all_measurements_requested = pyqtSignal(str, str, str, object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        apply_panel_inner_margins(layout)

        self._nav_host = QWidget()
        self._nav_layout = QHBoxLayout(self._nav_host)
        self._nav_layout.setContentsMargins(0, 0, 0, 0)
        self._nav_layout.setSpacing(8)
        self._nav_layout.addStretch()
        layout.addWidget(self._nav_host)

        self.lbl_empty = QLabel("")
        self.lbl_empty.setWordWrap(True)
        apply_hint_italic_style(self.lbl_empty)
        self.lbl_empty.hide()
        layout.addWidget(self.lbl_empty)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        body_layout = QVBoxLayout(body)

        self.tbl_breed_summary = self._make_table(PRIMARY_SUMMARY_HEADERS)
        self._set_orientation_header_tooltip(
            self.tbl_breed_summary, PRIMARY_SUMMARY_HEADERS
        )
        body_layout.addWidget(
            self._wrap_group("Condition Group Summary", self.tbl_breed_summary)
        )

        self.tbl_sample_details = self._make_table(SAMPLE_DETAIL_HEADERS)
        self._set_orientation_header_tooltip(
            self.tbl_sample_details, SAMPLE_DETAIL_HEADERS
        )
        self.tbl_sample_details.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.tbl_sample_details.customContextMenuRequested.connect(
            self._on_sample_details_context_menu
        )
        sample_header = self.tbl_sample_details.horizontalHeader()
        sample_header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        sample_header.customContextMenuRequested.connect(
            self._on_sample_details_header_context_menu
        )
        sample_header.setToolTip(
            "Right-click Condition Group to filter Sample Details."
        )
        self.combo_sample_group_filter = QComboBox()
        self.combo_sample_group_filter.setMinimumWidth(180)
        self.combo_sample_group_filter.setToolTip(
            "Show Sample Details for one condition group, or all groups."
        )
        self.combo_sample_group_filter.currentIndexChanged.connect(
            self._on_sample_group_filter_changed
        )
        self._sample_group_filter_id = ALL_CONDITION_GROUPS_ID
        self._updating_sample_group_filter = False
        self._sample_detail_rows: list[SampleAnalysisRow] = []
        self._report_sample_details: list[SampleAnalysisRow] = []
        body_layout.addWidget(self._wrap_sample_details_group())

        self.tbl_comparison = self._make_table(COMPARISON_HEADERS)
        self._set_orientation_header_tooltip(self.tbl_comparison, COMPARISON_HEADERS)
        body_layout.addWidget(
            self._wrap_group("Condition Group Comparison", self.tbl_comparison)
        )

        self.chk_show_historical = QCheckBox(
            "Show historical image-direction metrics"
        )
        self.chk_show_historical.setChecked(False)
        self.chk_show_historical.setToolTip(
            "Image-Y downward / net-Y optical-flow metrics. These are not "
            "nucleus-relative and are not the current primary comparison."
        )
        body_layout.addWidget(self.chk_show_historical)

        self.historical_host = QWidget()
        historical_layout = QVBoxLayout(self.historical_host)
        historical_layout.setContentsMargins(0, 0, 0, 0)
        self.tbl_historical_summary = self._make_table(HISTORICAL_SUMMARY_HEADERS)
        historical_layout.addWidget(
            self._wrap_group(
                "Historical image-direction metrics — condition groups",
                self.tbl_historical_summary,
            )
        )
        self.tbl_historical_samples = self._make_table(HISTORICAL_SAMPLE_HEADERS)
        historical_layout.addWidget(
            self._wrap_group(
                "Historical image-direction metrics — samples",
                self.tbl_historical_samples,
            )
        )
        self.historical_host.hide()
        self.chk_show_historical.toggled.connect(self.historical_host.setVisible)
        body_layout.addWidget(self.historical_host)

        body_layout.addStretch()
        scroll.setWidget(body)
        layout.addWidget(scroll, stretch=1)
        self._populate_sample_group_filter([])

    def attach_navigation_buttons(self, *buttons: QPushButton) -> None:
        """Place Analysis navigation controls in the former hint band."""
        stretch = self._nav_layout.takeAt(self._nav_layout.count() - 1)
        for button in buttons:
            self._nav_layout.addWidget(button)
        if stretch is not None:
            self._nav_layout.addItem(stretch)
        else:
            self._nav_layout.addStretch()

    def _wrap_sample_details_group(self) -> QGroupBox:
        box = QGroupBox()
        box_layout = QVBoxLayout(box)
        heading_row = QHBoxLayout()
        heading_row.setContentsMargins(0, 0, 0, 0)
        heading = QLabel("Sample Details")
        heading_row.addWidget(heading)
        heading_row.addStretch()
        heading_row.addWidget(self.combo_sample_group_filter)
        box_layout.addLayout(heading_row)
        box_layout.addWidget(self.tbl_sample_details)
        return box

    @staticmethod
    def _wrap_group(title: str, table: QTableWidget) -> QGroupBox:
        box = QGroupBox(title)
        box_layout = QVBoxLayout(box)
        box_layout.addWidget(table)
        return box

    @staticmethod
    def _set_orientation_header_tooltip(
        table: QTableWidget, headers: list[str]
    ) -> None:
        label = "F-actin Orientation (°)"
        if label not in headers:
            return
        item = table.horizontalHeaderItem(headers.index(label))
        if item is not None:
            item.setToolTip(ORIENTATION_COLUMN_TOOLTIP)

    @staticmethod
    def _make_table(headers: list[str]) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.setSortingEnabled(False)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(False)
        table.verticalHeader().setVisible(False)
        table.setWordWrap(False)
        return table

    def refresh(self, report: AnalysisReport) -> None:
        if report.empty_message:
            self.lbl_empty.setText(report.empty_message)
            self.lbl_empty.show()
        else:
            self.lbl_empty.hide()

        self._fill_breed_summary(report.breed_summaries)
        self._report_sample_details = list(report.sample_details)
        self._populate_sample_group_filter(report.breed_summaries)
        self._fill_sample_details(self._filtered_sample_details())
        self._fill_comparison(report.breed_comparisons)
        self._fill_historical_summary(report.breed_summaries)
        self._fill_historical_samples(report.sample_details)

    def _populate_sample_group_filter(
        self, summaries: list[BreedSummaryRow]
    ) -> None:
        previous = self._sample_group_filter_id
        self._updating_sample_group_filter = True
        self.combo_sample_group_filter.clear()
        self.combo_sample_group_filter.addItem(
            ALL_CONDITION_GROUPS_LABEL, ALL_CONDITION_GROUPS_ID
        )
        known_ids: set[str] = set()
        for row in summaries:
            group_id = str(row.condition_group_id or "").strip()
            label = str(row.breed or "").strip() or group_id
            if not group_id or group_id in known_ids:
                continue
            known_ids.add(group_id)
            self.combo_sample_group_filter.addItem(label, group_id)
        restore_index = 0
        if previous:
            found = self.combo_sample_group_filter.findData(previous)
            if found >= 0:
                restore_index = found
            else:
                previous = ALL_CONDITION_GROUPS_ID
        self._sample_group_filter_id = previous
        self.combo_sample_group_filter.setCurrentIndex(restore_index)
        self._updating_sample_group_filter = False

    def apply_sample_group_filter(
        self, group_id: str, *, refill: bool = True
    ) -> None:
        """Apply the Sample Details filter from the shared condition-group state."""
        requested = str(group_id or "").strip()
        found = self.combo_sample_group_filter.findData(requested)
        if requested and found < 0:
            requested = ALL_CONDITION_GROUPS_ID
            found = 0
        elif not requested:
            found = 0
        self._sample_group_filter_id = requested
        self._updating_sample_group_filter = True
        if found >= 0:
            self.combo_sample_group_filter.setCurrentIndex(found)
        self._updating_sample_group_filter = False
        if refill:
            self._fill_sample_details(self._filtered_sample_details())

    def _filtered_sample_details(self) -> list[SampleAnalysisRow]:
        group_id = str(self._sample_group_filter_id or "").strip()
        if not group_id:
            return list(self._report_sample_details)
        return [
            row
            for row in self._report_sample_details
            if str(row.condition_group_id or "").strip() == group_id
        ]

    def _on_sample_group_filter_changed(self, _index: int = 0) -> None:
        if self._updating_sample_group_filter:
            return
        data = self.combo_sample_group_filter.currentData()
        self.apply_sample_group_filter(str(data or "").strip())

    def build_sample_group_header_menu(self) -> QMenu:
        """Native filter menu for the Sample Details Condition Group header."""
        menu = QMenu(self)
        current = str(self._sample_group_filter_id or "").strip()
        choices = [
            (
                self.combo_sample_group_filter.itemText(index),
                str(self.combo_sample_group_filter.itemData(index) or "").strip(),
            )
            for index in range(self.combo_sample_group_filter.count())
        ]
        if not choices:
            choices = [(ALL_CONDITION_GROUPS_LABEL, ALL_CONDITION_GROUPS_ID)]
        for label, group_id in choices:
            action = QAction(label, menu)
            action.setCheckable(True)
            action.setChecked(group_id == current)
            action.setData(group_id)
            action.triggered.connect(
                lambda _checked=False, gid=group_id: self.apply_sample_group_filter(
                    gid
                )
            )
            menu.addAction(action)
        return menu

    def _on_sample_details_header_context_menu(self, pos) -> None:
        header = self.tbl_sample_details.horizontalHeader()
        if header.logicalIndexAt(pos) != 0:
            return
        menu = self.build_sample_group_header_menu()
        menu.exec(header.mapToGlobal(pos))

    def _fill_breed_summary(self, rows: list[BreedSummaryRow]) -> None:
        table = self.tbl_breed_summary
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            gm_px_text, gm_px_tip = _fmt_group_metric(
                row.avg_general_movement_px_per_frame,
                row.samples_with_general_movement_px_results,
            )
            gm_text, gm_tip = _fmt_group_metric(
                row.avg_general_movement, row.samples_with_results
            )
            of_px_text, of_px_tip = _fmt_group_metric(
                row.avg_of_general_movement_px_per_frame,
                row.samples_with_of_px_results,
            )
            of_text, of_tip = _fmt_group_metric(
                row.avg_of_general_movement, row.samples_with_of_results
            )
            tn_px_text, tn_px_tip = _fmt_group_metric(
                row.avg_toward_nucleus_px_per_frame,
                row.samples_with_toward_nucleus_px_results,
                missing_tip=NUCLEUS_REQUIRED_TIP,
            )
            tn_text, tn_tip = _fmt_group_metric(
                row.avg_toward_nucleus_velocity,
                row.samples_with_toward_nucleus_results,
                missing_tip=NUCLEUS_REQUIRED_TIP,
            )
            ori_text, ori_tip = _fmt_group_metric(
                row.avg_orientation_median_deg,
                row.samples_with_orientation_results,
                places=2,
                missing_tip=NUCLEUS_REQUIRED_TIP,
            )
            if row.avg_orientation_median_deg is not None:
                ori_tip = orientation_group_tooltip(
                    row.samples_with_orientation_results
                )
            values: list[tuple[str, Any, bool, str]] = [
                (row.breed, row.breed, False, ""),
                (str(row.sample_count), row.sample_count, True, ""),
                (
                    gm_px_text,
                    row.avg_general_movement_px_per_frame,
                    True,
                    gm_px_tip,
                ),
                (gm_text, row.avg_general_movement, True, gm_tip),
                (
                    of_px_text,
                    row.avg_of_general_movement_px_per_frame,
                    True,
                    of_px_tip,
                ),
                (of_text, row.avg_of_general_movement, True, of_tip),
                (
                    tn_px_text,
                    row.avg_toward_nucleus_px_per_frame,
                    True,
                    tn_px_tip,
                ),
                (tn_text, row.avg_toward_nucleus_velocity, True, tn_tip),
                (ori_text, row.avg_orientation_median_deg, True, ori_tip),
            ]
            for c, (text, sort_value, numeric, tooltip) in enumerate(values):
                _set_table_cell(
                    table,
                    r,
                    c,
                    text,
                    sort_value=sort_value,
                    numeric=numeric,
                    tooltip=tooltip,
                )
        table.resizeRowsToContents()
        header = table.horizontalHeader()
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        table.setSortingEnabled(True)

    def _fill_sample_details(self, rows: list[SampleAnalysisRow]) -> None:
        table = self.tbl_sample_details
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        self._sample_detail_rows = list(rows)
        for r, row in enumerate(rows):
            m = row.metrics
            tn_missing = m.toward_nucleus_velocity is None
            tn_px_missing = m.toward_nucleus_px_per_frame is None
            ori_missing = m.orientation_median_deg is None
            sample_tip = row.sample_label
            sample_id = str((row.sample_ids or ("",))[0]).strip()
            if sample_id:
                sample_tip = f"{row.sample_label}\nSample ID: {sample_id}"
            values: list[tuple[str, Any, bool, str]] = [
                (row.breed, row.breed, False, ""),
                (row.sample_label, row.sample_label, False, sample_tip),
                (row.status, row.status, False, ""),
                (
                    _fmt_float(m.general_movement_px_per_frame),
                    m.general_movement_px_per_frame,
                    True,
                    "",
                ),
                (
                    _fmt_float(m.general_movement),
                    m.general_movement,
                    True,
                    "",
                ),
                (
                    _fmt_float(m.of_general_movement_px_per_frame),
                    m.of_general_movement_px_per_frame,
                    True,
                    "",
                ),
                (
                    _fmt_float(m.of_general_movement),
                    m.of_general_movement,
                    True,
                    "",
                ),
                (
                    _fmt_float(m.toward_nucleus_px_per_frame),
                    m.toward_nucleus_px_per_frame,
                    True,
                    NUCLEUS_REQUIRED_TIP if tn_px_missing else "",
                ),
                (
                    _fmt_float(m.toward_nucleus_velocity),
                    m.toward_nucleus_velocity,
                    True,
                    NUCLEUS_REQUIRED_TIP if tn_missing else "",
                ),
                (
                    _fmt_float(m.orientation_median_deg, places=2),
                    m.orientation_median_deg,
                    True,
                    NUCLEUS_REQUIRED_TIP if ori_missing else SAMPLE_ORIENTATION_TOOLTIP,
                ),
            ]
            for c, (text, sort_value, numeric, tooltip) in enumerate(values):
                _set_table_cell(
                    table,
                    r,
                    c,
                    text,
                    sort_value=sort_value,
                    numeric=numeric,
                    tooltip=tooltip,
                )
            # Persist identity on the row so context menus survive sorting.
            first = table.item(r, 0)
            if first is not None:
                first.setData(
                    Qt.ItemDataRole.UserRole + 1,
                    {
                        "sample_id": sample_id,
                        "breed": row.breed,
                        "condition_group_id": row.condition_group_id,
                        "sample_label": row.sample_label,
                        "general_movement": m.general_movement,
                        "of_general_movement": m.of_general_movement,
                        "toward_nucleus_velocity": m.toward_nucleus_velocity,
                        "orientation_median_deg": m.orientation_median_deg,
                    },
                )
        table.resizeRowsToContents()
        header = table.horizontalHeader()
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        table.setSortingEnabled(True)

    def _on_sample_details_context_menu(self, pos) -> None:
        table = self.tbl_sample_details
        index = table.indexAt(pos)
        if not index.isValid():
            return
        col = index.column()
        metric_id = SAMPLE_DETAIL_METRIC_COLUMNS.get(col)
        if metric_id is None:
            return
        row = index.row()
        identity_item = table.item(row, 0)
        if identity_item is None:
            return
        meta = identity_item.data(Qt.ItemDataRole.UserRole + 1)
        if not isinstance(meta, dict):
            return
        metric_value = {
            MetricId.GENERAL_MOVEMENT: meta.get("general_movement"),
            MetricId.OPTICAL_FLOW: meta.get("of_general_movement"),
            MetricId.TOWARD_NUCLEUS: meta.get("toward_nucleus_velocity"),
            MetricId.ORIENTATION: meta.get("orientation_median_deg"),
        }.get(metric_id)
        if metric_value is None:
            return
        sample_id = str(meta.get("sample_id") or "").strip()
        if not sample_id:
            return
        menu = QMenu(self)
        action = menu.addAction("Show All Measurements")
        chosen = menu.exec(table.viewport().mapToGlobal(pos))
        if chosen is action:
            self.show_all_measurements_requested.emit(
                sample_id,
                str(meta.get("breed") or ""),
                str(meta.get("sample_label") or ""),
                metric_id,
            )

    def _fill_comparison(self, rows: list[BreedComparisonRow]) -> None:
        table = self.tbl_comparison
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            values: list[tuple[str, Any, bool, str]] = [
                (str(row.rank), row.rank, True, ""),
                (row.breed, row.breed, False, ""),
                (
                    _fmt_float(row.avg_general_movement_px_per_frame),
                    row.avg_general_movement_px_per_frame,
                    True,
                    "",
                ),
                (
                    _fmt_float(row.avg_general_movement),
                    row.avg_general_movement,
                    True,
                    "",
                ),
                (
                    _fmt_float(row.avg_of_general_movement_px_per_frame),
                    row.avg_of_general_movement_px_per_frame,
                    True,
                    "",
                ),
                (
                    _fmt_float(row.avg_of_general_movement),
                    row.avg_of_general_movement,
                    True,
                    "",
                ),
                (
                    _fmt_float(row.avg_toward_nucleus_px_per_frame),
                    row.avg_toward_nucleus_px_per_frame,
                    True,
                    NUCLEUS_REQUIRED_TIP
                    if row.avg_toward_nucleus_px_per_frame is None
                    else "",
                ),
                (
                    _fmt_float(row.avg_toward_nucleus_velocity),
                    row.avg_toward_nucleus_velocity,
                    True,
                    NUCLEUS_REQUIRED_TIP
                    if row.avg_toward_nucleus_velocity is None
                    else "",
                ),
                (
                    _fmt_float(row.avg_orientation_median_deg, places=2),
                    row.avg_orientation_median_deg,
                    True,
                    NUCLEUS_REQUIRED_TIP
                    if row.avg_orientation_median_deg is None
                    else ORIENTATION_COLUMN_TOOLTIP,
                ),
            ]
            for c, (text, sort_value, numeric, tooltip) in enumerate(values):
                _set_table_cell(
                    table,
                    r,
                    c,
                    text,
                    sort_value=sort_value,
                    numeric=numeric,
                    tooltip=tooltip,
                )
        table.resizeRowsToContents()
        header = table.horizontalHeader()
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        table.setSortingEnabled(True)

    def _fill_historical_summary(self, rows: list[BreedSummaryRow]) -> None:
        table = self.tbl_historical_summary
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            values: list[tuple[str, Any, bool]] = [
                (row.breed, row.breed, False),
                (_fmt_float(row.avg_downward_velocity), row.avg_downward_velocity, True),
                (
                    _fmt_float(row.std_downward_velocity),
                    row.std_downward_velocity,
                    True,
                ),
                (
                    _fmt_float(row.avg_of_downward_motion),
                    row.avg_of_downward_motion,
                    True,
                ),
                (
                    _fmt_float(row.avg_of_net_y_velocity),
                    row.avg_of_net_y_velocity,
                    True,
                ),
                (
                    _fmt_float(row.avg_of_directionality_ratio),
                    row.avg_of_directionality_ratio,
                    True,
                ),
            ]
            for c, (text, sort_value, numeric) in enumerate(values):
                _set_table_cell(
                    table, r, c, text, sort_value=sort_value, numeric=numeric
                )
        table.resizeRowsToContents()
        header = table.horizontalHeader()
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        table.setSortingEnabled(True)

    def _fill_historical_samples(self, rows: list[SampleAnalysisRow]) -> None:
        table = self.tbl_historical_samples
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            m = row.metrics
            values: list[tuple[str, Any, bool]] = [
                (row.breed, row.breed, False),
                (row.sample_label, row.sample_label, False),
                (_fmt_float(m.downward_velocity), m.downward_velocity, True),
                (_fmt_float(m.of_downward_motion), m.of_downward_motion, True),
                (_fmt_float(m.of_net_y_velocity), m.of_net_y_velocity, True),
                (
                    _fmt_float(m.of_directionality_ratio),
                    m.of_directionality_ratio,
                    True,
                ),
            ]
            for c, (text, sort_value, numeric) in enumerate(values):
                _set_table_cell(
                    table, r, c, text, sort_value=sort_value, numeric=numeric
                )
        table.resizeRowsToContents()
        header = table.horizontalHeader()
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        table.setSortingEnabled(True)
