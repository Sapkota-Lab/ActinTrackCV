"""PyQt widgets for the read-only Analysis view."""

from __future__ import annotations

from typing import Any, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from actintrack_app.analysis_header import (
    GroupedAnalysisHeader,
    measurement_header_groups,
)
from actintrack_app.analysis_service import (
    AnalysisReport,
    BreedComparisonRow,
    BreedSummaryRow,
    SampleAnalysisRow,
)
from actintrack_app.gui_styles import (
    apply_analysis_tab_bar_style,
    apply_analysis_table_style,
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
VIDEO_ORIENTATION_POOLED_TOOLTIP = (
    "Pooled median of all local angles from scientifically valid frames."
)
VIDEO_ORIENTATION_EQUAL_FRAME_TOOLTIP = (
    "Equal-frame median of per-frame medians from scientifically valid frames. "
    "Frames are not treated as specimens."
)
ALL_CONDITION_GROUPS_LABEL = "All Condition Groups"
ALL_CONDITION_GROUPS_ID = ""
ANALYSIS_TAB_CONDITION_GROUPS = "Condition Groups"
ANALYSIS_TAB_SAMPLE_DETAILS = "Sample Details"
ANALYSIS_TAB_COMPARISON = "Comparison"
SAMPLE_NAME_MAX_WIDTH = 220
SAMPLE_NAME_COLUMN = 1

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
    "Video F-actin Orientation pooled median (°)",
    "Video F-actin Orientation equal-frame median (°)",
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
    "Video F-actin Orientation pooled median (°)",
    "Video F-actin Orientation equal-frame median (°)",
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
    10: MetricId.VIDEO_ORIENTATION,
    11: MetricId.VIDEO_ORIENTATION,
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
    "Video F-actin Orientation pooled median (°)",
    "Video F-actin Orientation equal-frame median (°)",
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
    else:
        item.setTextAlignment(
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        )
    if tooltip:
        item.setToolTip(tooltip)
    table.setItem(row, col, item)


class AnalysisViewWidget(QWidget):
    """Read-only tables for condition-group summaries, sample details, and comparison."""

    # sample_id, condition_group, sample_label, metric_id
    show_all_measurements_requested = pyqtSignal(str, str, str, object)
    # sample_id, sample_label
    manual_filament_orientation_requested = pyqtSignal(str, str)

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

        self._tab_bar = QTabBar()
        apply_analysis_tab_bar_style(self._tab_bar)
        self._tab_bar.setExpanding(False)
        self._tab_bar.setDrawBase(False)
        self._tab_bar.addTab(ANALYSIS_TAB_CONDITION_GROUPS)
        self._tab_bar.addTab(ANALYSIS_TAB_SAMPLE_DETAILS)
        self._tab_bar.addTab(ANALYSIS_TAB_COMPARISON)
        layout.addWidget(self._tab_bar)

        self.tbl_breed_summary = self._make_table(
            PRIMARY_SUMMARY_HEADERS,
            measurement_header_groups(("Condition Group", "Samples")),
        )
        self._set_orientation_header_tooltip(
            self.tbl_breed_summary, PRIMARY_SUMMARY_HEADERS
        )

        self.tbl_sample_details = self._make_table(
            SAMPLE_DETAIL_HEADERS,
            measurement_header_groups(("Condition Group", "Sample", "Status")),
        )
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
        self._sample_group_filter_id = ALL_CONDITION_GROUPS_ID
        self._sample_group_filter_choices: list[tuple[str, str]] = [
            (ALL_CONDITION_GROUPS_LABEL, ALL_CONDITION_GROUPS_ID)
        ]
        self._sample_detail_rows: list[SampleAnalysisRow] = []
        self._report_sample_details: list[SampleAnalysisRow] = []

        self.tbl_comparison = self._make_table(
            COMPARISON_HEADERS,
            measurement_header_groups(("Rank", "Condition Group")),
        )
        self._set_orientation_header_tooltip(self.tbl_comparison, COMPARISON_HEADERS)

        self._view_stack = QStackedWidget()
        self._view_stack.addWidget(self._wrap_table_page(self.tbl_breed_summary))
        self._view_stack.addWidget(self._wrap_table_page(self.tbl_sample_details))
        self._view_stack.addWidget(self._wrap_table_page(self.tbl_comparison))
        self._tab_bar.currentChanged.connect(self._view_stack.setCurrentIndex)
        self._tab_bar.setCurrentIndex(0)
        layout.addWidget(self._view_stack, stretch=1)

        self.chk_show_historical = QCheckBox(
            "Show historical image-direction metrics"
        )
        self.chk_show_historical.setChecked(False)
        self.chk_show_historical.setToolTip(
            "Image-Y downward / net-Y optical-flow metrics. These are not "
            "nucleus-relative and are not the current primary comparison."
        )
        layout.addWidget(self.chk_show_historical)

        self.historical_host = QWidget()
        historical_layout = QVBoxLayout(self.historical_host)
        historical_layout.setContentsMargins(0, 0, 0, 0)
        historical_layout.setSpacing(6)
        historical_layout.addWidget(
            QLabel("Historical image-direction metrics — condition groups")
        )
        self.tbl_historical_summary = self._make_table(HISTORICAL_SUMMARY_HEADERS)
        self.tbl_historical_summary.setMaximumHeight(160)
        historical_layout.addWidget(self.tbl_historical_summary)
        historical_layout.addWidget(
            QLabel("Historical image-direction metrics — samples")
        )
        self.tbl_historical_samples = self._make_table(HISTORICAL_SAMPLE_HEADERS)
        self.tbl_historical_samples.setMaximumHeight(160)
        historical_layout.addWidget(self.tbl_historical_samples)
        self.historical_host.hide()
        self.chk_show_historical.toggled.connect(self.historical_host.setVisible)
        layout.addWidget(self.historical_host)
        self._refresh_sample_group_filter_choices([])

    def attach_navigation_buttons(
        self,
        refresh_button: QPushButton,
        return_button: QPushButton,
    ) -> None:
        """Place Return to Samples on the left and Refresh Analysis on the right."""
        while self._nav_layout.count():
            item = self._nav_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
        self._nav_layout.addWidget(return_button)
        self._nav_layout.addStretch()
        self._nav_layout.addWidget(refresh_button)

    def current_analysis_tab(self) -> int:
        return int(self._tab_bar.currentIndex())

    def set_analysis_tab(self, index: int) -> None:
        self._tab_bar.setCurrentIndex(int(index))

    def _wrap_table_page(self, table: QTableWidget) -> QWidget:
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.addWidget(table, stretch=1)
        return page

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
    def _make_table(
        headers: list[str],
        groups=None,
    ) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        if groups is not None:
            table.setHorizontalHeader(GroupedAnalysisHeader(groups, table))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.setSortingEnabled(False)
        table.setWordWrap(False)
        table.setFrameShape(QTableWidget.Shape.NoFrame)
        table.setTextElideMode(Qt.TextElideMode.ElideRight)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        apply_analysis_table_style(table)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(56)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(24)
        return table

    @staticmethod
    def _content_column_width(table: QTableWidget, column: int) -> int:
        metrics = table.fontMetrics()
        width = 0
        for row in range(table.rowCount()):
            item = table.item(row, column)
            if item is None:
                continue
            for line in item.text().splitlines() or [""]:
                width = max(width, metrics.horizontalAdvance(line))
        return width + 24

    @classmethod
    def _fit_table_columns(cls, table: QTableWidget, *, sample_name_column: int | None = None) -> None:
        for column in range(table.columnCount()):
            table.setColumnWidth(column, max(56, cls._content_column_width(table, column)))
        header = table.horizontalHeader()
        if isinstance(header, GroupedAnalysisHeader):
            metrics = header.fontMetrics()
            for group in header.groups():
                if group.standalone:
                    needed = metrics.horizontalAdvance(group.title) + 20
                    table.setColumnWidth(
                        group.start,
                        max(table.columnWidth(group.start), needed),
                    )
                    continue
                widths: list[int] = []
                columns = list(group.columns)
                for offset, column in enumerate(columns):
                    unit = (
                        group.sublabels[offset]
                        if offset < len(group.sublabels)
                        else ""
                    )
                    widths.append(
                        max(
                            table.columnWidth(column),
                            metrics.horizontalAdvance(unit) + 32,
                            table.fontMetrics().horizontalAdvance("0.0000") + 28,
                            76,
                        )
                    )
                parent_needed = metrics.horizontalAdvance(group.title) + 24
                shortfall = parent_needed - sum(widths)
                if shortfall > 0 and widths:
                    share, remainder = divmod(shortfall, len(widths))
                    widths = [
                        width + share + (1 if index < remainder else 0)
                        for index, width in enumerate(widths)
                    ]
                for column, width in zip(columns, widths):
                    table.setColumnWidth(column, width)
        if sample_name_column is None:
            return
        width = table.columnWidth(sample_name_column)
        if width > SAMPLE_NAME_MAX_WIDTH:
            table.setColumnWidth(sample_name_column, SAMPLE_NAME_MAX_WIDTH)

    def refresh(self, report: AnalysisReport) -> None:
        if report.empty_message:
            self.lbl_empty.setText(report.empty_message)
            self.lbl_empty.show()
        else:
            self.lbl_empty.hide()

        self._fill_breed_summary(report.breed_summaries)
        self._report_sample_details = list(report.sample_details)
        self._refresh_sample_group_filter_choices(report.breed_summaries)
        self._fill_sample_details(self._filtered_sample_details())
        self._fill_comparison(report.breed_comparisons)
        self._fill_historical_summary(report.breed_summaries)
        self._fill_historical_samples(report.sample_details)

    def _refresh_sample_group_filter_choices(
        self, summaries: list[BreedSummaryRow]
    ) -> None:
        previous = self._sample_group_filter_id
        choices: list[tuple[str, str]] = [
            (ALL_CONDITION_GROUPS_LABEL, ALL_CONDITION_GROUPS_ID)
        ]
        known_ids: set[str] = set()
        for row in summaries:
            group_id = str(row.condition_group_id or "").strip()
            label = str(row.breed or "").strip() or group_id
            if not group_id or group_id in known_ids:
                continue
            known_ids.add(group_id)
            choices.append((label, group_id))
        if previous and previous not in known_ids:
            previous = ALL_CONDITION_GROUPS_ID
        self._sample_group_filter_id = previous
        self._sample_group_filter_choices = choices

    def apply_sample_group_filter(
        self, group_id: str, *, refill: bool = True
    ) -> None:
        """Apply the Sample Details filter from the shared condition-group state."""
        requested = str(group_id or "").strip()
        known_ids = {
            choice_id for _label, choice_id in self._sample_group_filter_choices
        }
        if requested and requested not in known_ids:
            requested = ALL_CONDITION_GROUPS_ID
        self._sample_group_filter_id = requested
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

    def build_sample_group_header_menu(self) -> QMenu:
        """Native filter menu for the Sample Details Condition Group header."""
        menu = QMenu(self)
        current = str(self._sample_group_filter_id or "").strip()
        choices = list(self._sample_group_filter_choices)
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
            video_pooled_text, video_pooled_tip = _fmt_group_metric(
                row.avg_video_orientation_pooled_median_deg,
                row.samples_with_video_orientation_results,
                places=2,
            )
            video_equal_text, video_equal_tip = _fmt_group_metric(
                row.avg_video_orientation_equal_frame_median_deg,
                row.samples_with_video_orientation_results,
                places=2,
            )
            if row.avg_video_orientation_pooled_median_deg is not None:
                video_pooled_tip = VIDEO_ORIENTATION_POOLED_TOOLTIP
            if row.avg_video_orientation_equal_frame_median_deg is not None:
                video_equal_tip = VIDEO_ORIENTATION_EQUAL_FRAME_TOOLTIP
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
                (
                    video_pooled_text,
                    row.avg_video_orientation_pooled_median_deg,
                    True,
                    video_pooled_tip,
                ),
                (
                    video_equal_text,
                    row.avg_video_orientation_equal_frame_median_deg,
                    True,
                    video_equal_tip,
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
        self._fit_table_columns(table)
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
            video_pooled_missing = m.video_orientation_pooled_median_deg is None
            video_equal_missing = m.video_orientation_equal_frame_median_deg is None
            coverage_text = str(m.video_orientation_coverage_text or "").strip()
            video_tip = (
                m.video_orientation_failure_reason
                or coverage_text
                or VIDEO_ORIENTATION_POOLED_TOOLTIP
            )
            video_pooled_tip = (
                video_tip
                if video_pooled_missing
                else VIDEO_ORIENTATION_POOLED_TOOLTIP
            )
            video_equal_tip = (
                video_tip
                if video_equal_missing
                else VIDEO_ORIENTATION_EQUAL_FRAME_TOOLTIP
            )
            if coverage_text:
                if not video_pooled_missing:
                    video_pooled_tip = f"{video_pooled_tip}\nCoverage: {coverage_text}"
                if not video_equal_missing:
                    video_equal_tip = f"{video_equal_tip}\nCoverage: {coverage_text}"
            sample_tip = row.sample_label
            sample_id = str((row.sample_ids or ("",))[0]).strip()
            if sample_id:
                sample_tip = f"{row.sample_label}\nSample ID: {sample_id}"
            values: list[tuple[str, Any, bool, str]] = [
                (row.breed, row.breed, False, ""),
                (row.sample_label, row.sample_label, False, sample_tip),
                (row.status, row.status, False, row.status),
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
                (
                    _fmt_float(m.video_orientation_pooled_median_deg, places=2),
                    m.video_orientation_pooled_median_deg,
                    True,
                    video_pooled_tip,
                ),
                (
                    _fmt_float(m.video_orientation_equal_frame_median_deg, places=2),
                    m.video_orientation_equal_frame_median_deg,
                    True,
                    video_equal_tip,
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
                        "video_orientation_pooled_median_deg": (
                            m.video_orientation_pooled_median_deg
                        ),
                        "video_orientation_equal_frame_median_deg": (
                            m.video_orientation_equal_frame_median_deg
                        ),
                    },
                )
        table.resizeRowsToContents()
        self._fit_table_columns(table, sample_name_column=SAMPLE_NAME_COLUMN)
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
        row = index.row()
        identity_item = table.item(row, 0)
        if identity_item is None:
            return
        meta = identity_item.data(Qt.ItemDataRole.UserRole + 1)
        if not isinstance(meta, dict):
            return
        sample_id = str(meta.get("sample_id") or "").strip()
        if not sample_id:
            return
        metric_value = None
        if metric_id is not None:
            metric_value = {
                MetricId.GENERAL_MOVEMENT: meta.get("general_movement"),
                MetricId.OPTICAL_FLOW: meta.get("of_general_movement"),
                MetricId.TOWARD_NUCLEUS: meta.get("toward_nucleus_velocity"),
                MetricId.ORIENTATION: meta.get("orientation_median_deg"),
                MetricId.VIDEO_ORIENTATION: (
                    meta.get("video_orientation_equal_frame_median_deg")
                    if col == 11
                    else meta.get("video_orientation_pooled_median_deg")
                ),
            }.get(metric_id)
        menu = QMenu(self)
        manual_action = menu.addAction("Manual Filament Orientation")
        show_action = None
        if metric_id is not None and metric_value is not None:
            show_action = menu.addAction("Show All Measurements")
        chosen = menu.exec(table.viewport().mapToGlobal(pos))
        if chosen is manual_action:
            self.manual_filament_orientation_requested.emit(
                sample_id,
                str(meta.get("sample_label") or ""),
            )
            return
        if show_action is not None and chosen is show_action and metric_id is not None:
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
                (
                    _fmt_float(row.avg_video_orientation_pooled_median_deg, places=2),
                    row.avg_video_orientation_pooled_median_deg,
                    True,
                    VIDEO_ORIENTATION_POOLED_TOOLTIP,
                ),
                (
                    _fmt_float(
                        row.avg_video_orientation_equal_frame_median_deg, places=2
                    ),
                    row.avg_video_orientation_equal_frame_median_deg,
                    True,
                    VIDEO_ORIENTATION_EQUAL_FRAME_TOOLTIP,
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
        self._fit_table_columns(table)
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
        self._fit_table_columns(table)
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
        self._fit_table_columns(table, sample_name_column=SAMPLE_NAME_COLUMN)
        header = table.horizontalHeader()
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        table.setSortingEnabled(True)
