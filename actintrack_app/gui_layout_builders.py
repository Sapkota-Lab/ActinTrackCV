"""Main window layout construction helpers for ActinTrackCV.

Extracted from ``MainWindow`` to reduce ``gui.py`` size while preserving the
exact widget hierarchy, attribute names, signal wiring, and visual layout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from actintrack_app.analysis_view import AnalysisViewWidget
from actintrack_app.explorer_tree import ExplorerTreeWidget
from actintrack_app.gui_canvas import ImageCanvas
from actintrack_app.gui_window_chrome import sync_sidebar_safe_area
from actintrack_app.gui_styles import (
    CONTROL_ROW_SPACING,
    METRIC_STATUS_LABEL_SPACING,
    METRIC_STATUS_TOP_SPACING,
    PANEL_MARGIN,
    PANEL_SECTION_SPACING,
    PLAYBACK_FRAME_LABEL_MIN_WIDTH,
    PLAYBACK_RETURN_ROW_HEIGHT,
    PLAYBACK_SLIDER_MIN_WIDTH,
    PLAYBACK_SPEED_COMBO_MIN_WIDTH,
    ROI_HINT_STATUS_SPACING,
    SIDE_PANEL_FIELD_GROUP_SPACING,
    SIDE_PANEL_FORM_SPACING,
    SIDE_PANEL_LABEL_CONTROL_GAP,
    SIDE_PANEL_SECTION_SPACING,
    STYLE_WORKBENCH_CHECKBOX,
    STYLE_PREVIEW_CONTROLS_DIVIDER,
    STYLE_WORKBENCH_VERTICAL_DIVIDER,
    TRACKING_FIELD_MIN_HEIGHT,
    INSPECTOR_BOTTOM_MARGIN,
    INSPECTOR_LEFT_MARGIN,
    INSPECTOR_NUMERIC_FIELD_WIDTH,
    INSPECTOR_RIGHT_CONTENT_INSET,
    INSPECTOR_RIGHT_MARGIN,
    WORKBENCH_SPEED_ROW_SPACING,
    apply_explorer_empty_hint_style,
    apply_explorer_panel_margins,
    apply_explorer_tree_content_margins,
    apply_explorer_panel_style,
    configure_explorer_tree_host,
    apply_hint_style,
    apply_cell_boundary_slider_style,
    apply_inspector_field_label_style,
    apply_inspector_field_style,
    apply_inspector_scroll_style,
    apply_inspector_panel_style,
    apply_metric_status_caption_style,
    apply_metric_status_value_style,
    SAMPLE_RESULTS_LABEL_VALUE_SPACING,
    SAMPLE_RESULTS_PAIR_SPACING,
    SAMPLE_RESULTS_ROW_SPACING,
    apply_sample_results_heading_style,
    apply_sample_results_label_style,
    apply_sample_results_value_style,
    apply_main_splitter_style,
    apply_muted_hint_style,
    apply_panel_margins,
    apply_side_panel_inner_margins,
    apply_small_secondary_style,
    apply_workbench_action_button,
    apply_workbench_controls_panel_style,
    apply_workbench_playback_button,
    apply_workbench_playback_label_style,
    apply_workbench_playback_speed_combo,
    apply_workbench_settings_combo,
    apply_workspace_preview_panel_style,
    configure_orient_panel_action_button,
    configure_workbench_action_mode_slot,
)
from actintrack_app.motion_index import (
    TRACKING_METHOD_BRIGHTEST_LOCAL,
    TRACKING_METHOD_TEMPLATE,
    MotionIndexParams,
)
from actintrack_app.optical_flow_motion_index import OpticalFlowSettings
from actintrack_app.optical_flow_overlay import OpticalFlowVisualizationSettings
from actintrack_app.qt_spin_boxes import NoWheelDoubleSpinBox, NoWheelSpinBox
from actintrack_app.metric_display import METRIC_STATUS_CAPTION
from actintrack_app.workflow_state import (
    SAMPLE_RESULTS_HEADING,
    SAMPLE_RESULTS_STALE_NOTE,
    SampleResultDisplayRow,
)

if TYPE_CHECKING:
    from actintrack_app.gui import MainWindow

LEFT_PANEL_MIN_WIDTH = 200
# Widths at or below this after restore are treated as corrupt / unusable.
LEFT_PANEL_INVALID_WIDTH = 40
DEFAULT_SPLITTER_SIZES = [LEFT_PANEL_MIN_WIDTH, 900]
PLAYBACK_SPEED_OPTIONS = ("0.25×", "0.5×", "1×", "1.5×", "2×")
METRIC_ANALYSIS_VIEW_LABEL = "Metric Analysis"
ROI_PREVIEW_PANEL_OBJECT_NAME = "roiPreviewPanel"
ROI_PREVIEW_PANEL_MIN_WIDTH = 180
ROI_PREVIEW_PANEL_BASE_WIDTH = 340
ROI_PREVIEW_PANEL_MAX_WIDTH = ROI_PREVIEW_PANEL_BASE_WIDTH + INSPECTOR_RIGHT_CONTENT_INSET
SAMPLE_RESULTS_PANEL_MIN_WIDTH = 168
SAMPLE_RESULTS_PANEL_MAX_WIDTH = 220
ROI_PREVIEW_CANVAS_MIN_WIDTH = 160
ROI_PREVIEW_CANVAS_MIN_HEIGHT = 120
WORKBENCH_ACTION_MODE_FULL = 0
WORKBENCH_ACTION_MODE_METRIC = 1


def sanitize_main_splitter_sizes(
    sizes: list[int] | tuple[int, ...] | None,
    *,
    total_width: int | None = None,
    explorer_min: int = LEFT_PANEL_MIN_WIDTH,
    invalid_below: int = LEFT_PANEL_INVALID_WIDTH,
) -> list[int]:
    """Return usable Explorer|Preview splitter sizes; recover from near-zero panes.

    Researchers may resize the Explorer; valid custom widths are preserved.
    Near-zero / missing sizes fall back to ``DEFAULT_SPLITTER_SIZES``.
    """
    default = list(DEFAULT_SPLITTER_SIZES)
    if not sizes or len(sizes) < 2:
        return default
    left = int(sizes[0])
    right = int(sizes[1])
    if left < invalid_below or right < invalid_below:
        return default
    left = max(left, explorer_min)
    if total_width is not None and total_width > 0:
        # Keep preview as the expanding remainder when the window is known.
        right = max(invalid_below, int(total_width) - left)
    elif right < invalid_below:
        right = default[1]
    return [left, right]


def configure_workbench_adjacent_panel(host: QWidget, *, pin_width: bool = True) -> None:
    """Inspector shell shared by the right column and its pages.

    Only the outer inspector pins its width. Nested pages expand inside it.
    """
    apply_inspector_panel_style(host)
    if pin_width:
        host.setFixedWidth(ROI_PREVIEW_PANEL_MAX_WIDTH)
        host.setMinimumWidth(ROI_PREVIEW_PANEL_MIN_WIDTH)
        host.setMaximumWidth(ROI_PREVIEW_PANEL_MAX_WIDTH)
        host.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Expanding,
        )
        return
    host.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )


def configure_workbench_adjacent_panel_stack(stack: QStackedWidget) -> None:
    configure_workbench_adjacent_panel(stack, pin_width=False)


def configure_orient_roi_control(widget: QWidget) -> None:
    widget.setSizePolicy(
        QSizePolicy.Policy.Preferred,
        QSizePolicy.Policy.Fixed,
    )
    if isinstance(widget, QDoubleSpinBox):
        widget.setMaximumWidth(72)


def configure_tracking_field(
    widget: QWidget,
    *,
    full_column: bool = False,
    compact_numeric: bool = False,
) -> None:
    if compact_numeric:
        widget.setFixedWidth(INSPECTOR_NUMERIC_FIELD_WIDTH)
        widget.setMinimumHeight(TRACKING_FIELD_MIN_HEIGHT)
        apply_inspector_field_style(widget)
        widget.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Fixed,
        )
        return
    if full_column:
        widget.setMinimumWidth(0)
        widget.setMinimumHeight(TRACKING_FIELD_MIN_HEIGHT)
        apply_inspector_field_style(widget)
    else:
        widget.setMinimumWidth(140)
        widget.setMinimumHeight(30)
    policy = QSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Fixed,
    )
    widget.setSizePolicy(policy)


def add_tracking_setting_row(
    layout: QVBoxLayout,
    label_text: str,
    widget: QWidget,
    tooltip: str,
    *,
    compact: bool = False,
    inline_numeric: bool = False,
) -> None:
    label = QLabel(label_text)
    label.setWordWrap(True)
    label.setSizePolicy(
        QSizePolicy.Policy.Preferred,
        QSizePolicy.Policy.Maximum,
    )
    if compact or inline_numeric:
        apply_inspector_field_label_style(label)
    label.setToolTip(tooltip)
    widget.setToolTip(tooltip)
    if inline_numeric:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(label, stretch=1)
        row.addWidget(
            widget,
            alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        layout.addLayout(row)
        return
    layout.addWidget(label)
    if compact:
        layout.addSpacing(SIDE_PANEL_LABEL_CONTROL_GAP)
    layout.addWidget(widget)


def build_workbench_side_panel_scroll(content: QWidget) -> QScrollArea:
    """Shared scroll container for metric settings in the adjacent side panel."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    apply_inspector_scroll_style(scroll)
    content.setStyleSheet(f"background-color: transparent;")
    scroll.setWidget(content)
    return scroll


def build_workbench_vertical_divider() -> QFrame:
    """Thin divider between the hero preview and adjacent inspector panel."""
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setFrameShadow(QFrame.Shadow.Plain)
    line.setFixedWidth(1)
    line.setStyleSheet(STYLE_WORKBENCH_VERTICAL_DIVIDER)
    line.setSizePolicy(
        QSizePolicy.Policy.Fixed,
        QSizePolicy.Policy.Expanding,
    )
    return line


def build_preview_controls_divider() -> QFrame:
    """Subtle separator between the image workspace and status/playback controls."""
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setFrameShadow(QFrame.Shadow.Plain)
    line.setFixedHeight(1)
    line.setStyleSheet(STYLE_PREVIEW_CONTROLS_DIVIDER)
    line.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Fixed,
    )
    return line


def build_inspector_fields_section(
    rows: list[tuple[str, QWidget, str]],
) -> QWidget:
    """Flat inspector field list without group-box framing."""
    section = QWidget()
    layout = QVBoxLayout(section)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(SIDE_PANEL_FIELD_GROUP_SPACING)
    for label_text, widget, tooltip in rows:
        inline_numeric = isinstance(widget, (QSpinBox, QDoubleSpinBox))
        if inline_numeric:
            configure_tracking_field(widget, compact_numeric=True)
        add_tracking_setting_row(
            layout,
            label_text,
            widget,
            tooltip,
            compact=True,
            inline_numeric=inline_numeric,
        )
    return section


def _clear_layout(layout: QVBoxLayout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
        child = item.layout()
        if child is not None:
            _clear_layout(child)  # type: ignore[arg-type]


def _sample_results_value_height(label: QLabel, width: int) -> int:
    if width <= 0:
        return max(label.fontMetrics().height(), label.sizeHint().height())
    return max(label.fontMetrics().height(), label.heightForWidth(width))


class _SampleResultsPairedValueLabel(QLabel):
    """Right-aligned measurement value used in a stacked px/frame and µm/s pair."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )
        apply_sample_results_value_style(self)


class _SampleResultsValueStack(QWidget):
    """Stack paired measurement values with no gap between the two lines.

    Qt's vertical layout can place the second Windows label a couple of
    pixels above the first label's wrapped height. Positioning the pair
    from each label's height-for-width keeps the lines adjacent.
    """

    def __init__(self, primary_text: str, secondary_text: str) -> None:
        super().__init__()
        self.primary = _SampleResultsPairedValueLabel(primary_text)
        self.secondary = _SampleResultsPairedValueLabel(secondary_text)
        self.primary.setParent(self)
        self.secondary.setParent(self)
        self.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )

    def sizeHint(self):
        width = max(self.primary.sizeHint().width(), self.secondary.sizeHint().width())
        height = (
            _sample_results_value_height(self.primary, width)
            + SAMPLE_RESULTS_PAIR_SPACING
            + _sample_results_value_height(self.secondary, width)
        )
        hint = super().sizeHint()
        hint.setWidth(width)
        hint.setHeight(height)
        return hint

    def minimumSizeHint(self):
        hint = self.sizeHint()
        hint.setWidth(
            max(self.primary.minimumSizeHint().width(), self.secondary.minimumSizeHint().width())
        )
        return hint

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_values()

    def _place_values(self) -> None:
        width = self.width()
        if width <= 0:
            return
        primary_height = _sample_results_value_height(self.primary, width)
        secondary_height = _sample_results_value_height(self.secondary, width)
        self.primary.setGeometry(0, 0, width, primary_height)
        secondary_top = primary_height + SAMPLE_RESULTS_PAIR_SPACING
        self.secondary.setGeometry(0, secondary_top, width, secondary_height)
        stacked = secondary_top + secondary_height
        if self.minimumHeight() != stacked:
            self.setMinimumHeight(stacked)
        if self.maximumHeight() != stacked:
            self.setMaximumHeight(stacked)


def populate_sample_results_rows(
    window: MainWindow,
    rows: tuple[SampleResultDisplayRow, ...] | list[SampleResultDisplayRow],
    *,
    detail: str = "",
    stale: bool = False,
) -> None:
    """Render compact Sample Results rows in the inspector."""
    window.lbl_sample_results.setText(SAMPLE_RESULTS_HEADING)
    stale_label = window.__dict__.get("lbl_sample_results_stale")
    if stale_label is not None:
        stale_label.setVisible(bool(stale))
        stale_label.setText(SAMPLE_RESULTS_STALE_NOTE if stale else "")
    detail_label = window.__dict__.get("lbl_sample_results_detail")
    rows_host = window.__dict__.get("_sample_results_rows_host")
    rows_layout = window.__dict__.get("_sample_results_rows_layout")
    if detail_label is not None:
        detail_label.setVisible(bool(detail) and not rows)
        detail_label.setText(detail)
    if rows_host is None or rows_layout is None:
        return
    _clear_layout(rows_layout)
    rows_host.setVisible(bool(rows))
    for row in rows:
        host = QWidget()
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        host_layout.setSpacing(SAMPLE_RESULTS_PAIR_SPACING)
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(SAMPLE_RESULTS_LABEL_VALUE_SPACING)
        label = QLabel(row.label)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        label_policy = QSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Minimum,
        )
        label_policy.setHeightForWidth(True)
        label.setSizePolicy(label_policy)
        apply_sample_results_label_style(label)
        if row.secondary:
            values = _SampleResultsValueStack(row.primary, row.secondary)
            primary = values.primary
        else:
            values = QWidget()
            values_layout = QVBoxLayout(values)
            values_layout.setContentsMargins(0, 0, 0, 0)
            values_layout.setSpacing(SAMPLE_RESULTS_PAIR_SPACING)
            primary = QLabel(row.primary)
            primary.setWordWrap(True)
            primary.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            primary_policy = QSizePolicy(
                QSizePolicy.Policy.Preferred,
                QSizePolicy.Policy.Minimum,
            )
            primary_policy.setHeightForWidth(True)
            primary.setSizePolicy(primary_policy)
            apply_sample_results_value_style(primary)
            values_layout.addWidget(primary)
        line.addWidget(label, stretch=1)
        line.addWidget(values, stretch=0)
        host_layout.addLayout(line)
        if row.note:
            note = QLabel(row.note)
            note.setWordWrap(True)
            apply_muted_hint_style(note)
            host_layout.addWidget(note)
        rows_layout.addWidget(host)


def assemble_playback_controls_layout(
    *,
    play_button: QPushButton,
    frame_label: QLabel,
    frame_slider: QSlider,
    speed_label: QLabel,
    speed_combo: QComboBox,
    speed_row_before_stretch: tuple[QWidget, ...] = (),
    speed_row_after_stretch: tuple[QWidget, ...] = (),
    footer_row_after_stretch: tuple[QWidget, ...] = (),
    compact_bar: bool = False,
) -> QVBoxLayout:
    """Shared playback layout for full-sample and Metric Analysis preview."""
    layout = QVBoxLayout()
    layout.setSpacing(CONTROL_ROW_SPACING)
    transport_row = QHBoxLayout()
    transport_row.setSpacing(WORKBENCH_SPEED_ROW_SPACING)
    transport_row.addWidget(play_button)
    transport_row.addWidget(frame_label)
    transport_row.addWidget(frame_slider, stretch=1)
    if compact_bar:
        transport_row.addWidget(speed_label, alignment=Qt.AlignmentFlag.AlignVCenter)
        transport_row.addWidget(speed_combo, alignment=Qt.AlignmentFlag.AlignVCenter)
        for widget in (*speed_row_before_stretch, *speed_row_after_stretch):
            transport_row.addWidget(widget, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(transport_row)
        return layout
    speed_row = QHBoxLayout()
    speed_row.setSpacing(WORKBENCH_SPEED_ROW_SPACING)
    row_align = Qt.AlignmentFlag.AlignVCenter
    speed_row.addWidget(speed_label, alignment=row_align)
    speed_row.addWidget(speed_combo, alignment=row_align)
    for widget in speed_row_before_stretch:
        speed_row.addWidget(widget, alignment=row_align)
    speed_row.addStretch()
    for widget in speed_row_after_stretch:
        speed_row.addWidget(widget, alignment=row_align)
    layout.addLayout(transport_row)
    layout.addLayout(speed_row)
    if footer_row_after_stretch:
        footer_host = QWidget()
        footer_host.setFixedHeight(PLAYBACK_RETURN_ROW_HEIGHT)
        footer_row = QHBoxLayout(footer_host)
        footer_row.setContentsMargins(0, 0, 0, 0)
        footer_row.addStretch()
        for widget in footer_row_after_stretch:
            footer_row.addWidget(widget, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(footer_host)
    return layout


def create_playback_play_button(window: MainWindow, *, tooltip: str) -> QPushButton:
    btn = QPushButton("Play")
    btn.setToolTip(tooltip)
    btn.clicked.connect(window._playback_toggle)
    apply_workbench_playback_button(btn)
    return btn


def create_playback_frame_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setMinimumWidth(PLAYBACK_FRAME_LABEL_MIN_WIDTH)
    apply_workbench_playback_label_style(label)
    return label


def create_playback_slider(*, value_changed) -> QSlider:
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setMinimumWidth(PLAYBACK_SLIDER_MIN_WIDTH)
    slider.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Fixed,
    )
    slider.valueChanged.connect(value_changed)
    return slider


def create_playback_speed_label() -> QLabel:
    label = QLabel("Speed:")
    apply_workbench_playback_label_style(label)
    return label


def create_playback_speed_combo(window: MainWindow, *, value_changed) -> QComboBox:
    combo = QComboBox()
    combo.addItems(list(PLAYBACK_SPEED_OPTIONS))
    combo.setCurrentText("1×")
    apply_workbench_playback_speed_combo(combo)
    combo.currentTextChanged.connect(value_changed)
    return combo


def build_main_workspace(window: MainWindow) -> None:
    central = QWidget()
    window.setCentralWidget(central)
    layout = QHBoxLayout(central)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    splitter = QSplitter(Qt.Orientation.Horizontal)
    window._left_sidebar = build_left_sidebar(window)
    splitter.addWidget(window._left_sidebar)
    workspace = QWidget()
    workspace.setObjectName("workspaceColumn")
    workspace.setAutoFillBackground(True)
    workspace.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    workspace_layout = QVBoxLayout(workspace)
    workspace_layout.setContentsMargins(0, 0, 0, 0)
    workspace_layout.setSpacing(0)
    window._preview_page = build_center_preview_page(window)
    preview_page = window._preview_page
    window._analysis_view = AnalysisViewWidget()
    window._center_stack = QStackedWidget()
    window._center_stack.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    window._center_stack.addWidget(preview_page)
    analysis_page = build_analysis_page(window)
    window._analysis_page = analysis_page
    window._center_stack.addWidget(analysis_page)
    workspace_layout.addWidget(window._center_stack, stretch=1)
    window._workspace_column = workspace
    splitter.addWidget(workspace)
    splitter.setStretchFactor(0, 0)
    splitter.setStretchFactor(1, 1)
    splitter.setCollapsible(0, False)
    splitter.setCollapsible(1, False)
    apply_main_splitter_style(splitter)
    splitter.setSizes(
        sanitize_main_splitter_sizes(
            DEFAULT_SPLITTER_SIZES,
            explorer_min=LEFT_PANEL_MIN_WIDTH,
        )
    )
    splitter.splitterMoved.connect(window._update_workspace_label)
    window._main_splitter = splitter
    layout.addWidget(splitter, stretch=1)
    sync_sidebar_safe_area(window)


def build_left_sidebar(window: MainWindow) -> QWidget:
    """Explorer sidebar (import/setup is in the menu bar)."""
    panel = QWidget()
    apply_explorer_panel_style(panel)
    panel.setMinimumWidth(LEFT_PANEL_MIN_WIDTH)
    panel.setMaximumWidth(360)
    panel.setSizePolicy(
        QSizePolicy.Policy.Preferred,
        QSizePolicy.Policy.Expanding,
    )
    layout = QVBoxLayout(panel)
    apply_explorer_panel_margins(layout)
    layout.addWidget(build_samples_panel(window), stretch=1)
    return panel


def build_explorer_tree_host(window: MainWindow) -> QWidget:
    """Explorer file tree, aligned with the other workspace panels."""
    host = QWidget()
    configure_explorer_tree_host(host)
    window._explorer_tree_host = host
    layout = QVBoxLayout(host)
    apply_explorer_panel_margins(layout)
    layout.setContentsMargins(0, PANEL_MARGIN, 0, 0)
    layout.setSpacing(0)
    # Retained for the existing workspace-label update; not shown in the panel.
    window.lbl_workspace = QLabel(host)
    window.lbl_workspace.hide()
    window.lbl_explorer_empty = QLabel("Create a Condition Group to begin.")
    window.lbl_explorer_empty.setObjectName("explorerEmptyHint")
    window.lbl_explorer_empty.setWordWrap(True)
    apply_explorer_empty_hint_style(window.lbl_explorer_empty)
    window.lbl_explorer_empty.setVisible(False)
    layout.addWidget(window.lbl_explorer_empty)
    window.tree_samples = ExplorerTreeWidget()
    window.tree_samples.setHeaderHidden(True)
    window.tree_samples.setRootIsDecorated(True)
    window.tree_samples.setAlternatingRowColors(False)
    window.tree_samples.setSelectionMode(
        QAbstractItemView.SelectionMode.ExtendedSelection
    )
    window.tree_samples.currentItemChanged.connect(window._on_explorer_selection_changed)
    window.tree_samples.itemSelectionChanged.connect(
        window._on_explorer_item_selection_changed,
        Qt.ConnectionType.QueuedConnection,
    )
    window.tree_samples.setContextMenuPolicy(
        Qt.ContextMenuPolicy.CustomContextMenu
    )
    window.tree_samples.customContextMenuRequested.connect(
        window._on_explorer_context_menu
    )
    window.tree_samples.sample_drop_requested.connect(
        window._on_explorer_sample_dropped
    )
    window.tree_samples.sample_reorder_requested.connect(
        window._on_explorer_sample_reordered
    )
    window.tree_samples.external_files_drop_requested.connect(
        window._on_explorer_external_files_dropped
    )
    tree_container = QWidget()
    tree_layout = QVBoxLayout(tree_container)
    apply_explorer_tree_content_margins(tree_layout)
    tree_layout.setSpacing(0)
    tree_layout.addWidget(window.tree_samples)
    layout.addWidget(tree_container, stretch=1)
    return host


def build_samples_panel(window: MainWindow) -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    apply_explorer_panel_margins(layout)
    layout.setSpacing(0)
    layout.addWidget(build_explorer_tree_host(window), stretch=1)
    window.combo_filter_group = QComboBox()
    window.combo_filter_group.setVisible(False)
    return panel


def create_metric_mode_widgets(window: MainWindow) -> None:
    """Inspection-mode selector at the top of the Metric Analysis side panel."""
    if hasattr(window, "combo_metric_mode"):
        return
    window.combo_metric_mode = QComboBox()
    window.combo_metric_mode.addItem("Template Tracking", "template")
    window.combo_metric_mode.addItem("Optical Flow", "optical_flow")
    window.combo_metric_mode.addItem("F-actin Orientation", "orientation")
    window.combo_metric_mode.addItem("Manual Filament Orientation", "manual_orientation")
    window.combo_metric_mode.setToolTip(
        "Inspection Mode: Template Tracking and Optical Flow are "
        "motion analyses; F-actin Orientation is automatic structural; "
        "Manual Filament Orientation inspects the saved manual snapshot."
    )
    apply_workbench_settings_combo(window.combo_metric_mode)
    window.combo_metric_mode.currentIndexChanged.connect(
        window._on_cropped_metric_mode_changed
    )
    window._metric_mode_widgets = ()


def build_metric_mode_selector_section(window: MainWindow) -> QWidget:
    """Inspection-mode selector pinned above metric settings."""
    create_metric_mode_widgets(window)
    section = QWidget()
    section.setSizePolicy(
        QSizePolicy.Policy.Preferred,
        QSizePolicy.Policy.Maximum,
    )
    layout = QVBoxLayout(section)
    apply_side_panel_inner_margins(layout)
    layout.setSpacing(SIDE_PANEL_LABEL_CONTROL_GAP)
    label = QLabel("Inspection Mode")
    label.setWordWrap(True)
    apply_inspector_field_label_style(label)
    label.setToolTip(window.combo_metric_mode.toolTip())
    layout.addWidget(label)
    layout.addWidget(window.combo_metric_mode)
    return section

def build_workbench_action_mode_slot(window: MainWindow) -> QStackedWidget:
    """Swap Metric Analysis and Return to Full Preview in one fixed slot."""
    slot = QStackedWidget()
    configure_workbench_action_mode_slot(slot)
    slot.addWidget(window.btn_metric_analysis)
    slot.addWidget(window.btn_return_full_preview)
    slot.setCurrentIndex(WORKBENCH_ACTION_MODE_FULL)
    window._workbench_action_mode_slot = slot
    return slot


def build_hidden_preview_mode_banner(window: MainWindow) -> QWidget:
    """Retain preview-mode label for status updates without visible chrome."""
    host = QWidget()
    host.setFixedHeight(0)
    host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    window.lbl_preview_mode = QLabel("")
    window.lbl_preview_mode.hide()
    layout.addWidget(window.lbl_preview_mode)
    return host


def build_center_preview_page(window: MainWindow) -> QWidget:
    preview_page = QWidget()
    preview_page.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    center_layout = QVBoxLayout(preview_page)
    center_layout.setContentsMargins(0, 0, 0, 0)
    center_layout.setSpacing(0)
    center_layout.addWidget(build_preview_workspace_host(window), stretch=1)

    window._hidden_preview_mode_host = build_hidden_preview_mode_banner(window)
    center_layout.addWidget(window._hidden_preview_mode_host)
    window._hidden_export_host = build_hidden_export_host(window)
    center_layout.addWidget(window._hidden_export_host)
    window._hidden_orientation_host = build_hidden_orientation_host(window)
    center_layout.addWidget(window._hidden_orientation_host)
    window._hidden_frame_host = build_hidden_frame_controls(window)
    center_layout.addWidget(window._hidden_frame_host)
    return preview_page


def build_preview_workspace_host(window: MainWindow) -> QWidget:
    """Image workspace and the unified right inspector."""
    host = QWidget()
    host.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(build_preview_images_panel(window), stretch=1)
    window._preview_workspace_host = host
    return host


def build_preview_images_panel(window: MainWindow) -> QWidget:
    """Microscope canvas, playback strip, and the right inspector."""
    panel = QWidget()
    apply_workspace_preview_panel_style(panel)
    panel.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    images_layout = QHBoxLayout(panel)
    images_layout.setContentsMargins(0, 0, 0, 0)
    images_layout.setSpacing(0)

    window._image_column = QWidget()
    apply_workspace_preview_panel_style(window._image_column)
    window._image_column.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    image_layout = QVBoxLayout(window._image_column)
    image_layout.setContentsMargins(0, 0, 0, 0)
    image_layout.setSpacing(0)
    window.canvas = ImageCanvas(window)
    window.canvas.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    image_layout.addWidget(window.canvas, stretch=1)
    build_sample_playback_controls(window, image_layout)
    images_layout.addWidget(window._image_column, stretch=1)
    images_layout.addWidget(build_workbench_vertical_divider())
    images_layout.addWidget(build_right_inspector(window))

    window._preview_images_panel = panel
    window._image_workspace_row = panel
    return panel


def build_right_inspector(window: MainWindow) -> QWidget:
    """Sample Results, the view's controls, and the view's actions."""
    host = QWidget()
    configure_workbench_adjacent_panel(host)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(
        INSPECTOR_LEFT_MARGIN,
        METRIC_STATUS_TOP_SPACING,
        INSPECTOR_RIGHT_MARGIN,
        INSPECTOR_BOTTOM_MARGIN,
    )
    layout.setSpacing(8)
    build_metric_status_labels_row(window, layout)
    layout.addWidget(build_sample_results_beside_canvas(window))
    layout.addWidget(build_preview_controls_divider())

    window._roi_preview_host = build_roi_preview_panel(window)
    window._metric_settings_host = build_metric_settings_host(window)
    window._adjacent_panel_stack = QStackedWidget()
    configure_workbench_adjacent_panel_stack(window._adjacent_panel_stack)
    window._adjacent_panel_stack.addWidget(window._roi_preview_host)
    window._adjacent_panel_stack.addWidget(window._metric_settings_host)
    layout.addWidget(window._adjacent_panel_stack, stretch=1)
    layout.addWidget(build_inspector_actions(window))
    window._inspector_host = host
    return host


def build_sample_results_beside_canvas(window: MainWindow) -> QWidget:
    """Scientific results at the top of the right inspector."""
    host = QWidget()
    host.setSizePolicy(
        QSizePolicy.Policy.Preferred,
        QSizePolicy.Policy.Preferred,
    )
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(ROI_HINT_STATUS_SPACING)
    window.lbl_sample_results = QLabel(SAMPLE_RESULTS_HEADING)
    window.lbl_sample_results.setWordWrap(True)
    window.lbl_sample_results.setAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )
    apply_sample_results_heading_style(window.lbl_sample_results)
    layout.addWidget(window.lbl_sample_results)
    window.lbl_sample_results_stale = QLabel("")
    window.lbl_sample_results_stale.setWordWrap(True)
    apply_muted_hint_style(window.lbl_sample_results_stale)
    window.lbl_sample_results_stale.hide()
    layout.addWidget(window.lbl_sample_results_stale)
    window.lbl_sample_results_detail = QLabel("Run Metrics to populate.")
    window.lbl_sample_results_detail.setWordWrap(True)
    apply_hint_style(window.lbl_sample_results_detail)
    layout.addWidget(window.lbl_sample_results_detail)
    rows_host = QWidget()
    rows_layout = QVBoxLayout(rows_host)
    rows_layout.setContentsMargins(0, 2, 0, 0)
    rows_layout.setSpacing(SAMPLE_RESULTS_ROW_SPACING)
    rows_host.hide()
    window._sample_results_rows_host = rows_host
    window._sample_results_rows_layout = rows_layout
    layout.addWidget(rows_host)
    window._sample_results_host = host
    populate_sample_results_rows(
        window,
        (),
        detail="Run Metrics to populate.",
    )
    return host


def build_roi_preview_panel(window: MainWindow) -> QWidget:
    """Full Preview controls: Cell Boundary, Nucleus, and calibration."""
    host = QWidget()
    configure_workbench_adjacent_panel(host, pin_width=False)
    outer = QVBoxLayout(host)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(0)
    content = QWidget()
    layout = QVBoxLayout(content)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(SIDE_PANEL_FIELD_GROUP_SPACING)

    window.lbl_workflow_next = QLabel("Select a sample to begin.")
    window.lbl_workflow_next.setWordWrap(True)
    apply_hint_style(window.lbl_workflow_next)
    layout.addWidget(window.lbl_workflow_next)
    layout.addSpacing(SIDE_PANEL_SECTION_SPACING)

    window.lbl_cell_boundary = QLabel("Cell Boundary")
    apply_inspector_field_label_style(window.lbl_cell_boundary)
    layout.addWidget(window.lbl_cell_boundary)

    sensitivity_row = QHBoxLayout()
    sensitivity_row.setContentsMargins(0, 0, 0, 0)
    sensitivity_row.setSpacing(6)
    window.lbl_cell_boundary_tighter = QLabel("Tighter")
    apply_muted_hint_style(window.lbl_cell_boundary_tighter)
    window.slider_cell_boundary = QSlider(Qt.Orientation.Horizontal)
    apply_cell_boundary_slider_style(window.slider_cell_boundary)
    window.slider_cell_boundary.setRange(0, 100)
    window.slider_cell_boundary.setValue(50)
    window.slider_cell_boundary.setToolTip(
        "Tighter excludes more weak/background pixels. "
        "Broader retains more dim cell signal."
    )
    window.slider_cell_boundary.valueChanged.connect(
        window._on_cell_boundary_slider_changed
    )
    window.slider_cell_boundary.sliderReleased.connect(
        window._on_cell_boundary_slider_released
    )
    window.lbl_cell_boundary_broader = QLabel("Broader")
    apply_muted_hint_style(window.lbl_cell_boundary_broader)
    sensitivity_row.addWidget(window.lbl_cell_boundary_tighter)
    sensitivity_row.addWidget(window.slider_cell_boundary, stretch=1)
    sensitivity_row.addWidget(window.lbl_cell_boundary_broader)
    layout.addLayout(sensitivity_row)
    layout.addSpacing(SIDE_PANEL_SECTION_SPACING)

    window.lbl_nucleus_section = QLabel("Nucleus (optional)")
    apply_inspector_field_label_style(window.lbl_nucleus_section)
    layout.addWidget(window.lbl_nucleus_section)
    window.lbl_nucleus_cutoff_hint = QLabel("")
    window.lbl_nucleus_cutoff_hint.setWordWrap(True)
    apply_muted_hint_style(window.lbl_nucleus_cutoff_hint)
    window.lbl_nucleus_cutoff_hint.hide()
    layout.addWidget(window.lbl_nucleus_cutoff_hint)

    nucleus_row = QHBoxLayout()
    nucleus_row.setContentsMargins(0, 0, 0, 0)
    nucleus_row.setSpacing(6)
    window.btn_select_nucleus = QPushButton("Select Nucleus")
    window.btn_select_nucleus.setCheckable(True)
    window.btn_select_nucleus.setToolTip(
        "Click the nucleus center. You choose the horizontal position; "
        "the Measurement Cutoff sets the vertical level. Required for "
        "Toward Nucleus and F-actin Orientation."
    )
    window.btn_select_nucleus.clicked.connect(window._on_set_nucleus_mode)
    apply_workbench_action_button(window.btn_select_nucleus, expanding=True)
    window.btn_select_nucleus.setEnabled(False)
    window.btn_clear_nucleus = QPushButton("Clear")
    window.btn_clear_nucleus.setToolTip("Clear the nucleus center.")
    window.btn_clear_nucleus.clicked.connect(window._on_clear_nucleus)
    apply_workbench_action_button(window.btn_clear_nucleus, expanding=True)
    window.btn_clear_nucleus.setEnabled(False)
    nucleus_row.addWidget(window.btn_select_nucleus, stretch=1)
    nucleus_row.addWidget(window.btn_clear_nucleus, stretch=1)
    layout.addLayout(nucleus_row)
    window.lbl_pending_review_hint = QLabel("")
    window.lbl_pending_review_hint.setWordWrap(True)
    apply_muted_hint_style(window.lbl_pending_review_hint)
    window.lbl_pending_review_hint.hide()
    layout.addWidget(window.lbl_pending_review_hint)
    window.btn_approve_review = QPushButton("Approve Review")
    window.btn_approve_review.setToolTip(
        "Confirm the current cell boundary, Measurement Cutoff, and nucleus. "
        "Required before F-actin Orientation and manual Filament Orientation."
    )
    window.btn_approve_review.clicked.connect(window._on_approve_review)
    apply_workbench_action_button(window.btn_approve_review, expanding=True)
    window.btn_approve_review.hide()
    layout.addWidget(window.btn_approve_review)
    layout.addSpacing(SIDE_PANEL_SECTION_SPACING)

    create_tracking_setting_widgets(window)
    layout.addWidget(build_timing_settings_section(window))
    layout.addStretch(1)
    outer.addWidget(build_workbench_side_panel_scroll(content))

    window.lbl_roi_preview_empty = QLabel("")
    window.lbl_roi_preview_empty.hide()
    window.roi_preview_canvas = ImageCanvas(window)
    window.roi_preview_canvas.set_interactive(False)
    window.roi_preview_canvas.hide()
    return host


def build_metric_status_labels_row(window: MainWindow, layout: QVBoxLayout) -> None:
    """Metric freshness at the top of the inspector, outside the control pages."""
    host = QWidget()
    metric_status_labels = QVBoxLayout(host)
    metric_status_labels.setContentsMargins(0, 0, 0, 0)
    metric_status_labels.setSpacing(METRIC_STATUS_LABEL_SPACING)
    status_row = QHBoxLayout()
    status_row.setContentsMargins(0, 0, 0, 0)
    status_row.setSpacing(6)
    window.lbl_metric_status_caption = QLabel(METRIC_STATUS_CAPTION)
    window.lbl_metric_status_caption.setAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )
    apply_metric_status_caption_style(window.lbl_metric_status_caption)
    window.lbl_metric_status = QLabel("Not analyzed")
    window.lbl_metric_status.setAlignment(
        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    )
    apply_metric_status_value_style(window.lbl_metric_status)
    status_row.addWidget(window.lbl_metric_status_caption, stretch=1)
    status_row.addWidget(window.lbl_metric_status, stretch=0)
    metric_status_labels.addLayout(status_row)
    window.lbl_last_analyzed = QLabel("Last analyzed: —")
    window.lbl_last_analyzed.setAlignment(Qt.AlignmentFlag.AlignLeft)
    apply_muted_hint_style(window.lbl_last_analyzed)
    metric_status_labels.addWidget(window.lbl_last_analyzed)
    metric_status_labels.addSpacing(6)
    metric_status_labels.addWidget(build_preview_controls_divider())
    host.hide()
    window._metric_status_host = host
    window.lbl_metric_status_caption.hide()
    window.lbl_metric_status.hide()
    window.lbl_last_analyzed.hide()
    layout.addWidget(host)


def create_metric_action_buttons(window: MainWindow) -> tuple[QPushButton, QPushButton]:
    """Metric Analysis and Run Metrics, placed on the inspector action row."""
    window.btn_metric_analysis = window._tool_button(
        METRIC_ANALYSIS_VIEW_LABEL,
        "Open the cropped ROI metric analysis view with Template Tracking "
        "and Optical Flow metrics, overlay, and playback.",
        window._on_show_metric_analysis_view,
    )
    window.btn_run_metrics = window._tool_button(
        "Run Metrics",
        "Compute Template Tracking and Optical Flow metrics for the current "
        "Sample using its cell boundary and nucleus.",
        window._on_run_metrics_clicked,
    )
    window.btn_run_metrics.setEnabled(False)
    window.btn_run_metrics.hide()
    return window.btn_metric_analysis, window.btn_run_metrics


def build_inspector_actions(window: MainWindow) -> QWidget:
    """View actions fixed at the bottom of the inspector, outside the scroll."""
    host = QWidget()
    outer = QVBoxLayout(host)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(6)
    outer.addWidget(build_preview_controls_divider())
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    create_metric_action_buttons(window)
    window.btn_return_full_preview = QPushButton("Return to Full Preview")
    window.btn_return_full_preview.clicked.connect(window._exit_cropped_preview_mode)
    apply_workbench_action_button(window.btn_metric_analysis, expanding=True)
    apply_workbench_action_button(window.btn_run_metrics, expanding=True)
    apply_workbench_action_button(window.btn_return_full_preview, expanding=True)
    window._workbench_action_mode_slot = build_workbench_action_mode_slot(window)
    row.addWidget(window._workbench_action_mode_slot, stretch=1)
    row.addWidget(window.btn_run_metrics, stretch=1)
    outer.addLayout(row)
    window.btn_trace_filaments = QPushButton("Trace Filaments")
    window.btn_trace_filaments.setToolTip(
        "Trace named F-actin filaments on the current sample."
    )
    window.btn_trace_filaments.clicked.connect(window._on_trace_filaments)
    apply_workbench_action_button(window.btn_trace_filaments, expanding=True)
    window.btn_trace_filaments.hide()
    outer.addWidget(window.btn_trace_filaments)
    window._inspector_actions = host
    host.hide()
    return host


def build_sample_playback_controls(window: MainWindow, parent_layout: QVBoxLayout) -> None:
    host = QWidget()
    apply_workbench_controls_panel_style(host)
    host_layout = QVBoxLayout(host)
    host_layout.setContentsMargins(0, 0, 0, 0)
    host_layout.setSpacing(0)
    host_layout.addWidget(build_preview_controls_divider())
    window.btn_playback_toggle = create_playback_play_button(
        window,
        tooltip="Play or pause preview playback.",
    )
    window.lbl_sample_frame = create_playback_frame_label("Frame —")
    window.slider_sample_frame = create_playback_slider(
        value_changed=window._on_sample_frame_slider,
    )
    window.lbl_sample_playback_speed = create_playback_speed_label()
    window.combo_sample_playback_speed = create_playback_speed_combo(
        window,
        value_changed=window._on_sample_playback_speed_changed,
    )
    window.chk_playback_loop = QCheckBox("Loop")
    window.chk_playback_loop.setStyleSheet(STYLE_WORKBENCH_CHECKBOX)
    window.chk_playback_loop.setToolTip(
        "When checked, playback restarts at the first frame after the last frame."
    )
    window.chk_playback_loop.setChecked(True)
    window._sample_playback_widgets = (
        window.btn_playback_toggle,
        window.lbl_sample_frame,
        window.slider_sample_frame,
        window.lbl_sample_playback_speed,
        window.combo_sample_playback_speed,
        window.chk_playback_loop,
    )
    window._preview_control_widgets = ()
    playback_layout = assemble_playback_controls_layout(
        play_button=window.btn_playback_toggle,
        frame_label=window.lbl_sample_frame,
        frame_slider=window.slider_sample_frame,
        speed_label=window.lbl_sample_playback_speed,
        speed_combo=window.combo_sample_playback_speed,
        speed_row_before_stretch=(window.chk_playback_loop,),
        speed_row_after_stretch=(),
        compact_bar=True,
    )
    # The former status bar sat under this strip. Keep that height in the
    # playback band and center the control row so the viewport does not grow.
    reserve = QStatusBar().sizeHint().height()
    window._bottom_chrome_reserve = max(0, int(reserve))
    playback_layout.setContentsMargins(8, 4, 8, 4)
    host_layout.addStretch(1)
    host_layout.addLayout(playback_layout)
    host_layout.addStretch(1)
    content_height = max(host.sizeHint().height(), host.minimumSizeHint().height())
    host.setFixedHeight(content_height + window._bottom_chrome_reserve)
    window._hide_widgets(window._sample_playback_widgets)
    window._sample_playback_host = host
    host.hide()
    parent_layout.addWidget(host)
    window._bottom_chrome_spacer = QWidget()
    window._bottom_chrome_spacer.setFixedHeight(window._bottom_chrome_reserve)
    parent_layout.addWidget(window._bottom_chrome_spacer)


def build_hidden_frame_controls(window: MainWindow) -> QWidget:
    """Frame index widgets kept for navigation logic; not shown in the sidebar."""
    host = QWidget()
    host.setFixedHeight(0)
    host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    window.lbl_frame_info = QLabel("Frame: —")
    window.slider_frame = QSlider(Qt.Orientation.Horizontal)
    window.slider_frame.valueChanged.connect(window._on_frame_slider)
    window.spin_frame = NoWheelSpinBox()
    window.spin_frame.valueChanged.connect(window._on_frame_spin)
    layout.addWidget(window.lbl_frame_info)
    layout.addWidget(window.slider_frame)
    layout.addWidget(window.spin_frame)
    return host


def build_analysis_page(window: MainWindow) -> QWidget:
    """Center workbench Analysis view with navigation controls."""
    page = QWidget()
    layout = QVBoxLayout(page)
    apply_panel_margins(layout)
    layout.setSpacing(PANEL_SECTION_SPACING)

    window.btn_refresh_analysis = QPushButton("Refresh Analysis")
    window.btn_refresh_analysis.setToolTip(
        "Reload analysis tables from saved tracking and motion-index results."
    )
    window.btn_refresh_analysis.clicked.connect(window.refresh_analysis_view)
    window.btn_return_to_samples = QPushButton("Return to Samples")
    window.btn_return_to_samples.setToolTip(
        "Leave Analysis and return to the sample preview workflow."
    )
    window.btn_return_to_samples.clicked.connect(window._on_return_to_samples)
    window._analysis_view.attach_navigation_buttons(
        window.btn_refresh_analysis,
        window.btn_return_to_samples,
    )
    # attach_navigation_buttons places Return to Samples on the left and
    # Refresh Analysis on the right.
    layout.addWidget(window._analysis_view, stretch=1)
    return page


def build_metric_settings_host(window: MainWindow) -> QWidget:
    """Tracking settings page inside the right inspector."""
    host = QWidget()
    configure_workbench_adjacent_panel(host, pin_width=False)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(SIDE_PANEL_SECTION_SPACING)
    layout.addWidget(build_metric_mode_selector_section(window))
    window._metric_settings_stack = build_metric_settings_stack(window)
    layout.addWidget(window._metric_settings_stack, stretch=1)
    window._metric_settings_spacer = QWidget()
    window._metric_settings_spacer.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    layout.addWidget(window._metric_settings_spacer, stretch=1)
    window._metric_settings_spacer.hide()
    return host


def build_metric_settings_stack(window: MainWindow) -> QStackedWidget:
    """Template Tracking and Optical Flow settings (Metric Analysis only)."""
    stack = QStackedWidget()
    stack.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    stack.addWidget(build_tracking_settings_page(window))
    stack.addWidget(build_optical_flow_settings_page(window))
    stack.addWidget(build_orientation_settings_page(window))
    stack.addWidget(build_manual_orientation_settings_page(window))
    window._right_stack = stack
    return stack


def build_hidden_orientation_host(window: MainWindow) -> QWidget:
    """Orientation widgets kept for backend sync; not shown in Workbench Stage 1."""
    host = QWidget()
    host.setFixedHeight(0)
    host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
    build_hidden_orientation_controls(window, host)
    return host


def build_hidden_export_host(window: MainWindow) -> QWidget:
    """Export-name widgets kept for backend sync; not shown in Workbench Stage 1."""
    host = QWidget()
    host.setFixedHeight(0)
    host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(build_export_name_panel(window))
    return host


def build_export_name_panel(window: MainWindow) -> QWidget:
    section = QWidget()
    layout = QVBoxLayout(section)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(ROI_HINT_STATUS_SPACING)
    export_label = QLabel("Export name")
    apply_small_secondary_style(export_label)
    layout.addWidget(export_label)
    window.edit_export_name = QLineEdit()
    window.edit_export_name.setPlaceholderText(
        "auto-generated from condition group and sample"
    )
    window.edit_export_name.editingFinished.connect(window._on_export_name_edited)
    layout.addWidget(window.edit_export_name)
    window.lbl_auto_export_name = QLabel("Auto name: —")
    window.lbl_auto_export_name.setWordWrap(True)
    apply_hint_style(window.lbl_auto_export_name)
    layout.addWidget(window.lbl_auto_export_name)
    return section


def build_hidden_orientation_controls(window: MainWindow, parent: QWidget) -> None:
    """Create orientation widgets for backend sync; hidden in Workbench Stage 1."""
    window.spin_custom_angle = NoWheelDoubleSpinBox(parent)
    window.spin_custom_angle.setRange(-180, 180)
    window.spin_custom_angle.setDecimals(1)
    window.spin_custom_angle.setButtonSymbols(
        QAbstractSpinBox.ButtonSymbols.NoButtons
    )
    configure_orient_roi_control(window.spin_custom_angle)
    window.spin_custom_angle.hide()

    window.btn_apply_custom = QPushButton("Apply", parent)
    window.btn_apply_custom.clicked.connect(window._on_apply_custom_angle)
    configure_orient_roi_control(window.btn_apply_custom)
    window.btn_apply_custom.hide()

    window.chk_mirror_y = QCheckBox("Mirror Y-Axis", parent)
    window.chk_mirror_y.setToolTip("Mirror the data left-right before ROI and tracking.")
    window.chk_mirror_y.toggled.connect(window._on_mirror_y_axis)
    window.chk_mirror_y.hide()

    window.btn_flip = QPushButton("Flip 180°", parent)
    window.btn_flip.clicked.connect(window._on_flip_180)
    configure_orient_panel_action_button(window.btn_flip)
    window.btn_flip.hide()

    window.btn_reset_orientation = QPushButton("Reset Orientation", parent)
    window.btn_reset_orientation.clicked.connect(window._on_reset_orientation)
    configure_orient_panel_action_button(window.btn_reset_orientation)
    window.btn_reset_orientation.hide()


def create_tracking_setting_widgets(window: MainWindow) -> None:
    defaults = MotionIndexParams()
    window.combo_track_method = QComboBox()
    window.combo_track_method.addItem(
        "Brightest nearby points",
        TRACKING_METHOD_BRIGHTEST_LOCAL,
    )
    window.combo_track_method.addItem("Template matching", TRACKING_METHOD_TEMPLATE)
    method_index = window.combo_track_method.findData(defaults.tracking_method)
    window.combo_track_method.setCurrentIndex(max(0, method_index))
    window.combo_track_method.setToolTip(
        "How each point is matched in the next frame. Brightest nearby points "
        "uses traditional local brightness matching."
    )

    window.spin_track_points = NoWheelSpinBox()
    window.spin_track_points.setRange(1, 50)
    window.spin_track_points.setValue(defaults.num_starting_points)
    window.spin_track_points.setToolTip(
        "Number of bright F-actin signal points selected in the first frame."
    )

    window.spin_track_spacing = NoWheelSpinBox()
    window.spin_track_spacing.setRange(1, 200)
    window.spin_track_spacing.setValue(defaults.min_point_spacing_px)
    window.spin_track_spacing.setToolTip(
        "Minimum pixel distance between starting points so they are spread out."
    )

    window.spin_track_search = NoWheelSpinBox()
    window.spin_track_search.setRange(1, 100)
    window.spin_track_search.setValue(defaults.search_radius_px)
    window.spin_track_search.setToolTip(
        "Maximum pixel distance a point can move between frames."
    )

    window.spin_track_patch = NoWheelSpinBox()
    window.spin_track_patch.setRange(3, 101)
    window.spin_track_patch.setSingleStep(2)
    window.spin_track_patch.setValue(defaults.template_patch_size_px)
    window.spin_track_patch.setToolTip(
        "Size of the local bright-region centroid patch, and template patch "
        "when template matching is selected. Must be odd."
    )

    window.spin_track_confidence = NoWheelDoubleSpinBox()
    window.spin_track_confidence.setRange(0.0, 1.0)
    window.spin_track_confidence.setDecimals(2)
    window.spin_track_confidence.setSingleStep(0.05)
    window.spin_track_confidence.setValue(defaults.min_template_confidence)
    window.spin_track_confidence.setToolTip(
        "Lowest accepted match score. For brightest-point tracking this is a "
        "normalized local brightness threshold."
    )

    window.spin_track_lookahead = NoWheelSpinBox()
    window.spin_track_lookahead.setRange(0, 3)
    window.spin_track_lookahead.setValue(defaults.lookahead_frames)
    window.spin_track_lookahead.setToolTip(
        "Number of future frames to check if a point is temporarily lost."
    )

    window._tracking_setting_widgets = (
        window.combo_track_method,
        window.spin_track_points,
        window.spin_track_spacing,
        window.spin_track_search,
        window.spin_track_patch,
        window.spin_track_confidence,
        window.spin_track_lookahead,
    )
    for widget in window._tracking_setting_widgets:
        configure_tracking_field(
            widget,
            full_column=True,
            compact_numeric=isinstance(widget, (QSpinBox, QDoubleSpinBox)),
        )
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.valueChanged.connect(window._on_tracking_setting_changed)
        elif isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(window._on_tracking_setting_changed)


def build_timing_settings_section(window: MainWindow) -> QWidget:
    """Per-sample acquisition interval and spatial calibration."""
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(SIDE_PANEL_FORM_SPACING)

    interval_host = QWidget()
    interval_layout = QVBoxLayout(interval_host)
    interval_layout.setContentsMargins(0, 0, 0, 0)
    interval_layout.setSpacing(SIDE_PANEL_FORM_SPACING)
    title = QLabel("Acquisition Interval")
    apply_inspector_field_label_style(title)
    interval_layout.addWidget(title)

    interval_row = QHBoxLayout()
    interval_row.setContentsMargins(0, 0, 0, 0)
    interval_row.setSpacing(6)
    window.edit_acquisition_interval = QLineEdit()
    window.edit_acquisition_interval.setText("60")
    window.edit_acquisition_interval.setPlaceholderText("60")
    window.edit_acquisition_interval.setToolTip(
        "The biological time between consecutive acquired frames. "
        "AVI/MP4 playback FPS is export metadata and does not set this interval."
    )
    apply_inspector_field_style(window.edit_acquisition_interval)
    window.edit_acquisition_interval.editingFinished.connect(
        window._on_acquisition_interval_editing_finished
    )
    interval_suffix = QLabel("seconds/frame")
    apply_muted_hint_style(interval_suffix)
    interval_row.addWidget(window.edit_acquisition_interval, stretch=1)
    interval_row.addWidget(interval_suffix)
    interval_layout.addLayout(interval_row)
    window._acquisition_interval_host = interval_host
    layout.addWidget(interval_host)

    window.lbl_timing_detected = QLabel("60 s between frames")
    window.lbl_timing_detected.hide()
    layout.addWidget(window.lbl_timing_detected)

    spatial_host = QWidget()
    spatial_layout = QVBoxLayout(spatial_host)
    spatial_layout.setContentsMargins(0, 0, 0, 0)
    spatial_layout.setSpacing(SIDE_PANEL_FORM_SPACING)
    spatial_title = QLabel("Spatial Calibration")
    apply_inspector_field_label_style(spatial_title)
    spatial_layout.addWidget(spatial_title)
    spatial_row = QHBoxLayout()
    spatial_row.setContentsMargins(0, 0, 0, 0)
    spatial_row.setSpacing(6)
    window.edit_microns_per_pixel = QLineEdit()
    window.edit_microns_per_pixel.setText("0.265")
    window.edit_microns_per_pixel.setPlaceholderText("0.265")
    window.edit_microns_per_pixel.setToolTip(
        "The physical distance represented by one image pixel, in µm/pixel. "
        "Enter the scale for this sample; do not infer it from playback FPS, "
        "JPEG DPI, filename, or objective magnification."
    )
    apply_inspector_field_style(window.edit_microns_per_pixel)
    window.edit_microns_per_pixel.editingFinished.connect(
        window._on_spatial_calibration_editing_finished
    )
    spatial_suffix = QLabel("µm/pixel")
    apply_muted_hint_style(spatial_suffix)
    spatial_row.addWidget(window.edit_microns_per_pixel, stretch=1)
    spatial_row.addWidget(spatial_suffix)
    spatial_layout.addLayout(spatial_row)
    window._spatial_calibration_host = spatial_host
    layout.addWidget(spatial_host)

    window.lbl_timing_status = QLabel("")
    window.lbl_timing_status.setWordWrap(True)
    apply_hint_style(window.lbl_timing_status)
    window.lbl_timing_status.hide()
    layout.addWidget(window.lbl_timing_status)
    return host


def build_tracking_settings_form(window: MainWindow) -> QWidget:
    rows: list[tuple[str, QWidget, str]] = [
        ("Tracking Method", window.combo_track_method, window.combo_track_method.toolTip()),
        ("Starting Points", window.spin_track_points, window.spin_track_points.toolTip()),
        (
            "Minimum Point Spacing (px)",
            window.spin_track_spacing,
            window.spin_track_spacing.toolTip(),
        ),
        (
            "Search Radius (px)",
            window.spin_track_search,
            window.spin_track_search.toolTip(),
        ),
        (
            "Template Patch Size (px)",
            window.spin_track_patch,
            window.spin_track_patch.toolTip(),
        ),
        (
            "Minimum Match Confidence",
            window.spin_track_confidence,
            window.spin_track_confidence.toolTip(),
        ),
        (
            "Lookahead Frames",
            window.spin_track_lookahead,
            window.spin_track_lookahead.toolTip(),
        ),
    ]
    form = build_inspector_fields_section(rows)
    wrap = QWidget()
    layout = QVBoxLayout(wrap)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(SIDE_PANEL_SECTION_SPACING)
    layout.addWidget(form)
    return wrap


def build_tracking_settings_page(window: MainWindow) -> QWidget:
    # Widgets are created with the Workbench setup panel when available.
    if not hasattr(window, "spin_track_points"):
        create_tracking_setting_widgets(window)
    content = QWidget()
    layout = QVBoxLayout(content)
    apply_side_panel_inner_margins(layout)
    layout.setSpacing(SIDE_PANEL_FORM_SPACING)
    layout.addWidget(build_tracking_settings_form(window))
    layout.addStretch(1)
    scroll = build_workbench_side_panel_scroll(content)
    page = QWidget()
    page_layout = QVBoxLayout(page)
    page_layout.setContentsMargins(0, 0, 0, 0)
    page_layout.addWidget(scroll)
    return page


def create_optical_flow_setting_widgets(window: MainWindow) -> None:
    defaults = OpticalFlowSettings()
    window.spin_of_mask_percentile = NoWheelDoubleSpinBox()
    window.spin_of_mask_percentile.setRange(0.0, 100.0)
    window.spin_of_mask_percentile.setDecimals(1)
    window.spin_of_mask_percentile.setValue(defaults.mask_percentile)
    window.spin_of_mask_percentile.setToolTip(
        "Include pixels brighter than this percentile in optical-flow averaging."
    )

    window.combo_of_blur = QComboBox()
    window.combo_of_blur.addItem("Off (0)", 0)
    window.combo_of_blur.addItem("3", 3)
    window.combo_of_blur.addItem("5", 5)
    window.combo_of_blur.setCurrentIndex(1)
    window.combo_of_blur.setToolTip("Light Gaussian blur applied before optical flow.")

    window.spin_of_pyr_scale = NoWheelDoubleSpinBox()
    window.spin_of_pyr_scale.setRange(0.01, 0.99)
    window.spin_of_pyr_scale.setDecimals(2)
    window.spin_of_pyr_scale.setSingleStep(0.05)
    window.spin_of_pyr_scale.setValue(defaults.pyr_scale)

    window.spin_of_levels = NoWheelSpinBox()
    window.spin_of_levels.setRange(1, 8)
    window.spin_of_levels.setValue(defaults.levels)

    window.spin_of_winsize = NoWheelSpinBox()
    window.spin_of_winsize.setRange(3, 99)
    window.spin_of_winsize.setSingleStep(2)
    window.spin_of_winsize.setValue(defaults.winsize)

    window.spin_of_iterations = NoWheelSpinBox()
    window.spin_of_iterations.setRange(1, 20)
    window.spin_of_iterations.setValue(defaults.iterations)

    window.spin_of_poly_n = NoWheelSpinBox()
    window.spin_of_poly_n.setRange(3, 15)
    window.spin_of_poly_n.setSingleStep(2)
    window.spin_of_poly_n.setValue(defaults.poly_n)

    window.spin_of_poly_sigma = NoWheelDoubleSpinBox()
    window.spin_of_poly_sigma.setRange(0.1, 5.0)
    window.spin_of_poly_sigma.setDecimals(2)
    window.spin_of_poly_sigma.setValue(defaults.poly_sigma)

    viz_defaults = OpticalFlowVisualizationSettings()

    window.spin_of_arrow_spacing = NoWheelSpinBox()
    window.spin_of_arrow_spacing.setRange(8, 40)
    window.spin_of_arrow_spacing.setValue(viz_defaults.arrow_spacing_px)
    window.spin_of_arrow_spacing.valueChanged.connect(window._on_of_viz_setting_changed)

    window.spin_of_arrow_scale = NoWheelDoubleSpinBox()
    window.spin_of_arrow_scale.setRange(0.1, 20.0)
    window.spin_of_arrow_scale.setDecimals(1)
    window.spin_of_arrow_scale.setSingleStep(0.5)
    window.spin_of_arrow_scale.setValue(viz_defaults.arrow_scale)
    window.spin_of_arrow_scale.valueChanged.connect(window._on_of_viz_setting_changed)

    window.lbl_of_qc = QLabel("QC: —")
    window.lbl_of_qc.setWordWrap(True)
    apply_hint_style(window.lbl_of_qc)

    window._optical_flow_metric_widgets = (
        window.spin_of_mask_percentile,
        window.combo_of_blur,
        window.spin_of_pyr_scale,
        window.spin_of_levels,
        window.spin_of_winsize,
        window.spin_of_iterations,
        window.spin_of_poly_n,
        window.spin_of_poly_sigma,
    )
    window._optical_flow_setting_widgets = (
        *window._optical_flow_metric_widgets,
        window.spin_of_arrow_spacing,
        window.spin_of_arrow_scale,
    )
    for widget in window._optical_flow_metric_widgets:
        configure_tracking_field(
            widget,
            full_column=True,
            compact_numeric=isinstance(widget, (QSpinBox, QDoubleSpinBox)),
        )
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.valueChanged.connect(window._on_optical_flow_setting_changed)
        elif isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(window._on_optical_flow_setting_changed)
    for widget in (window.spin_of_arrow_spacing, window.spin_of_arrow_scale):
        configure_tracking_field(widget, compact_numeric=True)


def build_optical_flow_overlay_section(window: MainWindow) -> QWidget:
    section = QWidget()
    layout = QVBoxLayout(section)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(SIDE_PANEL_FORM_SPACING)
    add_tracking_setting_row(
        layout,
        "Arrow Spacing (px)",
        window.spin_of_arrow_spacing,
        "Grid spacing for sampled flow arrows.",
        compact=True,
        inline_numeric=True,
    )
    add_tracking_setting_row(
        layout,
        "Arrow Scale",
        window.spin_of_arrow_scale,
        "Multiplier for arrow length relative to flow magnitude.",
        compact=True,
        inline_numeric=True,
    )
    return section


def build_optical_flow_settings_form(window: MainWindow) -> QWidget:
    rows: list[tuple[str, QWidget, str]] = [
        ("Mask Percentile", window.spin_of_mask_percentile, window.spin_of_mask_percentile.toolTip()),
        ("Gaussian Blur Kernel", window.combo_of_blur, window.combo_of_blur.toolTip()),
        ("Farnebäck pyr_scale", window.spin_of_pyr_scale, ""),
        ("Farnebäck levels", window.spin_of_levels, ""),
        ("Farnebäck winsize", window.spin_of_winsize, ""),
        ("Farnebäck iterations", window.spin_of_iterations, ""),
        ("Farnebäck poly_n", window.spin_of_poly_n, ""),
        ("Farnebäck poly_sigma", window.spin_of_poly_sigma, ""),
    ]
    section = build_inspector_fields_section(rows)
    layout = section.layout()
    assert isinstance(layout, QVBoxLayout)
    units_hint = QLabel(
        "Spatial calibration (µm/pixel) and acquisition interval (seconds/frame) "
        "are set per Sample in Sample Setup."
    )
    units_hint.setWordWrap(True)
    apply_muted_hint_style(units_hint)
    layout.addWidget(units_hint)
    return section


def build_optical_flow_settings_page(window: MainWindow) -> QWidget:
    create_optical_flow_setting_widgets(window)
    content = QWidget()
    layout = QVBoxLayout(content)
    apply_side_panel_inner_margins(layout)
    layout.setSpacing(SIDE_PANEL_FORM_SPACING)
    layout.addWidget(build_optical_flow_settings_form(window))
    layout.addSpacing(SIDE_PANEL_SECTION_SPACING)
    layout.addWidget(build_optical_flow_overlay_section(window))
    layout.addSpacing(SIDE_PANEL_SECTION_SPACING)
    layout.addWidget(window.lbl_of_qc)
    layout.addStretch(1)
    scroll = build_workbench_side_panel_scroll(content)
    page = QWidget()
    page_layout = QVBoxLayout(page)
    page_layout.setContentsMargins(0, 0, 0, 0)
    page_layout.addWidget(scroll)
    return page


def build_orientation_settings_page(window: MainWindow) -> QWidget:
    """F-actin Orientation has no additional inspector settings."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addStretch(1)
    window._orientation_settings_page = page
    return page


def build_manual_orientation_settings_page(window: MainWindow) -> QWidget:
    """Read-only Manual Filament Orientation selector and frame readout."""
    page = QWidget()
    layout = QVBoxLayout(page)
    apply_side_panel_inner_margins(layout)
    layout.setSpacing(SIDE_PANEL_LABEL_CONTROL_GAP)
    label = QLabel("Filament")
    apply_inspector_field_label_style(label)
    window.combo_manual_metric_filament = QComboBox()
    window.combo_manual_metric_filament.setObjectName("comboManualMetricFilament")
    apply_workbench_settings_combo(window.combo_manual_metric_filament)
    window.combo_manual_metric_filament.currentIndexChanged.connect(
        window._on_manual_metric_filament_changed
    )
    window.lbl_manual_metric_scope = QLabel("")
    window.lbl_manual_metric_scope.setObjectName("lblManualMetricScope")
    window.lbl_manual_metric_scope.setWordWrap(True)
    apply_inspector_field_label_style(window.lbl_manual_metric_scope)
    window.lbl_manual_metric_median = QLabel("")
    window.lbl_manual_metric_median.setObjectName("lblManualMetricMedian")
    window.lbl_manual_metric_median.setWordWrap(True)
    apply_inspector_field_label_style(window.lbl_manual_metric_median)
    window.lbl_manual_metric_count = QLabel("")
    window.lbl_manual_metric_count.setObjectName("lblManualMetricCount")
    window.lbl_manual_metric_count.setWordWrap(True)
    apply_inspector_field_label_style(window.lbl_manual_metric_count)
    window.lbl_manual_metric_reason = QLabel("")
    window.lbl_manual_metric_reason.setObjectName("lblManualMetricReason")
    window.lbl_manual_metric_reason.setWordWrap(True)
    apply_inspector_field_label_style(window.lbl_manual_metric_reason)
    layout.addWidget(label)
    layout.addWidget(window.combo_manual_metric_filament)
    layout.addWidget(window.lbl_manual_metric_scope)
    layout.addWidget(window.lbl_manual_metric_median)
    layout.addWidget(window.lbl_manual_metric_count)
    layout.addWidget(window.lbl_manual_metric_reason)
    layout.addStretch(1)
    window._manual_orientation_settings_page = page
    return page
