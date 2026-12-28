"""PyQt6 Workbench — Arabidopsis reproductive-cell F-actin tracking.

Researchers set Cell Boundary, Measurement Cutoff, and optional Nucleus, then
Run Metrics. RectROI is an internal computational crop, not a product drawing
tool.
"""

from __future__ import annotations

import json
import math
import sys
import uuid
import weakref
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from PyQt6.QtCore import QItemSelectionModel, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QSizePolicy,
    QWidget,
)

from actintrack_app.analysis_service import AnalysisReport, build_analysis_report
from actintrack_app.annotation_schema import (
    annotation_from_legacy,
    annotation_without_rect_roi,
    build_sample_annotation,
    cell_boundary_sensitivity_from_annotation,
    cell_region_from_sample_annotation,
    merge_processed_into_annotation,
    scientific_annotations_from_annotation,
)
from actintrack_app.batch_annotation import (
    annotation_is_protected,
    propagate_annotation,
    resolve_propagation_targets,
    save_propagated_annotations,
)
from actintrack_app.batch_manager import (
    batch_has_samples,
    delete_empty_batch,
    display_batch_name,
    display_sample_label,
    ensure_default_batch,
    get_batch_by_name,
    list_batches,
    parse_batch_number_from_name,
    rename_batch,
    repair_batch_registry,
    sanitize_batch_name,
    sync_registry_from_samples,
)
from actintrack_app.cell_detection import (
    CELL_BOUNDARY_SENSITIVITY_DEFAULT,
    clamp_cell_boundary_sensitivity,
    computational_crop_from_cell_region,
    detection_parameters_payload,
    prepare_cell_signal,
    suggest_conservative_cell_region,
    suggest_default_cutoff_boundary,
)
from actintrack_app.gui_menus import (
    PurgeFilteredDialog,
    refresh_recent_workspaces_menu,
    setup_application_menus,
)
from actintrack_app.gui_window_chrome import (
    apply_main_window_chrome,
    sync_sidebar_safe_area,
)
from actintrack_app.gui_layout_builders import (
    DEFAULT_SPLITTER_SIZES as _DEFAULT_SPLITTER_SIZES,
    LEFT_PANEL_MIN_WIDTH as _LEFT_PANEL_MIN_WIDTH,
    METRIC_ANALYSIS_VIEW_LABEL as _METRIC_ANALYSIS_VIEW_LABEL,
    PLAYBACK_SPEED_OPTIONS as _PLAYBACK_SPEED_OPTIONS,
    assemble_playback_controls_layout,
    build_export_name_panel,
    build_hidden_frame_controls,
    build_left_sidebar,
    build_main_workspace,
    build_optical_flow_settings_page,
    build_samples_panel,
    build_tracking_settings_page,
    configure_orient_roi_control,
    configure_tracking_field,
    create_playback_frame_label,
    create_playback_play_button,
    create_playback_slider,
    create_playback_speed_combo,
    create_playback_speed_label,
    populate_sample_results_rows,
    sanitize_main_splitter_sizes,
)
from actintrack_app.gui_styles import (
    CONTROL_ROW_SPACING,
    FORM_SECTION_SPACING,
    METRIC_STATUS_INNER_SPACING,
    METRIC_STATUS_LABEL_SPACING,
    METRIC_STATUS_PANEL_OBJECT_NAME,
    PANEL_INNER_MARGIN,
    PANEL_SECTION_SPACING,
    PLAYBACK_FRAME_LABEL_MIN_WIDTH,
    PLAYBACK_SLIDER_MIN_WIDTH,
    PLAYBACK_SPEED_COMBO_MIN_WIDTH,
    STYLE_CHECKBOX_COMPACT,
    STYLE_METRIC_STATUS_PANEL,
    apply_body_label_style,
    apply_form_group_margins,
    apply_hint_style,
    apply_muted_hint_style,
    apply_panel_inner_margins,
    apply_panel_margins,
    apply_small_secondary_style,
    configure_orient_panel_action_button,
    explorer_workspace_display_name,
    explorer_workspace_elide_width,
    tracking_result_group_title,
)
from actintrack_app.qt_spin_boxes import NoWheelDoubleSpinBox, NoWheelSpinBox
from actintrack_app.image_processing import TrackingCrop, detect_tracking_crop
from actintrack_app.metadata import (
    load_samples_csv,
    get_sample_annotation,
    load_crop_metadata,
    migrate_workspace_schema,
    remove_samples_from_metadata,
    save_sample_crop_annotation,
    sync_samples_with_disk,
    update_samples_csv,
)
from actintrack_app.metric_display import (
    render_metric_display_lines,
    render_metric_status_value,
)
from actintrack_app.purge_cleanup_dialog import pick_empty_batch_name
from actintrack_app.sample_service import (
    DATA_IMPORT_FILTER,
    create_samples_from_data_files,
    delete_sample_and_artifacts,
    format_sample_import_summary,
    get_primary_data_row,
    replace_sample_data,
    sample_has_derived_state,
)
from actintrack_app.purge_manager import (
    complete_batch_purge,
    delete_sample_from_batch,
    purge_batch_annotations,
    purge_filtered_samples,
    purge_sample_annotations_only,
    purge_sample_completely,
)
from actintrack_app.condition_group_manager import (
    condition_group_exists,
    condition_group_display_name,
    condition_group_has_samples,
    create_condition_group,
    delete_empty_condition_group,
    display_export_name_for_row,
    get_condition_group_name,
    list_condition_group_records,
    rename_condition_group,
    resolve_condition_group_id,
    row_condition_group_id,
)
from actintrack_app.explorer_sidebar import (
    ITEM_TYPE_CONDITION_GROUP,
    ITEM_TYPE_EMPTY_SAMPLE,
    ITEM_TYPE_SAMPLE,
    condition_group_tree_meta,
    empty_sample_sidebar_label,
    empty_sample_tree_meta,
    is_draggable_sample_meta,
    sample_sidebar_display_label,
    sample_tree_meta,
    tree_item_condition_group_id,
    tree_item_sample_id,
)
from actintrack_app.explorer_tree import (
    collect_condition_group_expansion_state,
    configure_condition_group_tree_item,
    default_expanded_state_for_condition_group,
    normalize_explorer_tree_selection,
    restore_selected_sample_by_id,
)
from actintrack_app.recent_workspaces import add_recent
from actintrack_app.user_preferences import get_last_import_breed, set_last_import_breed
from actintrack_app.orientation import (
    OrientationState,
    RectROI,
    apply_orientation,
    crop_rect_roi,
    oriented_frame_size,
    tracking_crop_to_rect,
)
from actintrack_app.scientific_annotations import (
    CUTOFF_SOURCE_AUTO,
    CUTOFF_SOURCE_MANUAL,
    CutoffBoundary,
    NucleusReference,
    analyzed_region_view_bounds,
    nucleus_reference_from_annotation,
    reorient_cell_region,
    reorient_cutoff_boundary,
    reorient_nucleus_reference,
    apply_scientific_domain_to_preview,
    crop_frame_to_view_bounds,
    scientific_valid_mask_for_tracking,
    valid_mask_crop_local,
)
from actintrack_app.sample_load_reads import file_identity, sample_load_read_scope
from actintrack_app.sample_preview_cache import (
    CachedSampleMedia,
    SampleMediaCache,
    source_file_identity,
)
from actintrack_app.project_manager import (
    create_project_structure,
    is_valid_project,
)
from actintrack_app.motion_index import (
    MotionIndexParams,
    TRACKING_METHOD_BRIGHTEST_LOCAL,
    TRACKING_METHOD_TEMPLATE,
    serialize_video_tracking_result,
)
from actintrack_app.optical_flow_motion_index import (
    OpticalFlowResult,
    OpticalFlowSettings,
    build_optical_flow_fingerprint,
    compute_optical_flow_motion_index,
    result_from_dict,
    result_to_dict,
)
from actintrack_app.optical_flow_overlay import (
    OpticalFlowFlowCache,
    OpticalFlowVisualizationSettings,
    build_flow_cache,
    format_optical_flow_qc,
    get_flow_arrows_for_frame,
    render_optical_flow_overlay,
    resolve_qc_status,
)
from actintrack_app.media_capabilities import (
    SampleMediaType,
    capabilities_for,
    is_product_media_path,
    media_type_from_sample_row,
)
from actintrack_app.manual_measurement_freshness import (
    evaluate_manual_measurement_freshness,
)
from actintrack_app.manual_measurement_run import (
    build_manual_measurement_freshness_inputs,
    build_manual_measurement_run_inputs,
    compute_and_persist_manual_measurements,
    evaluate_manual_measurement_setup,
)
from actintrack_app.manual_measurement_settings import (
    preserve_manual_measurement_settings,
)
from actintrack_app.manual_measurement_persistence import (
    ManualMeasurementDraftCorruptError,
    ManualMeasurementPersistenceError,
    load_manual_measurement_snapshot,
)
from actintrack_app.manual_trace_decode import VerifiedVideoFrames
from actintrack_app.metrics_compute import (
    compute_and_persist_video_structural_orientation,
    dispatch_metrics_compute,
)
from actintrack_app.structural_orientation import (
    ALGORITHM_NAME,
    ALGORITHM_VERSION,
    StructuralOrientationResult,
    StructuralOrientationSettings,
    compute_structural_orientation,
    render_structural_orientation_overlay,
)
from actintrack_app.video_metric_eligibility import evaluate_video_metric_eligibility
from actintrack_app.video_structural_orientation_display import (
    compact_sample_result_values,
    overlay_result_for_original_frame,
    outcomes_by_frame_from_snapshot,
    preview_frames_from_indexed_decode,
    source_frame_index_for_preview_slot,
    summarize_video_structural_freshness,
)
from actintrack_app.video_structural_orientation_freshness import (
    evaluate_video_structural_snapshot_freshness,
)
from actintrack_app.video_structural_orientation_persistence import (
    VideoStructuralOrientationRunInputs,
    VideoStructuralOrientationSourceIdentity,
)
from actintrack_app.preview_workflow import (
    DECODE_STATUS_COMPLETE,
    CroppedPreviewAnalysis,
    MetricAnalysisInspectionSession,
    analyze_cropped_preview,
    cropped_preview_analysis_from_draft,
    cropped_preview_analysis_from_frames,
    cropped_preview_analysis_from_orientation_image,
    cropped_preview_analysis_from_video_structural_snapshot,
    draw_metric_analysis_guides,
    is_supported_video_path,
    load_cropped_frame_from_image,
    load_cropped_frames_from_video,
    read_indexed_cropped_frames_from_video,
    render_cropped_tracking_frame,
)
from actintrack_app.roi_workflow import (
    RoiValidationResult,
    is_wip_sample_path,
    list_output_paths_for_export,
    process_batch_approved_rois,
    process_sample_roi,
    validate_roi_for_sample,
)
from actintrack_app.utils import (
    CROP_METADATA_JSON,
    METADATA_DIR,
    RAW_DIR,
    SAMPLES_CSV,
    STATUS_IMPORTED,
    STATUS_MOTION_INDEX_FAILED,
    STATUS_MOTION_INDEX_GENERATED,
    STATUS_PROCESSED,
    STATUS_RAW_IMPORTED,
    STATUS_ROI_APPROVED,
    STATUS_ROI_MARKED,
    STATUS_ROI_PROPAGATED,
    STATUS_UNANNOTATED,
    SCOPE_SELECTED,
)
from actintrack_app.video_processing import MediaLoadError, load_image, load_media_frame
from actintrack_app import gui_dialogs
from actintrack_app.file_importer import set_custom_export_name
from actintrack_app.gui_result_loaders import (
    load_latest_optical_flow_result_view,
    load_latest_structural_orientation_result,
    load_latest_structural_orientation_result_view,
    load_latest_tracking_result_view,
)
from actintrack_app.gui_result_views import (
    OpticalFlowResultView,
    SampleTrackingResultView,
    StructuralOrientationResultView,
    format_tracking_result_panel_lines,
)
from actintrack_app.debug_log import breadcrumb
from actintrack_app.timing_provenance import (
    MISSING_VIDEO_TIMING_MESSAGE,
    TimingMetadata,
    probe_video_playback_fps,
    require_calibrated_timing,
    timing_from_annotation,
    timing_from_result_payload,
)
from actintrack_app.manual_metric_analysis import (
    ALL_FILAMENTS_ID,
    INSPECTION_MODE_MANUAL_ORIENTATION,
    cropped_preview_from_manual_cache,
    frame_view_for_selection,
    load_manual_metric_inspection_cache,
    manual_metric_scope_label,
    preview_slot_for_source_index,
)
from actintrack_app.manual_metric_analysis_render import render_manual_metric_overlay
from actintrack_app.metric_analysis_ui import (
    NUCLEUS_ALIGNMENT_REVIEW_HINT,
    cached_analysis_matches_draft_run,
    draft_analysis_run_id,
    empty_state_message_for_mode,
)
from actintrack_app.sample_result_state import (
    classify_metric_state,
    draft_results_are_measurable,
    inspection_is_blocked_by_staleness,
    invalidation_for_scientific_edit,
    sample_is_stale,
    scientific_state_key_from_annotation,
    set_sample_stale,
)
from actintrack_app.scientific_calibration import (
    CALIBRATION_SOURCE_PROTOCOL_DEFAULT,
    CALIBRATION_SOURCE_RESEARCHER_ENTERED,
    InvalidScientificCalibration,
    SampleScientificCalibration,
    calibration_from_annotation,
    calibration_state_key_from_annotation,
    format_calibration_number,
    legacy_default_calibration,
    merge_calibration_into_annotation,
    parse_calibration_number,
)
from actintrack_app.workflow_state import (
    WorkbenchLiveInputs,
    build_manual_sample_result_rows,
    build_sample_result_rows,
    format_delete_samples_confirmation,
    nucleus_requires_alignment_review,
    snapshot_from_live_inputs,
)
from actintrack_app.__version__ import __version__
from actintrack_app.paths import (
    app_root,
    default_source_root,
    default_workspace_root,
    icon_path,
    resource_path,
    resource_root,
)


APP_ROOT = app_root()
RESOURCE_ROOT = resource_root()
DEFAULT_SOURCE_ROOT = default_source_root()


def _manual_filament_swatch(color: str) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(str(color or "#4fc3f7")))
    return QIcon(pixmap)


def _app_qicon() -> Optional[QIcon]:
    """Bundled app icon as a QIcon, or None if no runtime icon is available."""
    path = icon_path()
    if path is not None and path.is_file():
        return QIcon(str(path))
    return None
AUTO_APPLY_ROI_CONFIDENCE = 0.15


def _py_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Read a Python instance attribute without requiring QObject.__init__.

    ``MainWindow.__new__`` unit tests never call Qt construction. ``getattr``
    on those objects can raise RuntimeError; ``object.__getattribute__`` does
    not.
    """
    try:
        return object.__getattribute__(obj, name)
    except AttributeError:
        return default
DRAFT_TRACKING_DIR = "draft_tracking"
_PLAYBACK_SPEED_MULTIPLIERS = {
    "0.25×": 0.25,
    "0.5×": 0.5,
    "1×": 1.0,
    "1.5×": 1.5,
    "2×": 2.0,
}
_PLAYBACK_BASE_FPS = 5.0

_ADVANCED_SAMPLE_STATUSES = frozenset(
    {
        STATUS_PROCESSED,
        STATUS_MOTION_INDEX_GENERATED,
        STATUS_MOTION_INDEX_FAILED,
    }
)
_ROI_STATUS_UPGRADE_FROM = frozenset(
    {
        STATUS_RAW_IMPORTED,
        STATUS_IMPORTED,
        STATUS_UNANNOTATED,
    }
)


STATUS_COLORS = {
    STATUS_IMPORTED: QColor("#bbbbbb"),
    STATUS_RAW_IMPORTED: QColor("#bbbbbb"),
    STATUS_UNANNOTATED: QColor("#aaaaaa"),
    "cutoff_marked": QColor("#c9b84c"),
    STATUS_ROI_MARKED: QColor("#6aa8ff"),
    STATUS_ROI_PROPAGATED: QColor("#ff9944"),
    STATUS_ROI_APPROVED: QColor("#66dd88"),
    STATUS_PROCESSED: QColor("#3ddc84"),
    STATUS_MOTION_INDEX_GENERATED: QColor("#2ec4b6"),
    STATUS_MOTION_INDEX_FAILED: QColor("#e07070"),
    "missing_file": QColor("#cc6666"),
}


_METRIC_PREVIEW_REUSE_MAX_BYTES = 64 * 1024 * 1024


def format_missing_roi_tooltip_for_samples(display_names: list[str]) -> str:
    """User-facing tooltip when selected Samples lack saved ROI/Region."""
    names = [str(name).strip() for name in display_names if str(name).strip()]
    if not names:
        return "Selected samples are missing ROIs."
    if len(names) == 1:
        return f"{names[0]} is missing an ROI."
    max_shown = 3
    if len(names) <= max_shown:
        return f"{', '.join(names)} are missing ROIs."
    shown = ", ".join(names[:max_shown])
    extra = len(names) - max_shown
    return f"{shown}, and {extra} more samples are missing ROIs."


def format_missing_roi_menu_note_for_samples(display_names: list[str]) -> str:
    """Indented context-menu note when Run Metrics is blocked by missing ROIs."""
    indent = "    "
    names = [str(name).strip() for name in display_names if str(name).strip()]
    if not names:
        return f"{indent}Missing ROI: selected samples"
    if len(names) == 1:
        return f"{indent}Missing ROI: {names[0]}"
    max_shown = 3
    if len(names) <= max_shown:
        return f"{indent}Missing ROIs: {', '.join(names)}"
    shown = ", ".join(names[:max_shown])
    extra = len(names) - max_shown
    return f"{indent}Missing ROIs: {shown}, and {extra} more"


class PropagateDialog(QDialog):
    def __init__(self, parent: QWidget, group: str, batch_name: str):
        super().__init__(parent)
        self.setWindowTitle("Propagate ROI")
        layout = QFormLayout(self)
        num = parse_batch_number_from_name(batch_name) or 1
        sample_label = display_sample_label(num, batch_name)
        help_lbl = QLabel(
            "By default, ROI changes apply only to the current sample, "
            "not to other samples in the condition group."
        )
        help_lbl.setWordWrap(True)
        layout.addRow(help_lbl)
        self.combo_scope = QComboBox()
        self.combo_scope.addItems(
            [
                f"Same sample ({sample_label})",
                f"Unprocessed samples in {sample_label}",
                f"All samples in condition group {group}",
                "Currently selected samples in Explorer",
            ]
        )
        self.combo_scaling = QComboBox()
        self.combo_scaling.addItem(
            "Scale proportionally to frame size",
            "proportional_scaled",
        )
        self.combo_scaling.addItem(
            "Use same pixel coordinates",
            "same_coordinates",
        )
        self.chk_overwrite = QCheckBox(
            "Overwrite existing ROIs (approved and processed samples still "
            "require confirmation)"
        )
        layout.addRow("Propagation scope:", self.combo_scope)
        layout.addRow("ROI scaling:", self.combo_scaling)
        layout.addRow(self.chk_overwrite)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def scope_key(self) -> str:
        from actintrack_app.utils import (
            SCOPE_ALL_IN_GROUP,
            SCOPE_SAME_BATCH,
            SCOPE_UNPROCESSED_IN_BATCH,
        )

        text = self.combo_scope.currentText()
        if text.startswith("Same sample"):
            return SCOPE_SAME_BATCH
        if text.startswith("Unprocessed"):
            return SCOPE_UNPROCESSED_IN_BATCH
        if text.startswith("All samples in condition group"):
            return SCOPE_ALL_IN_GROUP
        return SCOPE_SELECTED

    def scaling_method(self) -> str:
        data = self.combo_scaling.currentData()
        if data is not None:
            return str(data)
        return self.combo_scaling.currentText()

    def overwrite(self) -> bool:
        return self.chk_overwrite.isChecked()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        apply_main_window_chrome(self)
        self._safe_area_connected = False
        # An empty window title keeps the native title bar from drawing a
        # second header over the expanded client area.
        self.setWindowTitle("")
        self.setAccessibleName("ActinTrackCV")
        self.resize(1280, 720)
        self.setMinimumSize(960, 600)

        _icon = _app_qicon()
        if _icon is not None:
            self.setWindowIcon(_icon)

        self._project_root: Optional[Path] = None
        self._current_sample: Optional[dict] = None
        self._current_sample_id: Optional[str] = None
        self._base_frame: Optional[np.ndarray] = None
        self._frame_index = 0
        self._total_frames = 1
        self._reference_frame_index = 0
        self._orientation = OrientationState()
        self._nucleus_reference = None
        self._cutoff_boundary = None
        self._cutoff_intentionally_cleared = False
        self._cell_region = None
        self._scientific_placement_mode: Optional[str] = None
        self._timing: TimingMetadata | None = None
        self._timing_ui_syncing = False
        self._scientific_calibration: SampleScientificCalibration = (
            legacy_default_calibration()
        )
        self._scientific_calibration_by_sample: dict[str, SampleScientificCalibration] = {}
        self._crop_confirmed = False
        self._cell_boundary_sensitivity = CELL_BOUNDARY_SENSITIVITY_DEFAULT
        self._cell_boundary_slider_timer: QTimer | None = None
        self._cell_boundary_preview_pending = False
        self._prepared_cell_signal = None
        self._prepared_cell_signal_token = None
        self._decoded_media_cache = SampleMediaCache(max_entries=2)
        self._oriented_frame_cache = None
        self._oriented_frame_cache_key = None
        self._workspace_root = default_workspace_root()
        self._default_source_root = (
            DEFAULT_SOURCE_ROOT if DEFAULT_SOURCE_ROOT.exists() else self._workspace_root
        )
        self._last_import_dir = self._default_source_root
        self._last_import_breed: Optional[str] = None
        self._roi_user_adjusted = False
        self._loaded_annotation_source = "manual"
        self._loaded_sample_notes = ""
        self._preview_mode = "full"
        self._preview_playing = False
        self._preview_frame_index = 0
        self._cropped_preview: Optional[CroppedPreviewAnalysis] = None
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._on_preview_timer_tick)
        self._roi_autosave_pending = False
        self._tracking_results_by_sample: dict[str, CroppedPreviewAnalysis] = {}
        self._tracking_result_stale_by_sample: dict[str, bool] = {}
        self._cropped_metric_mode = "template"
        self._metric_analysis_view_active = False
        self._metric_analysis_session: MetricAnalysisInspectionSession | None = None
        self._metric_analysis_block_message: str | None = None
        self._nucleus_cutoff_alignment_review = False
        self._optical_flow_results_by_sample: dict[str, OpticalFlowResult] = {}
        self._optical_flow_stale_by_sample: dict[str, bool] = {}
        self._image_result_stale_by_sample: dict[str, bool] = {}
        self._of_flow_caches: dict[str, OpticalFlowFlowCache] = {}
        # Per-Sample explicit metric compute state (decoupled from the live canvas).
        self._metrics_inflight: set[str] = set()
        self._metric_error_by_sample: dict[str, bool] = {}
        self._metric_method_errors_by_sample: dict[str, dict[str, str]] = {}
        self._measurement_inspectors: list = []

        self._splitter_sizes_before_analysis: list[int] | None = None
        self._explorer_group_expansion_by_id: dict[str, bool] = {}
        self._normalizing_explorer_selection = False
        self._build_ui()
        if self.__dict__.get("_analysis_view") is not None:
            self._analysis_view.show_all_measurements_requested.connect(
                self._on_show_all_measurements
            )
            self._analysis_view.manual_filament_orientation_requested.connect(
                self._on_manual_filament_orientation_for_sample
            )
        self._set_tracking_settings_editable(False)
        setup_application_menus(self)
        self._load_project(self._workspace_root, "Workspace project loaded")
        self._ensure_main_splitter_layout()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._connect_safe_area_insets()
        sync_sidebar_safe_area(self)

    def closeEvent(self, event) -> None:  # noqa: N802
        """Close modeless inspectors, then defer to QMainWindow shutdown."""
        self._close_measurement_inspectors()
        super().closeEvent(event)

    def _connect_safe_area_insets(self) -> None:
        if self._safe_area_connected:
            return
        handle = self.windowHandle()
        if handle is None:
            return
        handle.safeAreaMarginsChanged.connect(self._on_safe_area_margins_changed)
        self._safe_area_connected = True

    def _on_safe_area_margins_changed(self, _margins=None) -> None:
        sync_sidebar_safe_area(self)

    def _build_ui(self) -> None:
        build_main_workspace(self)

    def _build_left_sidebar(self) -> QWidget:
        return build_left_sidebar(self)

    def _build_samples_panel(self) -> QWidget:
        return build_samples_panel(self)

    def _build_hidden_frame_controls(self) -> QWidget:
        return build_hidden_frame_controls(self)

    def _build_export_name_panel(self) -> QWidget:
        return build_export_name_panel(self)

    @staticmethod
    def _configure_orient_roi_control(widget: QWidget) -> None:
        configure_orient_roi_control(widget)

    @staticmethod
    def _configure_tracking_field(widget: QWidget, *, full_column: bool = False) -> None:
        configure_tracking_field(widget, full_column=full_column)

    def _create_tracking_setting_widgets(self) -> None:
        from actintrack_app.gui_layout_builders import create_tracking_setting_widgets

        create_tracking_setting_widgets(self)

    @staticmethod
    def _add_tracking_setting_row(
        layout: QVBoxLayout,
        label_text: str,
        widget: QWidget,
        tooltip: str,
    ) -> None:
        from actintrack_app.gui_layout_builders import add_tracking_setting_row

        add_tracking_setting_row(layout, label_text, widget, tooltip)

    def _build_tracking_settings_form(self) -> QWidget:
        from actintrack_app.gui_layout_builders import build_tracking_settings_form

        return build_tracking_settings_form(self)

    def _build_tracking_settings_page(self) -> QWidget:
        return build_tracking_settings_page(self)

    def _create_optical_flow_setting_widgets(self) -> None:
        from actintrack_app.gui_layout_builders import create_optical_flow_setting_widgets

        create_optical_flow_setting_widgets(self)

    def _build_optical_flow_overlay_section(self) -> QWidget:
        from actintrack_app.gui_layout_builders import build_optical_flow_overlay_section

        return build_optical_flow_overlay_section(self)

    def _build_optical_flow_settings_form(self) -> QWidget:
        from actintrack_app.gui_layout_builders import build_optical_flow_settings_form

        return build_optical_flow_settings_form(self)

    def _build_optical_flow_settings_page(self) -> QWidget:
        return build_optical_flow_settings_page(self)

    @staticmethod
    def _tool_button(text: str, tooltip: str, slot) -> QPushButton:
        from actintrack_app.gui_styles import apply_workbench_action_button

        btn = QPushButton(text)
        btn.setToolTip(tooltip)
        btn.clicked.connect(slot)
        apply_workbench_action_button(btn)
        return btn

    @staticmethod
    def _hide_widgets(widgets: tuple[QWidget, ...]) -> None:
        for widget in widgets:
            widget.hide()

    def _create_playback_play_button(self, *, tooltip: str) -> QPushButton:
        return create_playback_play_button(self, tooltip=tooltip)

    @staticmethod
    def _create_playback_frame_label(text: str) -> QLabel:
        return create_playback_frame_label(text)

    @staticmethod
    def _create_playback_slider(*, value_changed) -> QSlider:
        return create_playback_slider(value_changed=value_changed)

    @staticmethod
    def _create_playback_speed_label() -> QLabel:
        return create_playback_speed_label()

    def _create_playback_speed_combo(self, *, value_changed) -> QComboBox:
        return create_playback_speed_combo(self, value_changed=value_changed)

    @staticmethod
    def _assemble_playback_controls_layout(
        *,
        play_button: QPushButton,
        frame_label: QLabel,
        frame_slider: QSlider,
        speed_label: QLabel,
        speed_combo: QComboBox,
        speed_row_before_stretch: tuple[QWidget, ...] = (),
        speed_row_after_stretch: tuple[QWidget, ...] = (),
    ) -> QVBoxLayout:
        return assemble_playback_controls_layout(
            play_button=play_button,
            frame_label=frame_label,
            frame_slider=frame_slider,
            speed_label=speed_label,
            speed_combo=speed_combo,
            speed_row_before_stretch=speed_row_before_stretch,
            speed_row_after_stretch=speed_row_after_stretch,
        )

    def _require_project_root(self) -> Path | None:
        root = self._project_root
        if isinstance(root, Path):
            return root
        if root is not None:
            return None
        gui_dialogs.warning(
            self,
            "Workspace Required",
            "Open or create a workspace first.",
        )
        return None

    _SELECT_SAMPLE_HINT = "Select a sample to preview."

    def _set_preview_mode_banner(self, text: str | None) -> None:
        if text:
            self.lbl_preview_mode.setText(text)
        else:
            self.lbl_preview_mode.clear()

    def reset_preview_state(
        self,
        *,
        clear_image: bool = True,
        placeholder: Optional[str] = None,
        reset_roi_controls: bool = True,
    ) -> None:
        """Stop playback and clear cropped/tracking preview when context changes."""
        self._preview_pause()
        self._set_metric_mode_widgets_visible(False)
        if self._current_sample_id:
            self._clear_of_flow_cache(self._current_sample_id)
        self._preview_frame_index = 0
        self._cropped_preview = None
        self.__dict__["_metric_analysis_session"] = None
        self.__dict__["_metric_analysis_orientation"] = None
        self._preview_playing = False
        self.canvas.set_interactive(True)
        self._set_preview_controls_visible(False)
        if reset_roi_controls:
            self._set_tracking_settings_editable(False)
            self._show_roi_controls_view()
        if clear_image:
            self._base_frame = None
            self._total_frames = 1
            self._frame_index = 0
            self._reference_frame_index = 0
            self.canvas.clear_preview()
            self.lbl_frame_info.setText("—")
            self.slider_frame.setMaximum(0)
            self.spin_frame.setMaximum(0)
            self.slider_frame.setValue(0)
            self.spin_frame.setValue(0)
            self._reset_sample_frame_ui()
            self._preview_mode = "no_sample"
        else:
            self._preview_mode = "full"
        if placeholder is not None:
            self._set_preview_mode_banner(placeholder)
        elif clear_image and self._current_sample is None:
            self._set_preview_mode_banner(self._SELECT_SAMPLE_HINT)
        else:
            self._set_preview_mode_banner(None)
        if self._current_sample_id is None:
            self.update_tracking_result_panel()
        self._update_metric_analysis_button_visibility()
        self._refresh_roi_preview_panel()

    def _set_roi_preview_panel_visible(self, visible: bool) -> None:
        if hasattr(self, "_adjacent_panel_stack"):
            if visible:
                self._adjacent_panel_stack.setCurrentIndex(0)
            elif self._metric_analysis_view_active or self._preview_mode == "cropped_tracking":
                self._adjacent_panel_stack.setCurrentIndex(1)
            return
        if hasattr(self, "_roi_preview_host"):
            self._roi_preview_host.setVisible(visible)

    def _set_roi_preview_placeholder(self, message: str) -> None:
        if not hasattr(self, "lbl_roi_preview_empty"):
            return
        self.lbl_roi_preview_empty.setText(message)
        self.lbl_roi_preview_empty.show()
        if hasattr(self, "roi_preview_canvas"):
            self.roi_preview_canvas.hide()
            self.roi_preview_canvas.clear_preview()

    def _refresh_roi_preview_panel(self) -> None:
        if not hasattr(self, "roi_preview_canvas"):
            return
        if hasattr(self, "roi_preview_canvas"):
            self.roi_preview_canvas.hide()
        if hasattr(self, "lbl_roi_preview_empty"):
            self.lbl_roi_preview_empty.hide()
        if self._metric_analysis_view_active or self._preview_mode == "cropped_tracking":
            self._set_roi_preview_panel_visible(False)
            return
        self._set_roi_preview_panel_visible(True)

    def _show_tracking_settings_view(self) -> None:
        self._right_stack.setCurrentIndex(0)
        if hasattr(self, "_adjacent_panel_stack"):
            self._adjacent_panel_stack.setCurrentIndex(1)

    def _show_optical_flow_settings_view(self) -> None:
        self._right_stack.setCurrentIndex(1)
        if hasattr(self, "_adjacent_panel_stack"):
            self._adjacent_panel_stack.setCurrentIndex(1)

    def _show_orientation_settings_view(self) -> None:
        if hasattr(self, "_right_stack"):
            self._right_stack.setCurrentIndex(2)
        if hasattr(self, "_adjacent_panel_stack"):
            self._adjacent_panel_stack.setCurrentIndex(1)

    def _show_cropped_metric_settings_view(self) -> None:
        mode = str(self.__dict__.get("_cropped_metric_mode") or "template")
        if mode == "optical_flow":
            self._show_optical_flow_settings_view()
        elif mode == "orientation":
            self._show_orientation_settings_view()
        elif mode == INSPECTION_MODE_MANUAL_ORIENTATION:
            self._show_manual_orientation_settings_view()
        else:
            self._show_tracking_settings_view()
        self._sync_metric_settings_for_media()

    def _show_manual_orientation_settings_view(self) -> None:
        if hasattr(self, "_right_stack"):
            self._right_stack.setCurrentIndex(3)
        if hasattr(self, "_adjacent_panel_stack"):
            self._adjacent_panel_stack.setCurrentIndex(1)

    def _set_metric_mode_widgets_visible(self, visible: bool) -> None:
        if hasattr(self, "_workbench_action_mode_slot"):
            from actintrack_app.gui_layout_builders import (
                WORKBENCH_ACTION_MODE_FULL,
                WORKBENCH_ACTION_MODE_METRIC,
            )

            self._workbench_action_mode_slot.setCurrentIndex(
                WORKBENCH_ACTION_MODE_METRIC if visible else WORKBENCH_ACTION_MODE_FULL
            )
            return
        for widget in getattr(self, "_metric_mode_widgets", ()):
            widget.setVisible(visible)

    def _sync_workbench_action_mode_slot(self) -> None:
        if not hasattr(self, "_workbench_action_mode_slot"):
            return
        has_sample = (
            self._current_sample_id is not None and self._base_frame is not None
        )
        if not has_sample:
            return
        self._set_metric_mode_widgets_visible(self._metric_analysis_view_active)

    def _sync_metric_mode_combo(self) -> None:
        idx = self.combo_metric_mode.findData(self._cropped_metric_mode)
        if idx >= 0:
            self.combo_metric_mode.blockSignals(True)
            self.combo_metric_mode.setCurrentIndex(idx)
            self.combo_metric_mode.blockSignals(False)

    def _on_cropped_metric_mode_changed(self, _index: int) -> None:
        with self._metric_transition():
            mode = self.combo_metric_mode.currentData()
            if mode not in (
                "template",
                "optical_flow",
                "orientation",
                INSPECTION_MODE_MANUAL_ORIENTATION,
            ):
                return
            self._cropped_metric_mode = str(mode)
            if self._preview_mode == "cropped_tracking":
                self._show_cropped_metric_settings_view()
                self._update_optical_flow_qc_readout()
                sid = str(self.__dict__.get("_current_sample_id") or "")
                if sid:
                    self._rebind_metric_preview_for_mode(sid)
                    return
                self._show_cropped_preview_frame(self._preview_frame_index)

    def _show_roi_controls_view(self) -> None:
        if hasattr(self, "_adjacent_panel_stack"):
            self._adjacent_panel_stack.setCurrentIndex(0)

    def _set_left_explorer_visible(self, visible: bool) -> None:
        """Show or hide the workspace tree (e.g. while Analysis is active)."""
        if not hasattr(self, "_left_sidebar"):
            return
        if visible:
            self._left_sidebar.show()
            restored = self._splitter_sizes_before_analysis
            self._splitter_sizes_before_analysis = None
            self._ensure_main_splitter_layout(
                preferred_sizes=restored,
                force_defaults=restored is None,
            )
            return
        if self._left_sidebar.isVisible():
            self._splitter_sizes_before_analysis = self._main_splitter.sizes()
        self._left_sidebar.hide()

    def _ensure_main_splitter_layout(
        self,
        *,
        preferred_sizes: list[int] | tuple[int, ...] | None = None,
        force_defaults: bool = False,
    ) -> None:
        """Keep Explorer|Preview panes usable after show / Analysis restore.

        Near-zero restored widths are rejected; valid researcher resize is kept.
        """
        if not hasattr(self, "_main_splitter") or not hasattr(self, "_left_sidebar"):
            return
        if not self._left_sidebar.isVisible():
            return
        splitter = self._main_splitter
        total = int(splitter.width()) if splitter.width() > 0 else None
        if force_defaults and preferred_sizes is None:
            sizes = sanitize_main_splitter_sizes(
                _DEFAULT_SPLITTER_SIZES,
                total_width=total,
                explorer_min=_LEFT_PANEL_MIN_WIDTH,
            )
        else:
            current = preferred_sizes if preferred_sizes is not None else splitter.sizes()
            sizes = sanitize_main_splitter_sizes(
                current,
                total_width=total,
                explorer_min=_LEFT_PANEL_MIN_WIDTH,
            )
        if list(splitter.sizes()[:2]) != sizes:
            splitter.setSizes(sizes)
        # Hard floor matching the sidebar contract (also covers Fusion/QSS quirks).
        if self._left_sidebar.minimumWidth() < _LEFT_PANEL_MIN_WIDTH:
            self._left_sidebar.setMinimumWidth(_LEFT_PANEL_MIN_WIDTH)

    def _add_explorer_refresh_action(self, menu: QMenu) -> None:
        menu.addSeparator()
        refresh = menu.addAction(
            "Refresh Explorer",
            self._on_refresh_explorer,
        )
        refresh.setEnabled(self._project_root is not None)

    def _on_refresh_explorer(self) -> None:
        if self._require_project_root() is None:
            return
        self._refresh_sample_list()

    def _on_explorer_sample_dropped(
        self, sample_id: str, target_condition_group_id: str
    ) -> None:
        if self._project_root is None:
            return
        if sample_id in self._metrics_inflight:
            QMessageBox.warning(
                self,
                "Move Sample",
                "Wait for metric analysis to finish before moving this Sample.",
            )
            return
        from actintrack_app.sample_transfer import (
            SampleMoveError,
            move_sample_to_condition_group,
        )

        try:
            result = move_sample_to_condition_group(
                self._project_root,
                sample_id,
                target_condition_group_id,
            )
        except SampleMoveError as exc:
            QMessageBox.critical(self, "Move Sample", str(exc))
            return
        except OSError as exc:
            QMessageBox.critical(
                self,
                "Move Sample",
                f"Could not move Sample folders on disk:\n{exc}",
            )
            return

        if not result.moved:
            return

        was_selected = str(self._current_sample_id or "") == sample_id
        self._refresh_sample_list()
        item = restore_selected_sample_by_id(self.tree_samples, sample_id)
        if item is None and was_selected:
            self._set_active_sample(None)
            self.reset_preview_state(
                clear_image=True,
                placeholder=self._SELECT_SAMPLE_HINT,
            )

        target_name = get_condition_group_name(
            self._project_root, result.target_condition_group_id
        )

    def _on_explorer_sample_reordered(
        self,
        sample_id: str,
        condition_group_id: str,
        before_sample_id: str,
    ) -> None:
        """Persist same-group Explorer order without renaming files."""
        if self._project_root is None:
            return
        sid = str(sample_id or "").strip()
        gid = str(condition_group_id or "").strip()
        if not sid or not gid:
            return
        from actintrack_app.batch_manager import reorder_samples_in_condition_group

        project_ids = self._sample_ids_for_condition_group_from_project(gid)
        ordered = self._order_sample_ids_for_condition_group(gid, project_ids)
        if sid not in ordered:
            ordered = list(ordered) + [sid]
        new_order = [s for s in ordered if s != sid]
        before = str(before_sample_id or "").strip()
        if before and before in new_order:
            new_order.insert(new_order.index(before), sid)
        else:
            new_order.append(sid)
        applied = reorder_samples_in_condition_group(
            self._project_root, gid, new_order
        )
        if not applied:
            return
        self._refresh_sample_list()
        restore_selected_sample_by_id(self.tree_samples, sid)

    def _on_return_to_samples(self) -> None:
        if self._center_stack.currentIndex() == 1:
            self._center_stack.setCurrentIndex(0)
        self._set_left_explorer_visible(True)

    def show_analysis_view(self) -> None:
        if self._preview_mode == "cropped_tracking":
            self._exit_cropped_preview_mode()
        self._set_left_explorer_visible(False)
        self._center_stack.setCurrentIndex(1)
        self.refresh_analysis_view()

    def refresh_analysis_view(self) -> None:
        if self._project_root is None:
            self._analysis_view.refresh(
                AnalysisReport([], [], [], "Open or create a workspace first.")
            )
            return
        try:
            report = build_analysis_report(self._project_root)
        except Exception as exc:
            self._analysis_view.refresh(
                AnalysisReport([], [], [], f"Could not load analysis data:\n{exc}")
            )
            return
        self._analysis_view.refresh(report)

    def _on_show_all_measurements(
        self,
        sample_id: str,
        condition_group: str,
        sample_label: str,
        metric_id,
    ) -> None:
        if self._project_root is None:
            return
        from actintrack_app.measurement_inspector_window import (
            MeasurementInspectorWindow,
        )
        from actintrack_app.measurement_series import load_metric_measurement_series
        from actintrack_app.media_capabilities import MetricId as _MetricId

        if not isinstance(metric_id, _MetricId):
            try:
                metric_id = _MetricId(str(metric_id))
            except ValueError:
                return
        sample_row = None
        try:
            sample_row = self._sample_row_for_id(str(sample_id))
        except Exception:
            sample_row = None
        series = load_metric_measurement_series(
            self._project_root,
            str(sample_id),
            metric_id,
            sample_label=str(sample_label or ""),
            condition_group=str(condition_group or ""),
            sample_row=sample_row,
        )
        if not series.available:
            gui_dialogs.information(
                self,
                "Show All Measurements",
                series.unavailable_reason or "No contributing measurements available.",
            )
            return
        window = MeasurementInspectorWindow(series, parent=self)
        self._measurement_inspectors.append(window)

        def _forget(*_args: object) -> None:
            inspectors = self.__dict__.get("_measurement_inspectors") or []
            self.__dict__["_measurement_inspectors"] = [
                w for w in inspectors if w is not window
            ]

        window.destroyed.connect(_forget)
        window.show()
        window.raise_()
        window.activateWindow()

    def _on_manual_filament_orientation(self) -> None:
        sample_id = str(self.__dict__.get("_current_sample_id") or "")
        label = ""
        sample = self.__dict__.get("_current_sample")
        if isinstance(sample, dict):
            label = str(sample.get("display_name") or sample.get("batch_name") or "")
        self._on_manual_filament_orientation_for_sample(sample_id, label)

    def _on_manual_filament_orientation_for_sample(
        self,
        sample_id: str,
        sample_label: str = "",
    ) -> None:
        if self._project_root is None:
            gui_dialogs.information(
                self,
                "Manual Filament Orientation",
                "Open or create a workspace first.",
            )
            return
        sid = str(sample_id or "").strip()
        if not sid:
            gui_dialogs.information(
                self,
                "Manual Filament Orientation",
                "Select a sample first.",
            )
            return
        if self._sample_media_type_for_id(sid) not in {
            SampleMediaType.VIDEO,
            SampleMediaType.IMAGE,
        }:
            gui_dialogs.information(
                self,
                "Manual Filament Orientation",
                "Manual Filament Orientation is available for video and image samples.",
            )
            return
        from actintrack_app.manual_filament_orientation_window import (
            ManualFilamentOrientationWindow,
        )

        window = ManualFilamentOrientationWindow(
            self._project_root,
            sid,
            media_path=self._sample_media_path(sid),
            sample_label=str(sample_label or sid),
            nucleus_pending_review=self._sample_nucleus_pending_review(sid),
            parent=self,
        )
        self._measurement_inspectors.append(window)
        owner_ref = weakref.ref(self)

        def _forget(*_args: object, inspector=window, owner_ref=owner_ref) -> None:
            owner = owner_ref()
            if owner is None:
                return
            owner._forget_measurement_inspector(inspector)

        window.destroyed.connect(_forget)
        window.show()
        window.raise_()
        window.activateWindow()

    def _forget_measurement_inspector(self, window: object) -> None:
        inspectors = self.__dict__.get("_measurement_inspectors") or []
        self.__dict__["_measurement_inspectors"] = [
            item for item in inspectors if item is not window
        ]

    def _close_measurement_inspectors(self) -> None:
        inspectors = list(self.__dict__.get("_measurement_inspectors") or [])
        self.__dict__["_measurement_inspectors"] = []
        for window in inspectors:
            try:
                window.close()
            except RuntimeError:
                pass

    def _refresh_analysis_if_visible(self) -> None:
        if self._center_stack.currentIndex() == 1:
            self.refresh_analysis_view()
        if bool(self.__dict__.get("_metric_analysis_view_active")):
            sid = self.__dict__.get("_current_sample_id")
            if not sid:
                return
            snap = self._workflow_snapshot_for_current()
            if snap.metric_analysis_allowed:
                self._reload_metric_analysis_view_for_current_sample()
            elif snap.metrics_stale:
                self._show_metric_analysis_placeholder(
                    "Results are outdated — run Metrics again",
                    sticky=True,
                )

    def _set_tracking_settings_editable(self, editable: bool) -> None:
        widgets = getattr(self, "_tracking_setting_widgets", ())
        for widget in widgets:
            widget.setEnabled(editable)
        of_widgets = getattr(self, "_optical_flow_setting_widgets", ())
        for widget in of_widgets:
            widget.setEnabled(editable)

    def _sample_display_title(self, sample: Optional[dict[str, Any]] = None) -> str:
        sample = sample or self._current_sample
        if not sample:
            return ""
        group_id = str(
            sample.get("condition_group_id") or sample.get("group", "")
        ).strip()
        sample_label = sample_sidebar_display_label(sample)
        if group_id:
            display = ""
            if self._project_root is not None:
                display = condition_group_display_name(self._project_root, sample)
            return f"{display or group_id} / {sample_label}"
        return sample_label

    def _tracking_result_group_title(self, sample_id: Optional[str] = None) -> str:
        if sample_id is None:
            return tracking_result_group_title()
        sample = self._sample_row_for_id(sample_id) or self._current_sample
        display = self._sample_display_title(sample)
        if not display:
            display = sample_id
        return tracking_result_group_title(display)

    def _update_metric_analysis_button_visibility(self) -> None:
        has_sample = (
            self._current_sample_id is not None and self._base_frame is not None
        )
        if hasattr(self, "_inspector_actions"):
            self._inspector_actions.setVisible(has_sample)
        self._sync_workbench_action_mode_slot()
        if hasattr(self, "btn_run_metrics"):
            self.btn_run_metrics.setVisible(has_sample)
        if hasattr(self, "_metric_status_host"):
            self._metric_status_host.setVisible(has_sample)
        if hasattr(self, "lbl_metric_status_caption"):
            self.lbl_metric_status_caption.setVisible(has_sample)
        if hasattr(self, "lbl_metric_status"):
            self.lbl_metric_status.setVisible(has_sample)
        if hasattr(self, "lbl_last_analyzed"):
            self.lbl_last_analyzed.setVisible(has_sample)
        self._update_metric_freshness_label()
        self._update_playback_controls_state()

    def _set_sample_playback_visible(self, visible: bool) -> None:
        for widget in getattr(self, "_sample_playback_widgets", ()):
            widget.setVisible(visible)

    def _playback_loop_enabled(self) -> bool:
        return bool(
            hasattr(self, "chk_playback_loop") and self.chk_playback_loop.isChecked()
        )

    def _sync_playback_toggle_buttons(self) -> None:
        label = "Pause" if self._preview_playing else "Play"
        if hasattr(self, "btn_playback_toggle"):
            self.btn_playback_toggle.setText(label)

    def _update_playback_controls_state(self) -> None:
        if not hasattr(self, "btn_playback_toggle"):
            return
        has_sample = (
            self._current_sample_id is not None and self._base_frame is not None
        )
        supports_playback = has_sample and self._sample_supports_temporal_tracking()
        can_show_full = (
            supports_playback
            and not self._metric_analysis_view_active
            and self._preview_mode == "full"
        )
        can_show_metric = (
            supports_playback
            and self._metric_analysis_view_active
            and self._preview_mode == "cropped_tracking"
        )
        show_playback = can_show_full or can_show_metric
        if hasattr(self, "_sample_playback_host"):
            self._sample_playback_host.setVisible(show_playback)
        spacer = getattr(self, "_bottom_chrome_spacer", None)
        if spacer is not None:
            spacer.setVisible(not show_playback)
        self._set_sample_playback_visible(show_playback)
        total = max(0, int(self._total_frames))
        can_scrub_full = can_show_full and total > 0
        can_play_full = can_show_full and total > 1
        cropped_count = (
            len(self._cropped_preview.frames)
            if self._cropped_preview is not None
            else 0
        )
        can_scrub_metric = can_show_metric and cropped_count > 0
        can_play_metric = can_show_metric and cropped_count > 1
        can_scrub = can_scrub_full or can_scrub_metric
        can_play = can_play_full or can_play_metric
        self.btn_playback_toggle.setEnabled(can_play or self._preview_playing)
        if hasattr(self, "slider_sample_frame"):
            self.slider_sample_frame.setEnabled(can_scrub)
        self._sync_playback_toggle_buttons()

    @staticmethod
    def _playback_interval_ms_for_speed_text(speed_text: str) -> int:
        mult = _PLAYBACK_SPEED_MULTIPLIERS.get(str(speed_text), 1.0)
        fps = max(1.0, _PLAYBACK_BASE_FPS * mult)
        return max(20, int(1000.0 / fps))

    def _sync_sample_frame_ui(self, index: int, total: int) -> None:
        """Update visible sample playback widgets and hidden frame index controls."""
        total = max(0, int(total))
        index = max(0, min(int(index), max(0, total - 1)))
        max_index = max(0, total - 1)
        if hasattr(self, "lbl_sample_frame"):
            if total <= 0:
                self.lbl_sample_frame.setText("Frame —")
            else:
                self.lbl_sample_frame.setText(f"Frame {index + 1} / {total}")
        if hasattr(self, "slider_sample_frame"):
            self.slider_sample_frame.blockSignals(True)
            self.slider_sample_frame.setMaximum(max_index)
            self.slider_sample_frame.setValue(index)
            self.slider_sample_frame.blockSignals(False)
        if hasattr(self, "slider_frame"):
            self.slider_frame.blockSignals(True)
            self.spin_frame.blockSignals(True)
            self.slider_frame.setMaximum(max_index)
            self.spin_frame.setMaximum(max_index)
            self.slider_frame.setValue(index)
            self.spin_frame.setValue(index)
            self.slider_frame.blockSignals(False)
            self.spin_frame.blockSignals(False)

    def _reset_sample_frame_ui(self) -> None:
        if hasattr(self, "lbl_sample_frame"):
            self.lbl_sample_frame.setText("Frame —")
        if hasattr(self, "slider_sample_frame"):
            self.slider_sample_frame.blockSignals(True)
            self.slider_sample_frame.setMaximum(0)
            self.slider_sample_frame.setValue(0)
            self.slider_sample_frame.blockSignals(False)

    def _on_sample_frame_slider(self, value: int) -> None:
        if self._preview_playing:
            self._playback_pause()
        if self._preview_mode == "cropped_tracking":
            if self._cropped_preview is None:
                return
            self._show_cropped_preview_frame(int(value))
            return
        if self._preview_mode != "full" or self._base_frame is None:
            return
        self._load_frame_index(int(value))

    def _on_sample_playback_speed_changed(self, _text: str) -> None:
        if self._preview_playing and self._preview_mode in ("full", "cropped_tracking"):
            self._update_playback_timer_interval()

    def _playback_interval_ms(self) -> int:
        return self._playback_interval_ms_for_speed_text(
            self.combo_sample_playback_speed.currentText()
        )

    def _playback_play(self) -> None:
        if self._preview_mode == "cropped_tracking" and self._cropped_preview is not None:
            if len(self._cropped_preview.frames) <= 1:
                return
            self._preview_playing = True
            self._update_playback_timer_interval()
            self._update_playback_controls_state()
            return
        if self._preview_mode != "full" or self._base_frame is None:
            return
        if self._total_frames <= 1:
            return
        self._preview_playing = True
        self._update_playback_timer_interval()
        self._update_playback_controls_state()

    def _update_playback_timer_interval(self) -> None:
        if self._preview_playing:
            self._preview_timer.start(self._playback_interval_ms())

    def _on_preview_speed_changed(self, _text: str) -> None:
        self._on_sample_playback_speed_changed(_text)

    def _playback_toggle(self) -> None:
        if self._preview_playing:
            self._playback_pause()
        else:
            self._playback_play()

    def _playback_pause(self) -> None:
        self._preview_playing = False
        self._preview_timer.stop()
        self._update_playback_controls_state()

    def _preview_play(self) -> None:
        """Backward-compatible alias."""
        self._playback_play()

    def _preview_pause(self) -> None:
        """Backward-compatible alias."""
        self._playback_pause()

    def _clear_metric_preview_state(self) -> None:
        self._clear_sample_specific_metric_state()

    def _clear_sample_specific_metric_state(self) -> None:
        self._preview_pause()
        self._cropped_preview = None
        self._preview_frame_index = 0
        self._clear_of_flow_cache()
        self.canvas.clear_preview()
        if hasattr(self, "lbl_sample_frame"):
            self.lbl_sample_frame.setText("—")
        self.lbl_frame_info.setText("—")

    def _ensure_metric_view_shell_visible(self) -> None:
        self._center_stack.setCurrentIndex(0)
        self._metric_analysis_view_active = True
        self._preview_mode = "cropped_tracking"
        self.canvas.set_interactive(False)
        self._set_preview_controls_visible(True)
        self._set_metric_mode_widgets_visible(True)
        self._sync_metric_mode_combo()
        self._set_tracking_settings_editable(True)
        self._show_cropped_metric_settings_view()
        self._refresh_roi_preview_panel()

    def _reload_metric_analysis_view_for_current_sample(
        self,
        *,
        resume_playback: bool = False,
    ) -> bool:
        self._ensure_metric_view_shell_visible()
        self._set_preview_mode_banner(f"{_METRIC_ANALYSIS_VIEW_LABEL} — loading…")
        self.update_tracking_result_panel()
        self._update_optical_flow_qc_readout()
        return self.enter_metric_analysis_view_for_current_sample(
            quiet=True,
            resume_playback=resume_playback,
        )

    def _sample_has_persisted_metric_drafts(self, sample_id: str) -> bool:
        try:
            if (
                self._read_draft_tracking_payload(sample_id) is not None
                or self._read_draft_optical_flow_payload(sample_id) is not None
            ):
                return True
        except RuntimeError:
            cached = self.__dict__.get("_tracking_results_by_sample") or {}
            if sample_id in cached:
                return True
        if self._metric_analysis_media_type(sample_id) is not SampleMediaType.VIDEO:
            return False
        try:
            freshness = self._video_structural_freshness_for_sample(sample_id)
        except Exception:
            return False
        return freshness is not None and freshness.presence == "present"

    def _resolve_metric_preview_analysis_for_sample(
        self, sample_id: str
    ) -> Optional[CroppedPreviewAnalysis]:
        """Return the current persisted run for inspection without recomputing."""
        mode = str(self.__dict__.get("_cropped_metric_mode") or "template")
        if mode == INSPECTION_MODE_MANUAL_ORIENTATION:
            return self._resolve_manual_metric_preview(sample_id)
        if self._metric_analysis_media_type(sample_id) is SampleMediaType.IMAGE:
            return self._resolve_image_orientation_preview(sample_id)
        if mode == "orientation" or not self._sample_has_motion_metric_drafts(sample_id):
            structural = self._resolve_video_structural_preview(sample_id)
            if structural is not None or mode == "orientation":
                return structural
        if inspection_is_blocked_by_staleness(
            self._tracking_result_stale_by_sample,
            self._optical_flow_stale_by_sample,
            sample_id,
        ):
            return None
        draft = self._read_draft_tracking_payload(sample_id)
        draft_run_id = draft_analysis_run_id(draft)
        cached = self._tracking_results_by_sample.get(sample_id)
        if cached is not None:
            cached_run_id = str(getattr(cached, "analysis_run_id", "") or "")
            if cached_analysis_matches_draft_run(cached_run_id, draft_run_id):
                return cached
        if draft is None and not self._sample_has_persisted_metric_drafts(sample_id):
            return None
        if draft is None:
            return None

        check = self._validate_current_roi()
        if not check.ok or check.roi_oriented is None:
            return None
        path = self._sample_file_path()
        if path is None or not path.exists() or not is_supported_video_path(path):
            return None
        try:
            frames = load_cropped_frames_from_video(
                path,
                self._orientation,
                check.roi_oriented,
            )
        except Exception:
            return None

        analysis = cropped_preview_analysis_from_draft(frames, draft)
        analysis.valid_mask = self._saved_scientific_valid_mask_for_sample(
            sample_id,
            check.roi_oriented,
        )
        if analysis.cutoff_y_crop_px is None:
            cutoff = self.__dict__.get("_cutoff_boundary")
            if cutoff is None and self._project_root is not None:
                ann = get_sample_annotation(self._project_root, sample_id)
                _nucleus, cutoff = scientific_annotations_from_annotation(ann)
            if cutoff is not None:
                analysis.cutoff_y_crop_px = cutoff.to_crop_local(check.roi_oriented)
        return analysis

    def _resolve_image_orientation_preview(
        self, sample_id: str
    ) -> Optional[CroppedPreviewAnalysis]:
        """Load the saved crop of an IMAGE sample for orientation inspection."""
        draft = self._read_draft_structural_orientation_payload(sample_id)
        if not draft or not draft.get("has_valid_result"):
            return None
        check = self._validate_current_roi()
        if not check.ok or check.roi_oriented is None:
            return None
        path = self._sample_file_path()
        if path is None or not path.exists():
            return None
        source_identity = file_identity(path)
        reuse_key = (
            str(sample_id),
            source_identity,
            (
                self._orientation.rotation_angle_degrees,
                self._orientation.flipped_180,
                self._orientation.mirror_y_axis,
            ),
            (
                check.roi_oriented.x,
                check.roi_oriented.y,
                check.roi_oriented.width,
                check.roi_oriented.height,
            ),
        )
        reused = self._metric_preview_reuse_get("image_orientation", reuse_key)
        if reused is None:
            try:
                frame = load_cropped_frame_from_image(
                    path,
                    self._orientation,
                    check.roi_oriented,
                )
            except Exception:
                return None
            if file_identity(path) != source_identity:
                return None
            if self._preview_reuse_can_retain("image_orientation", [frame]):
                self._metric_preview_reuse_put(
                    "image_orientation",
                    reuse_key,
                    {"frames": [frame.copy()]},
                )
        else:
            frame = reused["frames"][0].copy()
        analysis = cropped_preview_analysis_from_orientation_image(frame, draft)
        analysis.valid_mask = self._saved_scientific_valid_mask_for_sample(
            sample_id,
            check.roi_oriented,
        )
        if analysis.cutoff_y_crop_px is None:
            cutoff = self.__dict__.get("_cutoff_boundary")
            if cutoff is None and self._project_root is not None:
                ann = get_sample_annotation(self._project_root, sample_id)
                _nucleus, cutoff = scientific_annotations_from_annotation(ann)
            if cutoff is not None:
                analysis.cutoff_y_crop_px = cutoff.to_crop_local(check.roi_oriented)
        return analysis

    def _sample_has_motion_metric_drafts(self, sample_id: str) -> bool:
        try:
            return (
                self._read_draft_tracking_payload(sample_id) is not None
                or self._read_draft_optical_flow_payload(sample_id) is not None
            )
        except RuntimeError:
            cached = self.__dict__.get("_tracking_results_by_sample") or {}
            return sample_id in cached

    def _invalidate_video_structural_inspection_cache(self, sample_id: str) -> None:
        """Drop a bound inspection snapshot so a rerun cannot keep the prior run."""
        if str(sample_id) != str(self.__dict__.get("_current_sample_id") or ""):
            return
        self.__dict__["_metric_analysis_session"] = None
        self.__dict__["_metric_analysis_orientation"] = None
        preview = self.__dict__.get("_cropped_preview")
        if preview is not None and hasattr(preview, "_video_structural_snapshot"):
            preview._video_structural_snapshot = None
        if not bool(self.__dict__.get("_metric_analysis_view_active")):
            self.__dict__["_cropped_preview"] = None

    def _current_video_structural_snapshot_for_inspection(self, sample_id: str):
        """Load the current saved video structural snapshot once for inspection."""
        session = self.__dict__.get("_metric_analysis_session")
        cached = getattr(session, "video_structural_snapshot", None) if session else None
        if (
            cached is not None
            and str(getattr(session, "sample_id", "") or "") == str(sample_id)
        ):
            return cached
        try:
            freshness = self._video_structural_freshness_for_sample(sample_id)
        except Exception:
            return None
        if freshness is None or not freshness.is_current:
            return None
        return freshness.snapshot

    def _resolve_video_structural_preview(
        self, sample_id: str
    ) -> Optional[CroppedPreviewAnalysis]:
        """Decode saved-run crops for orientation inspection. Does not compute."""
        snapshot = self._current_video_structural_snapshot_for_inspection(sample_id)
        if snapshot is None:
            return None
        try:
            path = self._sample_file_path()
        except Exception:
            return None
        if path is None or not path.exists() or not is_supported_video_path(path):
            return None
        run_inputs = snapshot.run_inputs
        crop = run_inputs.effective_oriented_crop
        source_identity = file_identity(path)
        reuse_key = (
            str(sample_id),
            source_identity,
            snapshot.run_id,
            (
                run_inputs.orientation.rotation_angle_degrees,
                run_inputs.orientation.flipped_180,
                run_inputs.orientation.mirror_y_axis,
            ),
            None
            if crop is None
            else (crop.x, crop.y, crop.width, crop.height),
        )
        reused = self._metric_preview_reuse_get("video_orientation", reuse_key)
        if reused is None:
            try:
                decoded = read_indexed_cropped_frames_from_video(
                    path,
                    run_inputs.orientation,
                    run_inputs.effective_oriented_crop,
                )
            except Exception:
                return None
            frames, source_indices = preview_frames_from_indexed_decode(decoded.frames)
            if not frames:
                return None
            complete = (
                decoded.terminal_status == DECODE_STATUS_COMPLETE
                and len(frames) == len(decoded.frames)
            )
            if file_identity(path) != source_identity:
                return None
            if complete and self._preview_reuse_can_retain("video_orientation", frames):
                self._metric_preview_reuse_put(
                    "video_orientation",
                    reuse_key,
                    {
                        "frames": [frame.copy() for frame in frames],
                        "source_indices": tuple(source_indices),
                    },
                )
        else:
            frames = [frame.copy() for frame in reused["frames"]]
            source_indices = reused["source_indices"]
        if not frames:
            return None
        analysis = cropped_preview_analysis_from_video_structural_snapshot(
            frames, snapshot
        )
        analysis.valid_mask = run_inputs.valid_mask
        cutoff = run_inputs.cutoff_boundary
        if cutoff is not None:
            analysis.cutoff_y_crop_px = cutoff.to_crop_local(
                run_inputs.effective_oriented_crop
            )
        analysis._video_structural_source_frame_indices = source_indices
        analysis._video_structural_snapshot = snapshot
        return analysis

    def _current_manual_metric_cache_for_inspection(self, sample_id: str):
        """Reuse the bound manual inspection cache; load it once otherwise."""
        session = self.__dict__.get("_metric_analysis_session")
        cached = getattr(session, "manual_metric_cache", None) if session else None
        if (
            cached is not None
            and str(getattr(session, "sample_id", "") or "") == str(sample_id)
        ):
            return cached
        return self._load_manual_metric_inspection_cache(sample_id)

    def _load_manual_metric_inspection_cache(self, sample_id: str):
        root = self.__dict__.get("_project_root")
        if not isinstance(root, Path):
            return None
        path = self._sample_media_path(sample_id)
        if path is None or not path.exists():
            return None
        pending = self._sample_nucleus_pending_review(sample_id)
        source_identity = file_identity(path)
        try:
            freshness = self._manual_measurement_freshness_for_sample(sample_id)
        except Exception:
            freshness = None
        snapshot = None if freshness is None else freshness.snapshot
        reuse_key = None
        media_type = self._metric_analysis_media_type(sample_id)
        if freshness is not None and freshness.is_current and snapshot is not None:
            run_inputs = snapshot.run_inputs
            crop = run_inputs.crop
            reuse_key = (
                str(sample_id),
                source_identity,
                snapshot.run_id,
                (
                    run_inputs.orientation.rotation_angle_degrees,
                    run_inputs.orientation.flipped_180,
                    run_inputs.orientation.mirror_y_axis,
                ),
                None
                if crop is None
                else (crop.x, crop.y, crop.width, crop.height),
                bool(pending),
            )
            reused = self._metric_preview_reuse_get("manual", reuse_key)
            if reused is not None:
                try:
                    return load_manual_metric_inspection_cache(
                        root,
                        sample_id,
                        media_path=path,
                        media_type=media_type,
                        nucleus_pending_review=pending,
                        decoded_frames={
                            int(index): frame.copy()
                            for index, frame in reused["frames"].items()
                        },
                        decoded_failures={},
                        decoded_indices=tuple(reused["source_indices"]),
                    )
                except Exception:
                    return None
        try:
            cache = load_manual_metric_inspection_cache(
                root,
                sample_id,
                media_path=path,
                media_type=media_type,
                nucleus_pending_review=pending,
            )
        except Exception:
            return None
        if file_identity(path) != source_identity:
            return None
        if (
            reuse_key is not None
            and cache is not None
            and cache.is_current
            and not cache.decode_failures
            and self._preview_reuse_can_retain("manual", cache.frames_by_source)
        ):
            self._metric_preview_reuse_put(
                "manual",
                reuse_key,
                {
                    "frames": {
                        int(index): frame.copy()
                        for index, frame in cache.frames_by_source.items()
                    },
                    "source_indices": tuple(cache.source_frame_indices),
                },
            )
        return cache

    def _manual_metric_is_current(self, sample_id: str) -> bool:
        try:
            freshness = self._manual_measurement_freshness_for_sample(sample_id)
        except Exception:
            return False
        return bool(freshness is not None and freshness.is_current)

    def _manual_unrestricted_inspection_allowed(self, sample_id: str | None) -> bool:
        if not sample_id:
            return False
        try:
            freshness = self._manual_measurement_freshness_for_sample(str(sample_id))
        except Exception:
            return False
        snapshot = None if freshness is None else freshness.snapshot
        return bool(
            freshness is not None
            and freshness.is_current
            and snapshot is not None
            and snapshot.run_inputs.crop is None
        )

    def _resolve_manual_metric_preview(
        self, sample_id: str
    ) -> Optional[CroppedPreviewAnalysis]:
        """Decode saved manual-run frames for inspection. Does not compute."""
        cache = self._current_manual_metric_cache_for_inspection(sample_id)
        if cache is None or not cache.is_current:
            return None
        analysis = cropped_preview_from_manual_cache(cache)
        if analysis is None:
            return None
        analysis._manual_metric_source_frame_indices = cache.source_frame_indices
        analysis._manual_metric_cache = cache
        return analysis

    def _current_metric_source_frame_index(self) -> int | None:
        session = self.__dict__.get("_metric_analysis_session")
        indices = (
            getattr(session, "preview_source_frame_indices", None)
            if session is not None
            else None
        )
        if not indices:
            return int(self.__dict__.get("_preview_frame_index") or 0)
        slot = int(self.__dict__.get("_preview_frame_index") or 0)
        if slot < 0 or slot >= len(indices):
            return int(indices[0])
        return int(indices[slot])

    def _image_automatic_orientation_is_current(self, sample_id: str) -> bool:
        flags = self.__dict__.get("_image_result_stale_by_sample") or {}
        if flags.get(sample_id):
            return False
        draft = self._read_draft_structural_orientation_payload(sample_id)
        return bool(draft and draft.get("has_valid_result"))

    def _metric_analysis_has_current_result(self, sample_id: str | None) -> bool:
        if not sample_id:
            return False
        try:
            return self._metric_analysis_has_current_result_unchecked(sample_id)
        except Exception:
            return False

    def _metric_analysis_has_current_result_unchecked(self, sample_id: str) -> bool:
        media = self._metric_analysis_media_type(sample_id)
        if media is SampleMediaType.IMAGE:
            return self._image_automatic_orientation_is_current(
                sample_id
            ) or self._manual_metric_is_current(sample_id)
        if self._sample_has_motion_metric_drafts(sample_id) and not inspection_is_blocked_by_staleness(
            self._tracking_result_stale_by_sample,
            self._optical_flow_stale_by_sample,
            sample_id,
        ):
            return True
        try:
            freshness = self._video_structural_freshness_for_sample(sample_id)
        except Exception:
            freshness = None
        if freshness is not None and freshness.is_current:
            return True
        return self._manual_metric_is_current(sample_id)

    def _preferred_metric_analysis_mode(self, sample_id: str) -> str:
        media = self._metric_analysis_media_type(sample_id)
        if media is SampleMediaType.IMAGE:
            if self._image_automatic_orientation_is_current(sample_id):
                return "orientation"
            if self._manual_metric_is_current(sample_id):
                return INSPECTION_MODE_MANUAL_ORIENTATION
            return "orientation"
        if self._sample_has_motion_metric_drafts(sample_id):
            return str(self.__dict__.get("_cropped_metric_mode") or "template")
        if self._current_video_structural_snapshot_for_inspection(sample_id) is not None:
            return "orientation"
        if self._manual_metric_is_current(sample_id):
            return INSPECTION_MODE_MANUAL_ORIENTATION
        return str(self.__dict__.get("_cropped_metric_mode") or "template")

    def _rebind_video_metric_preview_for_mode(self, sample_id: str) -> None:
        """Switch video inspection frames to the selected mode without recomputing."""
        self._rebind_metric_preview_for_mode(sample_id)

    def _rebind_metric_preview_for_mode(self, sample_id: str) -> None:
        """Switch inspection frames to the selected mode without recomputing."""
        previous_source = self._current_metric_source_frame_index()
        analysis = self._resolve_metric_preview_analysis_for_sample(sample_id)
        if analysis is None:
            self._show_metric_analysis_mode_empty_state(
                str(self.__dict__.get("_cropped_metric_mode") or "template")
            )
            return
        snapshot = self.__dict__.get("_metric_analysis_session")
        cached_snapshot = (
            getattr(snapshot, "video_structural_snapshot", None)
            if snapshot is not None
            else None
        )
        cached_manual = (
            getattr(snapshot, "manual_metric_cache", None)
            if snapshot is not None
            else None
        )
        self._discard_metric_analysis_inspection_state()
        mode = str(self.__dict__.get("_cropped_metric_mode") or "template")
        if cached_snapshot is not None and mode != INSPECTION_MODE_MANUAL_ORIENTATION:
            analysis._video_structural_snapshot = cached_snapshot
        if cached_manual is not None and mode == INSPECTION_MODE_MANUAL_ORIENTATION:
            analysis._manual_metric_cache = cached_manual
        session = self._bind_metric_analysis_inspection(analysis)
        self._cropped_preview = analysis
        count = max(1, len(analysis.frames))
        max_index = max(0, count - 1)
        if hasattr(self, "slider_frame"):
            self.slider_frame.setMaximum(max_index)
        if hasattr(self, "spin_frame"):
            self.spin_frame.setMaximum(max_index)
        if hasattr(self, "slider_sample_frame"):
            self.slider_sample_frame.setMaximum(max_index)
        preserved = preview_slot_for_source_index(
            getattr(session, "preview_source_frame_indices", None),
            previous_source,
        )
        if preserved is None:
            index = min(int(self.__dict__.get("_preview_frame_index") or 0), max_index)
        else:
            index = preserved
        self._show_cropped_preview_frame(index)

    def _discard_metric_analysis_inspection_state(self) -> None:
        """Destroy leftover Metric Analysis canvas/session state from a prior run."""
        self.__dict__["_metric_analysis_session"] = None
        self.__dict__["_cropped_preview"] = None
        sid = self.__dict__.get("_current_sample_id")
        clear_of = getattr(self, "_clear_of_flow_cache", None)
        if callable(clear_of) and sid:
            try:
                clear_of(sid)
            except Exception:
                pass
        canvas = self.__dict__.get("canvas")
        if canvas is None:
            return
        clearer = getattr(canvas, "clear_scientific_overlay", None)
        if callable(clearer):
            clearer()

    def _bind_metric_analysis_inspection(
        self, analysis: CroppedPreviewAnalysis
    ) -> MetricAnalysisInspectionSession:
        """Bind inspection overlays to one persisted run. No science recompute."""
        sid = str(self.__dict__.get("_current_sample_id") or "")
        mask = getattr(analysis, "valid_mask", None)
        mode = str(self.__dict__.get("_cropped_metric_mode") or "template")
        if mask is None and sid and mode != INSPECTION_MODE_MANUAL_ORIENTATION:
            check = (
                self._validate_current_roi()
                if hasattr(self, "_validate_current_roi")
                else None
            )
            crop = getattr(check, "roi_oriented", None) if check is not None else None
            if crop is not None:
                try:
                    mask = self._saved_scientific_valid_mask_for_sample(sid, crop)
                except Exception:
                    mask = None
        media = (
            self._metric_analysis_media_type(sid) if sid else SampleMediaType.VIDEO
        )
        orientation = None
        video_snapshot = None
        manual_cache = getattr(analysis, "_manual_metric_cache", None)
        source_indices = getattr(
            analysis, "_video_structural_source_frame_indices", None
        )
        if source_indices is None:
            source_indices = getattr(
                analysis, "_manual_metric_source_frame_indices", None
            )
        if media is SampleMediaType.IMAGE and sid:
            orientation = load_latest_structural_orientation_result(
                sid, project_root=self.__dict__.get("_project_root")
            )
        elif media is SampleMediaType.VIDEO and sid:
            video_snapshot = getattr(analysis, "_video_structural_snapshot", None)
            if video_snapshot is None:
                try:
                    video_snapshot = (
                        self._current_video_structural_snapshot_for_inspection(sid)
                    )
                except Exception:
                    video_snapshot = None
            mode = str(self.__dict__.get("_cropped_metric_mode") or "template")
            if (
                mode != INSPECTION_MODE_MANUAL_ORIENTATION
                and video_snapshot is not None
                and (
                    mode == "orientation"
                    or getattr(analysis, "_video_structural_snapshot", None) is not None
                )
            ):
                run_inputs = video_snapshot.run_inputs
                mask = run_inputs.valid_mask
                analysis.nucleus_reference_xy_px = run_inputs.nucleus_xy_px
                analysis.valid_mask = mask
                if run_inputs.cutoff_boundary is not None:
                    analysis.cutoff_y_crop_px = run_inputs.cutoff_boundary.to_crop_local(
                        run_inputs.effective_oriented_crop
                    )
                if source_indices is None:
                    source_indices = getattr(
                        analysis, "_video_structural_source_frame_indices", None
                    )
        mode = str(self.__dict__.get("_cropped_metric_mode") or "template")
        if mode == INSPECTION_MODE_MANUAL_ORIENTATION and sid:
            if manual_cache is None:
                manual_cache = self._load_manual_metric_inspection_cache(sid)
            analysis.cutoff_y_crop_px = None
            if manual_cache is not None and manual_cache.is_current:
                analysis._manual_metric_cache = manual_cache
                mask = manual_cache.valid_mask
                analysis.valid_mask = mask
                analysis.nucleus_reference_xy_px = manual_cache.nucleus_xy
                source_indices = manual_cache.source_frame_indices
                analysis._manual_metric_source_frame_indices = source_indices
            else:
                mask = None
                analysis.valid_mask = None
                analysis.nucleus_reference_xy_px = None
                source_indices = None
        if (
            mode != INSPECTION_MODE_MANUAL_ORIENTATION
            and analysis.nucleus_reference_xy_px is None
            and orientation is not None
            and orientation.nucleus_reference_xy_px is not None
        ):
            analysis.nucleus_reference_xy_px = orientation.nucleus_reference_xy_px
        view_bounds = None
        if mask is not None:
            view_bounds = analyzed_region_view_bounds(mask)
        session = MetricAnalysisInspectionSession(
            sample_id=sid,
            run_id=str(getattr(analysis, "analysis_run_id", "") or ""),
            analysis=analysis,
            nucleus_xy_crop=analysis.nucleus_reference_xy_px,
            cutoff_y_crop=analysis.cutoff_y_crop_px,
            valid_mask=mask,
            orientation_run_id=(
                video_snapshot.run_id
                if video_snapshot is not None
                else (
                    orientation.analysis_timestamp_utc
                    if orientation is not None
                    else None
                )
            ),
            view_bounds=view_bounds,
            preview_source_frame_indices=(
                tuple(source_indices) if source_indices is not None else None
            ),
            video_structural_snapshot=video_snapshot,
            video_structural_outcomes_by_frame=(
                dict(outcomes_by_frame_from_snapshot(video_snapshot))
                if video_snapshot is not None
                else None
            ),
            manual_metric_cache=manual_cache,
        )
        self._metric_analysis_session = session
        self.__dict__["_metric_analysis_orientation"] = orientation
        self._sync_manual_metric_filament_selector(manual_cache)
        return session

    def _display_metric_analysis_view_for_current_sample(
        self,
        *,
        resume_playback: bool = False,
    ) -> None:
        """Show Metric Analysis shell bound to the current persisted run."""
        self._discard_metric_analysis_inspection_state()
        self._ensure_metric_view_shell_visible()
        self.update_tracking_result_panel()
        self._update_optical_flow_qc_readout()
        sid = self._current_sample_id
        if sid is None:
            self._show_metric_analysis_placeholder("Select a sample first.", sticky=True)
            return
        self._cropped_metric_mode = self._preferred_metric_analysis_mode(sid)
        check = self._validate_current_roi()
        unrestricted_manual = self._manual_unrestricted_inspection_allowed(sid)
        if (not check.ok or check.roi_oriented is None) and not unrestricted_manual:
            message = check.message or (
                "Metric Analysis is unavailable because this Sample "
                "does not have a saved ROI."
            )
            self._show_metric_analysis_placeholder(message, sticky=True)
            return
        analysis = self._resolve_metric_preview_analysis_for_sample(sid)
        if analysis is not None:
            self._enter_cropped_preview_mode(analysis)
            if resume_playback:
                self._preview_play()
            return
        self._show_metric_analysis_placeholder(
            empty_state_message_for_mode(
                self.__dict__.get("_cropped_metric_mode") or "template"
            ),
        )

    def _set_active_sample(self, sample: Optional[dict[str, Any]]) -> None:
        prev_sid = self._current_sample_id
        self._current_sample = sample
        sid = str(sample.get("sample_id", "")).strip() if sample else ""
        self._current_sample_id = sid or None
        if sample is None:
            self._loaded_sample_notes = ""
        if prev_sid and prev_sid != self._current_sample_id:
            self._of_flow_caches.pop(prev_sid, None)
            self._release_metric_preview_reuse()

    def _on_tracking_setting_changed(self, *_args: object) -> None:
        if self._current_sample_id:
            if self._sample_media_type_for_id(self._current_sample_id) is SampleMediaType.IMAGE:
                self._update_metric_freshness_label()
                return
            set_sample_stale(
                self._tracking_result_stale_by_sample,
                self._optical_flow_stale_by_sample,
                self._current_sample_id,
            )
            self.update_tracking_result_panel()
        self._update_metric_freshness_label()

    def _on_optical_flow_setting_changed(self, *_args: object) -> None:
        if self._current_sample_id:
            if self._sample_media_type_for_id(self._current_sample_id) is SampleMediaType.IMAGE:
                self._update_metric_freshness_label()
                return
            self._optical_flow_stale_by_sample[self._current_sample_id] = True
            self._clear_of_flow_cache(self._current_sample_id)
            self._update_optical_flow_qc_readout()
            self.update_tracking_result_panel()
        self._update_metric_freshness_label()

    @staticmethod
    def _status_after_roi_autosave(current_status: str) -> Optional[str]:
        current = str(current_status).strip()
        if current in _ADVANCED_SAMPLE_STATUSES:
            return None
        if current == STATUS_ROI_MARKED:
            return None
        if current in _ROI_STATUS_UPGRADE_FROM:
            return STATUS_ROI_MARKED
        if current in (STATUS_ROI_PROPAGATED, STATUS_ROI_APPROVED):
            return None
        return STATUS_ROI_MARKED

    @staticmethod
    def _status_after_roi_cleared(current_status: str) -> Optional[str]:
        """CSV status after the computational crop is removed.

        Advanced/exported samples keep their status. ROI-marked samples return
        to Raw so Explorer does not claim a crop still exists.
        """
        current = str(current_status).strip()
        if current in _ADVANCED_SAMPLE_STATUSES:
            return None
        if current in (STATUS_ROI_MARKED, STATUS_ROI_PROPAGATED, STATUS_ROI_APPROVED):
            return STATUS_RAW_IMPORTED
        return None

    def _optical_flow_settings_from_ui(self) -> OpticalFlowSettings:
        return self._optical_flow_settings_for_sample(str(self._current_sample_id or ""))

    def _draft_optical_flow_json_path(self, data_id: str) -> Path:
        assert self._project_root is not None
        from actintrack_app.schema_compat import draft_optical_flow_path

        return draft_optical_flow_path(self._project_root, data_id)

    def _save_draft_optical_flow_result(
        self, sample_id: str, result: OpticalFlowResult
    ) -> None:
        if self._project_root is None:
            return
        path = self._draft_optical_flow_json_path(sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result_to_dict(result), indent=2), encoding="utf-8")
        timing = self.__dict__.get("_timing")
        cal = self._scientific_calibration_for_sample(sample_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if timing is not None:
                data["timing_provenance"] = timing.result_provenance_dict()
            data["scientific_calibration"] = SampleScientificCalibration(
                acquisition_interval_s=float(result.settings.seconds_per_frame)
                if result.settings is not None
                else cal.acquisition_interval_s,
                microns_per_pixel=float(result.settings.microns_per_pixel)
                if result.settings is not None
                else cal.microns_per_pixel,
                acquisition_interval_source=cal.acquisition_interval_source,
                spatial_calibration_source=cal.spatial_calibration_source,
            ).to_dict()
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    def _draft_structural_orientation_json_path(self, data_id: str) -> Path:
        assert self._project_root is not None
        from actintrack_app.schema_compat import draft_structural_orientation_path

        return draft_structural_orientation_path(self._project_root, data_id)

    def _save_draft_structural_orientation_result(
        self,
        sample_id: str,
        result: StructuralOrientationResult,
    ) -> None:
        if self._project_root is None:
            return
        path = self._draft_structural_orientation_json_path(sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result.summary_dict(), indent=2),
            encoding="utf-8",
        )

    def _invalidate_optical_flow_for_sample(self, sample_id: str) -> None:
        self._optical_flow_results_by_sample.pop(sample_id, None)
        self._optical_flow_stale_by_sample.pop(sample_id, None)
        self._of_flow_caches.pop(sample_id, None)
        if self._project_root is not None:
            draft_path = self._draft_optical_flow_json_path(sample_id)
            if draft_path.is_file():
                try:
                    draft_path.unlink()
                except OSError:
                    pass

    def _invalidate_structural_orientation_for_sample(self, sample_id: str) -> None:
        """Delete the IMAGE structural draft only. Video snapshots stay put."""
        if self._project_root is None:
            return
        draft_path = self._draft_structural_orientation_json_path(sample_id)
        if draft_path.is_file():
            try:
                draft_path.unlink()
            except OSError:
                pass

    def _clear_of_flow_cache(self, sample_id: Optional[str] = None) -> None:
        if sample_id is None:
            self._of_flow_caches.clear()
        else:
            self._of_flow_caches.pop(sample_id, None)

    def _optical_flow_viz_settings_from_ui(self) -> OpticalFlowVisualizationSettings:
        return OpticalFlowVisualizationSettings(
            arrow_spacing_px=int(self.spin_of_arrow_spacing.value()),
            arrow_scale=float(self.spin_of_arrow_scale.value()),
        )

    def _current_optical_flow_fingerprint(self) -> str:
        if self._current_sample_id is None or self._cropped_preview is None:
            return ""
        check = self._validate_current_roi()
        if not check.ok or check.roi_oriented is None:
            return ""
        path = self._sample_file_path()
        data_identity = str(path.resolve()) if path is not None else ""
        roi_bounds = (
            int(check.roi_oriented.x),
            int(check.roi_oriented.y),
            int(check.roi_oriented.width),
            int(check.roi_oriented.height),
        )
        try:
            settings = self._optical_flow_settings_from_ui()
            valid_mask = self._saved_scientific_valid_mask_for_sample(
                self._current_sample_id,
                check.roi_oriented,
            )
        except ValueError:
            return ""
        return build_optical_flow_fingerprint(
            sample_id=self._current_sample_id,
            roi_bounds=roi_bounds,
            settings=settings,
            data_identity=data_identity,
            frame_count=len(self._cropped_preview.frames),
            valid_mask=valid_mask,
        )

    def _get_optical_flow_result_object(
        self, sample_id: str
    ) -> Optional[OpticalFlowResult]:
        cached = self._optical_flow_results_by_sample.get(sample_id)
        if cached is not None:
            return cached
        if self._project_root is not None:
            from actintrack_app.schema_compat import resolve_draft_optical_flow_path

            draft_path = resolve_draft_optical_flow_path(self._project_root, sample_id)
            if draft_path is not None:
                try:
                    data = json.loads(draft_path.read_text(encoding="utf-8"))
                    return result_from_dict(data)
                except (OSError, json.JSONDecodeError):
                    pass
        return None

    def _optical_flow_qc_status_for_sample(self, sample_id: str) -> str:
        result = self._get_optical_flow_result_object(sample_id)
        fingerprint = self._current_optical_flow_fingerprint() if sample_id == self._current_sample_id else ""
        return resolve_qc_status(
            result=result,
            is_computing=sample_id in self._metrics_inflight,
            is_stale_flag=bool(self._optical_flow_stale_by_sample.get(sample_id)),
            current_fingerprint=fingerprint,
        )

    def _update_optical_flow_qc_readout(self) -> None:
        if not hasattr(self, "lbl_of_qc"):
            return
        sid = self._current_sample_id
        if sid is None:
            self.lbl_of_qc.setText("QC: —")
            return
        result = self._get_optical_flow_result_object(sid)
        status = self._optical_flow_qc_status_for_sample(sid)
        qc = format_optical_flow_qc(result)
        lines = [
            f"Status: {status}",
            f"General Movement: {qc['general_movement']} µm/s",
            f"Downward Motion: {qc['downward_motion']} µm/s",
            f"Net Y Velocity: {qc['net_y_velocity']} µm/s",
            f"Directionality Ratio: {qc['directionality_ratio']}",
            f"Valid Pixel Fraction: {qc['valid_pixel_fraction']}",
            f"Saturated Pixel Fraction: {qc['saturated_pixel_fraction']}",
            f"Frame pairs used: {qc['frame_pairs_used']}",
        ]
        self.lbl_of_qc.setText("\n".join(lines))

    def _ensure_of_flow_cache(self) -> Optional[OpticalFlowFlowCache]:
        if self._current_sample_id is None or self._cropped_preview is None:
            return None
        fingerprint = self._current_optical_flow_fingerprint()
        if not fingerprint:
            return None
        sid = self._current_sample_id
        existing = self._of_flow_caches.get(sid)
        if existing is not None and existing.fingerprint == fingerprint:
            return existing
        try:
            settings = self._optical_flow_settings_from_ui()
        except ValueError:
            return None
        cache = build_flow_cache(
            self._cropped_preview.frames,
            settings,
            sample_id=sid,
            fingerprint=fingerprint,
        )
        self._of_flow_caches[sid] = cache
        return cache

    def _get_overlay_arrows_for_frame(self, frame_index: int) -> list:
        cache = self._ensure_of_flow_cache()
        if cache is None or self._cropped_preview is None:
            return []
        return get_flow_arrows_for_frame(
            cache,
            frame_index,
            len(self._cropped_preview.frames),
            self._optical_flow_viz_settings_from_ui(),
        )

    def _on_of_viz_setting_changed(self, *_args: object) -> None:
        if self._preview_mode == "cropped_tracking":
            self._show_cropped_preview_frame(self._preview_frame_index)

    def load_latest_optical_flow_result_for_sample(
        self, sample_id: str
    ) -> Optional[OpticalFlowResultView]:
        return load_latest_optical_flow_result_view(
            sample_id,
            project_root=self._project_root,
            cached_result=self._optical_flow_results_by_sample.get(sample_id),
        )

    def _update_sample_list_row_for_id(self, sample_id: str) -> None:
        item = self._find_sample_tree_item(sample_id)
        if item is None:
            return
        data = self._tree_item_meta(item)
        if not data or data.get("item_type") != ITEM_TYPE_SAMPLE:
            return
        if (
            self._current_sample is not None
            and str(self._current_sample.get("sample_id")) == str(sample_id)
        ):
            data = dict(self._current_sample)
            data["item_type"] = ITEM_TYPE_SAMPLE
        status = str(data.get("processing_status", ""))
        item.setText(0, sample_sidebar_display_label(data))
        item.setData(0, Qt.ItemDataRole.UserRole, data)
        color = STATUS_COLORS.get(status)
        if color:
            item.setForeground(0, QBrush(color))

    def _draft_tracking_json_path(self, data_id: str) -> Path:
        assert self._project_root is not None
        from actintrack_app.schema_compat import draft_tracking_path

        return draft_tracking_path(self._project_root, data_id)

    def _sample_row_for_id(self, sample_id: str) -> Optional[dict[str, Any]]:
        current = self.__dict__.get("_current_sample")
        if (
            isinstance(current, dict)
            and str(current.get("sample_id", "")) == sample_id
        ):
            return current
        return self._persisted_sample_row_for_id(sample_id)

    def _workspace_project_root(self) -> Path | None:
        """Return the open workspace root without triggering Qt attribute lookup."""
        return self.__dict__.get("_project_root")

    def _persisted_sample_row_for_id(
        self, sample_id: str, *, samples_df: pd.DataFrame | None = None
    ) -> Optional[dict[str, Any]]:
        """Load a Sample row from workspace metadata (never the in-memory current sample)."""
        project_root = self._workspace_project_root()
        if not isinstance(project_root, Path):
            return None
        sid = str(sample_id).strip()
        if not sid:
            return None
        df = samples_df
        if df is None:
            df = load_samples_csv(project_root / METADATA_DIR / SAMPLES_CSV)
        rows = df[df["sample_id"].astype(str) == sid]
        if rows.empty:
            return None
        return rows.iloc[0].to_dict()

    def load_latest_tracking_result_for_sample(
        self, sample_id: str
    ) -> Optional[SampleTrackingResultView]:
        return load_latest_tracking_result_view(
            sample_id,
            project_root=self._project_root,
            sample_row=self._sample_row_for_id(sample_id),
            cached_preview=self._tracking_results_by_sample.get(sample_id),
        )

    def _render_tracking_result_panel(
        self,
        template_view: Optional[SampleTrackingResultView],
        optical_flow_view: Optional[OpticalFlowResultView],
        structural_orientation_view: Optional[
            StructuralOrientationResultView
        ] = None,
        *,
        template_stale: bool = False,
        optical_flow_stale: bool = False,
    ) -> None:
        if self.__dict__.get("lbl_tracking_result") is None:
            return
        sid = self._current_sample_id
        of_status = self._optical_flow_qc_status_for_sample(sid) if sid else "Not computed"
        result_obj = self._get_optical_flow_result_object(sid) if sid else None
        frame_pairs = (
            str(result_obj.frame_pair_count)
            if result_obj is not None and result_obj.frame_pair_count
            else "—"
        )
        template_view, optical_flow_view = self._attach_live_timing_to_views(
            template_view, optical_flow_view
        )
        text = format_tracking_result_panel_lines(
            template_view,
            optical_flow_view,
            structural_orientation_view=structural_orientation_view,
            template_stale=template_stale,
            optical_flow_stale=optical_flow_stale,
            optical_flow_qc_status=of_status,
            optical_flow_frame_pair_count=frame_pairs,
        )
        self.lbl_tracking_result.setText(text)

    def _attach_live_timing_to_views(
        self,
        template_view: Optional[SampleTrackingResultView],
        optical_flow_view: Optional[OpticalFlowResultView],
    ) -> tuple[
        Optional[SampleTrackingResultView],
        Optional[OpticalFlowResultView],
    ]:
        timing = self.__dict__.get("_timing")
        if timing is None:
            return template_view, optical_flow_view
        if template_view is not None and template_view.status == "success":
            template_view = SampleTrackingResultView(
                status=template_view.status,
                downward_velocity=template_view.downward_velocity,
                general_movement=template_view.general_movement,
                general_movement_px_per_frame=template_view.general_movement_px_per_frame,
                tracks_used=template_view.tracks_used,
                tracks_requested=template_view.tracks_requested,
                valid_steps=template_view.valid_steps,
                toward_nucleus_velocity=template_view.toward_nucleus_velocity,
                toward_nucleus_px_per_frame=template_view.toward_nucleus_px_per_frame,
                failure_reason=template_view.failure_reason,
                analysis_seconds_per_frame=timing.analysis_seconds_per_frame,
                timing_source=timing.timing_source,
                timing_confirmed=timing.confirmed,
            )
        if optical_flow_view is not None and optical_flow_view.status == "success":
            optical_flow_view = OpticalFlowResultView(
                status=optical_flow_view.status,
                general_movement=optical_flow_view.general_movement,
                general_movement_px_per_frame=optical_flow_view.general_movement_px_per_frame,
                downward_motion=optical_flow_view.downward_motion,
                net_y_velocity=optical_flow_view.net_y_velocity,
                directionality_ratio=optical_flow_view.directionality_ratio,
                valid_pixel_fraction=optical_flow_view.valid_pixel_fraction,
                saturated_pixel_fraction=optical_flow_view.saturated_pixel_fraction,
                failure_reason=optical_flow_view.failure_reason,
                analysis_seconds_per_frame=timing.analysis_seconds_per_frame,
                timing_source=timing.timing_source,
                timing_confirmed=timing.confirmed,
            )
        return template_view, optical_flow_view

    def update_tracking_result_panel(self, sample_id: Optional[str] = None) -> None:
        if sample_id is None or sample_id == self._current_sample_id:
            self._update_sample_results_panel()
        if self.__dict__.get("lbl_tracking_result") is None:
            return
        sid = sample_id or self._current_sample_id
        if sid is None:
            self.grp_tracking_result.setTitle(self._tracking_result_group_title())
            self.lbl_tracking_result.setText("")
            return
        if sid != self._current_sample_id:
            return
        self.grp_tracking_result.setTitle(self._tracking_result_group_title(sid))
        self._render_tracking_result_panel(
            self.load_latest_tracking_result_for_sample(sid),
            self.load_latest_optical_flow_result_for_sample(sid),
            load_latest_structural_orientation_result_view(
                sid,
                project_root=self._project_root,
            ),
            template_stale=bool(self._tracking_result_stale_by_sample.get(sid)),
            optical_flow_stale=bool(self._optical_flow_stale_by_sample.get(sid)),
        )

    def _save_draft_tracking_result(
                self,
        sample_id: str,
        analysis: CroppedPreviewAnalysis,
        params: MotionIndexParams,
    ) -> None:
        if self._project_root is None:
            return
        path = self._draft_tracking_json_path(sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "data_id": sample_id,
            "sample_id": sample_id,
            "primary_velocity_metric": "absolute_velocity_index_um_per_s",
            "primary_velocity_index_um_per_s": analysis.general_movement_index_um_per_s,
            "absolute_velocity_index_um_per_s": analysis.general_movement_index_um_per_s,
            "downward_velocity_index_um_per_s": analysis.downward_velocity_index_um_per_s,
            "downward_velocity_index_definition": (
                "mean(dy/dt | dy > 0); increasing image y is downward"
            ),
            "time_weighted_mean_speed_um_per_s": (
                analysis.time_weighted_mean_speed_um_per_s
            ),
            "signed_vertical_velocity_um_per_s": (
                analysis.signed_vertical_velocity_um_per_s
            ),
            "downward_velocity_contribution_um_per_s": (
                analysis.downward_velocity_contribution_um_per_s
            ),
            "general_movement_index_um_per_s": analysis.general_movement_index_um_per_s,
            "num_tracks_with_valid_steps": analysis.num_tracks_with_valid_steps,
            "num_tracks_started": analysis.num_tracks_started,
            "num_tracks_requested": params.num_starting_points,
            "total_valid_steps": analysis.total_valid_steps,
            "tracking_warning": analysis.tracking_warning,
            "analysis_timestamp_utc": (
                analysis.analysis_run_id or datetime.now(timezone.utc).isoformat()
            ),
            "analysis_run_id": analysis.analysis_run_id
            or datetime.now(timezone.utc).isoformat(),
            "parameters": asdict(params),
            "tracking_result": serialize_video_tracking_result(
                analysis.tracks,
                params,
                nucleus_xy_px=analysis.nucleus_reference_xy_px,
            ),
        }
        if analysis.nucleus_reference_xy_px is not None:
            payload.update(
                {
                    "nucleus_reference": {
                        "x_px": float(analysis.nucleus_reference_xy_px[0]),
                        "y_px": float(analysis.nucleus_reference_xy_px[1]),
                        "coordinate_space": "crop_local_pixels",
                    },
                    "mean_step_toward_nucleus_velocity_um_per_s": (
                        analysis.mean_step_toward_nucleus_velocity_um_per_s
                    ),
                    "toward_nucleus_velocity_um_per_s": (
                        analysis.toward_nucleus_velocity_um_per_s
                    ),
                    "toward_nucleus_motion_contribution_um_per_s": (
                        analysis.toward_nucleus_motion_contribution_um_per_s
                    ),
                }
            )
        if analysis.cutoff_y_crop_px is not None:
            payload["cutoff_boundary"] = {
                "y_px": float(analysis.cutoff_y_crop_px),
                "coordinate_space": "crop_local_pixels",
            }
        if self.__dict__.get("_timing") is not None:
            payload["timing_provenance"] = self.__dict__["_timing"].result_provenance_dict()
        cal = self._scientific_calibration_for_sample(sample_id)
        payload["scientific_calibration"] = SampleScientificCalibration(
            acquisition_interval_s=float(params.seconds_per_frame),
            microns_per_pixel=float(params.microns_per_pixel),
            acquisition_interval_source=cal.acquisition_interval_source,
            spatial_calibration_source=cal.spatial_calibration_source,
        ).to_dict()
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _invalidate_tracking_result_for_sample(self, sample_id: str) -> None:
        self._tracking_results_by_sample.pop(sample_id, None)
        self._tracking_result_stale_by_sample.pop(sample_id, None)
        if self._project_root is not None:
            draft_path = self._draft_tracking_json_path(sample_id)
            if draft_path.is_file():
                try:
                    draft_path.unlink()
                except OSError:
                    pass
        self._invalidate_optical_flow_for_sample(sample_id)
        self._invalidate_structural_orientation_for_sample(sample_id)

    # ----- Decoupled per-Sample metric calculation -------------------------
    # Explicit Run Metrics computes from each Sample's saved orientation and ROI
    # without loading it in the preview. These commit helpers persist results by
    # sample_id regardless of which Sample is currently selected; panel refresh
    # runs only when the computed Sample is the one on screen.

    def _commit_tracking_result_for_sid(
        self,
        sample_id: str,
        analysis: CroppedPreviewAnalysis,
        params: MotionIndexParams,
    ) -> None:
        self._tracking_results_by_sample[sample_id] = analysis
        self._tracking_result_stale_by_sample.pop(sample_id, None)
        self._save_draft_tracking_result(sample_id, analysis, params)
        if sample_id == self._current_sample_id:
            self.update_tracking_result_panel(sample_id)

    def _commit_optical_flow_result_for_sid(
        self, sample_id: str, result: OpticalFlowResult
    ) -> None:
        self._optical_flow_results_by_sample[sample_id] = result
        self._optical_flow_stale_by_sample.pop(sample_id, None)
        self._clear_of_flow_cache(sample_id)
        self._save_draft_optical_flow_result(sample_id, result)
        if sample_id == self._current_sample_id:
            self._update_optical_flow_qc_readout()
            self.update_tracking_result_panel(sample_id)

    def _saved_orientation_roi_for_sample(
        self, sample_id: str
    ) -> tuple[Optional[OrientationState], Optional[RectROI]]:
        if self._project_root is None:
            return None, None
        ann = get_sample_annotation(self._project_root, sample_id)
        if not ann:
            return None, None
        orientation, roi = annotation_from_legacy(ann)
        return orientation, roi

    def _saved_scientific_valid_mask_for_sample(
        self, sample_id: str, crop: RectROI
    ) -> np.ndarray | None:
        """Static crop-local scientific mask from SAVED annotations.

        Missing CellRegion/cutoff uses R2 fallback semantics (no fabricated
        exclusions). Returns None only when no annotation document exists,
        which is equivalent to an all-True scientific domain.
        """
        if self._project_root is None:
            return None
        ann = get_sample_annotation(self._project_root, sample_id)
        if not ann:
            return None
        mask = scientific_valid_mask_for_tracking(crop, ann)
        h, w = int(crop.height), int(crop.width)
        if mask.shape != (h, w):
            raise ValueError(
                f"Scientific valid_mask shape {mask.shape} does not match crop {(h, w)}."
            )
        return mask

    def _saved_nucleus_xy_crop_local(
        self,
        sample_id: str,
        crop: RectROI,
    ) -> tuple[float, float] | None:
        if self._project_root is None:
            return None
        ann = get_sample_annotation(self._project_root, sample_id)
        nucleus = nucleus_reference_from_annotation(ann)
        return nucleus.to_crop_local(crop) if nucleus is not None else None

    def _saved_reference_frame_index_for_sample(self, sample_id: str) -> int:
        if self._project_root is None:
            return 0
        ann = get_sample_annotation(self._project_root, sample_id)
        if not ann:
            return 0
        try:
            return max(0, int(ann.get("reference_frame_index", 0) or 0))
        except (TypeError, ValueError):
            return 0

    def _sample_media_path(self, sample_id: str) -> Optional[Path]:
        """Filesystem path for a sample's imported VIDEO or IMAGE media."""
        row = self._persisted_sample_row_for_id(sample_id)
        project_root = self._workspace_project_root()
        if row is None or project_root is None:
            return None
        stored = str(row.get("stored_path", "")).strip()
        if not stored:
            return None
        path = project_root / stored
        if not path.is_file() or not is_product_media_path(path):
            return None
        return path

    def _metric_analysis_media_type(self, sample_id: str | None) -> SampleMediaType:
        """Media class for the sample currently open in Metric Analysis."""
        sample = self.__dict__.get("_current_sample")
        sid = str(sample_id or "")
        if isinstance(sample, dict) and (
            not sid or str(sample.get("sample_id", "")) == sid
        ):
            return media_type_from_sample_row(sample)
        return SampleMediaType.VIDEO

    def _sample_media_type_for_id(self, sample_id: str | None) -> SampleMediaType:
        if not sample_id:
            return SampleMediaType.VIDEO
        # Prefer in-memory current sample so stubbed MainWindow.__new__ tests and
        # live Workbench selection do not require a real samples.csv round-trip.
        row = self._sample_row_for_id(str(sample_id))
        path = None
        try:
            path = self._sample_media_path(str(sample_id))
        except (TypeError, OSError, RuntimeError, AttributeError):
            path = None
        return media_type_from_sample_row(row, fallback_path=path)

    def _sample_video_path(self, sample_id: str) -> Optional[Path]:
        path = self._sample_media_path(sample_id)
        if path is None or not is_supported_video_path(path):
            return None
        return path

    def _timing_from_sample_video(self, sample_id: str) -> TimingMetadata | None:
        """Sample acquisition timing for a VIDEO sample, with playback FPS."""
        path = self._sample_video_path(sample_id)
        if path is None:
            return None
        cal = self._scientific_calibration_for_sample(sample_id)
        return cal.to_timing_metadata(
            observed_video_fps=probe_video_playback_fps(path),
            confirmed=True,
        )

    def _sample_has_valid_data_and_roi(self, sample_id: str) -> bool:
        if self._sample_media_path(sample_id) is None:
            return False
        _orientation, roi = self._saved_orientation_roi_for_sample(sample_id)
        if roi is not None:
            return True
        if self._project_root is None:
            return False
        ann = get_sample_annotation(self._project_root, sample_id)
        return cell_region_from_sample_annotation(ann) is not None

    def _read_draft_structural_orientation_payload(
        self, sample_id: str
    ) -> dict | None:
        # Use __dict__ + Path check so MainWindow.__new__ stubs and MagicMock
        # project roots never hit Qt attribute lookup or fake filesystem paths.
        project_root = self.__dict__.get("_project_root")
        if not isinstance(project_root, Path):
            return None
        path = self._draft_structural_orientation_json_path(sample_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _sample_has_measurable_motion_draft_results(self, sample_id: str) -> bool:
        return draft_results_are_measurable(
            self._read_draft_tracking_payload(sample_id),
            self._read_draft_optical_flow_payload(sample_id),
            None,
        )

    def _sample_has_measurable_draft_results(self, sample_id: str) -> bool:
        if draft_results_are_measurable(
            self._read_draft_tracking_payload(sample_id),
            self._read_draft_optical_flow_payload(sample_id),
            self._read_draft_structural_orientation_payload(sample_id),
        ):
            return True
        freshness = self._video_structural_freshness_for_sample(sample_id)
        if freshness is not None and freshness.presence == "present":
            return True
        manual = self._manual_measurement_freshness_for_sample(sample_id)
        return manual is not None and manual.presence == "present"

    @staticmethod
    def _roi_key_from_rect(roi: Optional[RectROI]) -> tuple[int, int, int, int] | None:
        if roi is None:
            return None
        return (int(roi.x), int(roi.y), int(roi.width), int(roi.height))

    def _saved_roi_key_for_sample(
        self, sample_id: str
    ) -> tuple[int, int, int, int] | None:
        if self._project_root is None:
            return None
        ann = get_sample_annotation(self._project_root, sample_id)
        if not ann:
            return None
        _orientation, roi = annotation_from_legacy(ann)
        return self._roi_key_from_rect(roi)

    @staticmethod
    def _scientific_state_key_from_annotation(ann: dict[str, Any] | None) -> tuple[Any, ...]:
        return scientific_state_key_from_annotation(ann)

    def _scientific_state_key_for_sample(self, sample_id: str) -> tuple[Any, ...] | None:
        if self._project_root is None:
            return None
        ann = get_sample_annotation(self._project_root, sample_id)
        if not ann:
            return None
        return self._scientific_state_key_from_annotation(ann)

    def _mark_metrics_stale_if_saved_roi_changed(
        self,
        sample_id: str,
        *,
        previous_roi_key: tuple[int, int, int, int] | None,
        new_roi_key: tuple[int, int, int, int] | None,
    ) -> None:
        if previous_roi_key is None or new_roi_key is None:
            return
        if previous_roi_key == new_roi_key:
            return
        if not self._sample_has_measurable_draft_results(sample_id):
            return
        if self._sample_media_type_for_id(sample_id) is SampleMediaType.IMAGE:
            stale_image = self.__dict__.setdefault("_image_result_stale_by_sample", {})
            stale_image[sample_id] = True
            return
        set_sample_stale(
            self._tracking_result_stale_by_sample,
            self._optical_flow_stale_by_sample,
            sample_id,
        )

    def _mark_draft_metrics_stale(self, sample_id: str) -> None:
        """Mark existing draft metrics stale without deleting or recomputing."""
        if not sample_id:
            return
        had_results = self._sample_has_measurable_draft_results(sample_id)
        effects = invalidation_for_scientific_edit(
            had_measurable_results=had_results,
            geometry_changed=True,
        )
        if effects.mark_stale:
            if self._sample_media_type_for_id(sample_id) is SampleMediaType.IMAGE:
                stale_image = self.__dict__.setdefault("_image_result_stale_by_sample", {})
                stale_image[sample_id] = True
            else:
                stale_track = self.__dict__.setdefault("_tracking_result_stale_by_sample", {})
                stale_of = self.__dict__.setdefault("_optical_flow_stale_by_sample", {})
                set_sample_stale(stale_track, stale_of, sample_id)
        # Drop live preview caches so outdated overlays cannot masquerade as current.
        tracking_cache = self.__dict__.get("_tracking_results_by_sample")
        if isinstance(tracking_cache, dict):
            tracking_cache.pop(sample_id, None)
        of_cache = self.__dict__.get("_optical_flow_results_by_sample")
        if isinstance(of_cache, dict):
            of_cache.pop(sample_id, None)
        if sample_id == self.__dict__.get("_current_sample_id"):
            self.__dict__["_metric_analysis_session"] = None
            self.__dict__["_metric_analysis_orientation"] = None
        clear_of = self.__dict__.get("_clear_of_flow_cache")
        if callable(clear_of):
            clear_of(sample_id)
        elif "_of_flow_caches" in self.__dict__:
            MainWindow._clear_of_flow_cache(self, sample_id)
        if (
            had_results
            and sample_id == self.__dict__.get("_current_sample_id")
            and bool(self.__dict__.get("_metric_analysis_view_active"))
        ):
            self.__dict__["_cropped_preview"] = None
            show_placeholder = getattr(self, "_show_metric_analysis_placeholder", None)
            if callable(show_placeholder):
                show_placeholder("Results are outdated — run Metrics again")

    def _sample_nucleus_pending_review(self, sample_id: str | None) -> bool:
        if not sample_id:
            return False
        project_root = self.__dict__.get("_project_root")
        if not isinstance(project_root, Path):
            return False
        try:
            ann = get_sample_annotation(project_root, sample_id) or {}
            if str(ann.get("review_status", "")).strip().lower() == "pending":
                return True
            if bool(ann.get("requires_review")):
                return True
            nucleus, cutoff = scientific_annotations_from_annotation(ann)
            return nucleus_requires_alignment_review(nucleus, cutoff)
        except Exception:
            return False

    def _video_eligibility_for_sample(self, sample_id: str):
        path = self._sample_media_path(sample_id)
        orientation, roi = self._saved_orientation_roi_for_sample(sample_id)
        ann = (
            get_sample_annotation(self._project_root, sample_id)
            if self._project_root is not None
            else None
        )
        cell = cell_region_from_sample_annotation(ann) if ann else None
        nucleus, cutoff = scientific_annotations_from_annotation(ann)
        nucleus_xy = None
        if nucleus is not None and roi is not None:
            nucleus_xy = nucleus.to_crop_local(roi)
        timing = None
        try:
            timing = self._timing_from_sample_video(sample_id)
        except Exception:
            timing = None
        params = None
        params_valid = True
        try:
            params = self._tracking_params_for_sample(sample_id)
        except Exception:
            params_valid = False
        return evaluate_video_metric_eligibility(
            has_sample=True,
            has_data=path is not None,
            has_crop=roi is not None or cell is not None,
            has_cell_region=cell is not None,
            has_cutoff=cutoff is not None,
            nucleus_xy_px=nucleus_xy,
            nucleus_pending_review=self._sample_nucleus_pending_review(sample_id),
            has_valid_video_timing=bool(
                timing is not None and timing.is_calibrated_analysis_ready
            ),
            crop_width=None if roi is None else int(roi.width),
            crop_height=None if roi is None else int(roi.height),
            motion_params=params,
            motion_params_valid=params_valid,
        )

    def _video_structural_run_inputs_for_sample(
        self,
        sample_id: str,
        *,
        path: Path,
        orientation: OrientationState,
        roi: RectROI,
        nucleus_xy_px: tuple[float, float] | None,
        valid_mask: np.ndarray | None,
        settings: StructuralOrientationSettings,
    ) -> VideoStructuralOrientationRunInputs:
        ann = get_sample_annotation(self._project_root, sample_id) or {}
        cell = cell_region_from_sample_annotation(ann)
        _nucleus, cutoff = scientific_annotations_from_annotation(ann)
        resolved = Path(path).resolve()
        return VideoStructuralOrientationRunInputs(
            source_identity=VideoStructuralOrientationSourceIdentity(
                path=str(resolved),
                filename=resolved.name,
            ),
            orientation=orientation,
            effective_oriented_crop=roi,
            nucleus_xy_px=nucleus_xy_px,
            cell_region=cell,
            cutoff_boundary=cutoff,
            valid_mask=valid_mask,
            settings=settings,
            algorithm=ALGORITHM_NAME,
            algorithm_version=ALGORITHM_VERSION,
        )

    def _video_structural_freshness_for_sample(self, sample_id: str):
        project_root = self.__dict__.get("_project_root")
        if not isinstance(project_root, Path):
            return None
        try:
            return self._video_structural_freshness_for_sample_unchecked(
                sample_id, project_root
            )
        except Exception:
            return None

    def _video_structural_freshness_for_sample_unchecked(
        self, sample_id: str, project_root: Path
    ):
        path = self._sample_media_path(sample_id)
        orientation, roi = self._saved_orientation_roi_for_sample(sample_id)
        if path is None or orientation is None or roi is None:
            return evaluate_video_structural_snapshot_freshness(
                project_root,
                sample_id,
                VideoStructuralOrientationRunInputs(
                    source_identity=VideoStructuralOrientationSourceIdentity(
                        path="",
                        filename="",
                    ),
                    orientation=OrientationState(),
                    effective_oriented_crop=RectROI(0, 0, 1, 1),
                    nucleus_xy_px=None,
                    cell_region=None,
                    cutoff_boundary=None,
                    valid_mask=None,
                    settings=StructuralOrientationSettings(),
                ),
            )
        settings = StructuralOrientationSettings()
        valid_mask = self._saved_scientific_valid_mask_for_sample(sample_id, roi)
        nucleus_xy_px = self._saved_nucleus_xy_crop_local(sample_id, roi)
        inputs = self._video_structural_run_inputs_for_sample(
            sample_id,
            path=path,
            orientation=orientation,
            roi=roi,
            nucleus_xy_px=nucleus_xy_px,
            valid_mask=valid_mask,
            settings=settings,
        )
        return evaluate_video_structural_snapshot_freshness(
            project_root,
            sample_id,
            inputs,
        )

    def _image_results_are_stale(self, sample_id: str | None) -> bool:
        sid = str(sample_id or "").strip()
        if not sid:
            return False
        if not self._sample_has_measurable_draft_results(sid):
            return False
        flags = self.__dict__.get("_image_result_stale_by_sample") or {}
        if flags.get(sid):
            return True
        try:
            manual = self._manual_measurement_freshness_for_sample(sid)
        except Exception:
            return False
        return bool(
            manual is not None
            and manual.presence == "present"
            and manual.freshness == "stale"
        )

    def _manual_measurement_freshness_for_sample(self, sample_id: str):
        project_root = self.__dict__.get("_project_root")
        if not isinstance(project_root, Path):
            return None
        path = self._sample_media_path(sample_id)
        setup = evaluate_manual_measurement_setup(
            project_root,
            sample_id,
            nucleus_pending_review=self._sample_nucleus_pending_review(sample_id),
        )
        if path is None or not setup.eligible:
            return evaluate_manual_measurement_freshness(
                project_root,
                sample_id,
                None,
                setup_reason=setup.reason,
            )
        snapshot = None
        try:
            snapshot = load_manual_measurement_snapshot(project_root, sample_id)
        except (ManualMeasurementDraftCorruptError, ManualMeasurementPersistenceError):
            snapshot = None
        inputs = build_manual_measurement_freshness_inputs(
            project_root,
            sample_id,
            source_path=path,
            nucleus_pending_review=self._sample_nucleus_pending_review(sample_id),
            fallback_frame_count=(
                None if snapshot is None else snapshot.run_inputs.source_frame_count
            ),
        )
        return evaluate_manual_measurement_freshness(project_root, sample_id, inputs)

    def _compute_metrics_for_sample(self, sample_id: str) -> str:
        """Dispatch Run Metrics by media capability.

        VIDEO: eligible motion and/or structural orientation, independently.
        IMAGE: structural F-actin Orientation, plus manual traces when eligible.

        Returns one of: 'unavailable', 'running', 'error', 'analyzed'.
        """
        if self._project_root is None:
            return "unavailable"
        if sample_id in self._metrics_inflight:
            return "running"
        path = self._sample_media_path(sample_id)
        if path is None:
            return "unavailable"
        media_type = self._sample_media_type_for_id(sample_id)
        orientation, roi = self._saved_orientation_roi_for_sample(sample_id)
        manual_setup = None
        if media_type in {SampleMediaType.VIDEO, SampleMediaType.IMAGE} and self._project_root is not None:
            manual_setup = evaluate_manual_measurement_setup(
                self._project_root,
                sample_id,
                nucleus_pending_review=self._sample_nucleus_pending_review(sample_id),
            )
        manual_ready = bool(manual_setup is not None and manual_setup.eligible)
        if (roi is None or orientation is None) and not manual_ready:
            return "unavailable"
        if orientation is None:
            orientation = OrientationState()

        previous_timing = self.__dict__.get("_timing")
        params = None
        of_settings = None
        video_eligibility = None
        if media_type is SampleMediaType.VIDEO:
            video_eligibility = self._video_eligibility_for_sample(sample_id)
            if not video_eligibility.any_eligible and not manual_ready:
                return "unavailable"
            if video_eligibility.motion_eligible:
                cal = self._scientific_calibration_for_sample(sample_id)
                video_timing = cal.to_timing_metadata(
                    observed_video_fps=probe_video_playback_fps(path),
                    confirmed=True,
                )
                if not video_timing.is_calibrated_analysis_ready:
                    if not video_eligibility.structural_eligible and not manual_ready:
                        return "unavailable"
                else:
                    self.__dict__["_timing"] = video_timing
                    try:
                        params = self._tracking_params_for_sample(sample_id)
                        of_settings = self._optical_flow_settings_for_sample(sample_id)
                    except ValueError:
                        if not video_eligibility.structural_eligible and not manual_ready:
                            self.__dict__["_timing"] = previous_timing
                            self._metric_error_by_sample[sample_id] = True
                            return "error"
                        params = None
                        of_settings = None
        else:
            # IMAGE: orientation only. Do not read or apply temporal settings.
            if sample_id == self._current_sample_id:
                self.__dict__["_timing"] = None
            params = MotionIndexParams()
            of_settings = OpticalFlowSettings()

        image_pending = (
            media_type is SampleMediaType.IMAGE
            and self._sample_nucleus_pending_review(sample_id)
        )
        run_motion = (
            media_type is SampleMediaType.IMAGE and not image_pending
        ) or (
            video_eligibility is not None
            and video_eligibility.motion_eligible
            and params is not None
            and of_settings is not None
        )
        run_structural = (
            media_type is SampleMediaType.VIDEO
            and video_eligibility is not None
            and video_eligibility.structural_eligible
        )
        run_manual = (
            media_type in {SampleMediaType.VIDEO, SampleMediaType.IMAGE} and manual_ready
        )

        self._metrics_inflight.add(sample_id)
        self._update_metric_freshness_label()
        QApplication.processEvents()
        # Structural-only reruns must drop the inspection cache even when
        # Metric Analysis is not the active view.
        self._invalidate_video_structural_inspection_cache(sample_id)
        if run_motion:
            self._tracking_results_by_sample.pop(sample_id, None)
            self._optical_flow_results_by_sample.pop(sample_id, None)
            self._clear_of_flow_cache(sample_id)
        # Video runs must not leave a stale orientation draft implying video orientation.
        if media_type is SampleMediaType.VIDEO:
            self._invalidate_structural_orientation_for_sample(sample_id)
        else:
            # Image runs must not leave motion drafts.
            draft = self._draft_tracking_json_path(sample_id)
            if draft.is_file():
                try:
                    draft.unlink()
                except OSError:
                    pass
            of_draft = self._draft_optical_flow_json_path(sample_id)
            if of_draft.is_file():
                try:
                    of_draft.unlink()
                except OSError:
                    pass
            stale_track = self.__dict__.get("_tracking_result_stale_by_sample")
            if isinstance(stale_track, dict):
                stale_track.pop(sample_id, None)
            stale_of = self.__dict__.get("_optical_flow_stale_by_sample")
            if isinstance(stale_of, dict):
                stale_of.pop(sample_id, None)

        had_error = False
        ok_any = False
        motion_failed = False
        structural_failed = False
        method_errors: dict[str, str] = {}
        run_id = uuid.uuid4().hex
        valid_mask = None
        nucleus_xy_px = None
        cutoff_y_crop = None
        shared_ready = False
        try:
            if roi is not None:
                valid_mask = self._saved_scientific_valid_mask_for_sample(sample_id, roi)
                nucleus_xy_px = self._saved_nucleus_xy_crop_local(sample_id, roi)
                if self._project_root is not None:
                    ann = get_sample_annotation(self._project_root, sample_id)
                    _nucleus, cutoff = scientific_annotations_from_annotation(ann)
                    if cutoff is not None:
                        cutoff_y_crop = cutoff.to_crop_local(roi)
                shared_ready = True
            elif run_motion or run_structural:
                raise ValueError("Saved crop is required for motion and structural metrics.")
        except Exception as exc:
            had_error = True
            method_errors["setup"] = str(exc)
            if run_motion and media_type is SampleMediaType.VIDEO:
                motion_failed = True
            if run_structural:
                structural_failed = True
        try:
            if shared_ready and run_motion:
                try:
                    compute = dispatch_metrics_compute(
                        media_type=media_type,
                        path=path,
                        orientation=orientation,
                        roi=roi,
                        params=params,
                        of_settings=of_settings,
                        valid_mask=valid_mask,
                        nucleus_xy_px=nucleus_xy_px,
                        sample_id=sample_id,
                        cutoff_y_crop_px=cutoff_y_crop,
                        timing=self.__dict__.get("_timing") if media_type is SampleMediaType.VIDEO else None,
                    )
                    if compute.timing is not None and sample_id == self._current_sample_id:
                        self.__dict__["_timing"] = compute.timing
                    if compute.tracking is not None:
                        self._commit_tracking_result_for_sid(
                            sample_id, compute.tracking, params
                        )
                    if compute.optical_flow is not None:
                        compute.optical_flow.analysis_run_id = compute.analysis_run_id
                        self._commit_optical_flow_result_for_sid(
                            sample_id, compute.optical_flow
                        )
                    if compute.orientation is not None:
                        compute.orientation.analysis_run_id = compute.analysis_run_id
                        self._save_draft_structural_orientation_result(
                            sample_id,
                            compute.orientation,
                        )
                    had_error = had_error or compute.had_error
                    ok_any = ok_any or compute.ok_any
                    if compute.status == "unavailable":
                        had_error = True
                        ok_any = False
                    if media_type is SampleMediaType.VIDEO and not compute.ok_any:
                        motion_failed = True
                    if compute.error_messages:
                        method_errors["motion"] = "; ".join(compute.error_messages)
                    elif motion_failed:
                        method_errors["motion"] = "Motion metrics failed"
                    if media_type is SampleMediaType.IMAGE and compute.had_error:
                        structural_failed = True
                        reason = ""
                        if compute.orientation is not None:
                            reason = str(compute.orientation.failure_reason or "")
                        method_errors["structural"] = (
                            reason
                            or (
                                "; ".join(compute.error_messages)
                                if compute.error_messages
                                else ""
                            )
                            or "Structural orientation failed"
                        )
                except Exception as exc:
                    had_error = True
                    motion_failed = True
                    method_errors["motion"] = str(exc)
            if shared_ready and run_structural:
                try:
                    settings = StructuralOrientationSettings()
                    run_inputs = self._video_structural_run_inputs_for_sample(
                        sample_id,
                        path=path,
                        orientation=orientation,
                        roi=roi,
                        nucleus_xy_px=nucleus_xy_px,
                        valid_mask=valid_mask,
                        settings=settings,
                    )
                    structural = compute_and_persist_video_structural_orientation(
                        root=self._project_root,
                        sample_id=sample_id,
                        run_id=run_id,
                        run_inputs=run_inputs,
                    )
                    if structural.scientifically_valid_frame_count > 0:
                        ok_any = True
                    else:
                        had_error = True
                        structural_failed = True
                        method_errors["structural"] = (
                            structural.failure_reason
                            or structural.terminal_decoding_reason
                            or "Structural orientation failed"
                        )
                except Exception as exc:
                    had_error = True
                    structural_failed = True
                    method_errors["structural"] = str(exc)
            if run_manual:
                try:
                    if media_type is SampleMediaType.IMAGE:
                        raw = load_image(path)
                        raw_height, raw_width = raw.shape[:2]
                        run_inputs = build_manual_measurement_run_inputs(
                            self._project_root,
                            sample_id,
                            source_path=path,
                            source_frame_count=1,
                            raw_width=int(raw_width),
                            raw_height=int(raw_height),
                            nucleus_pending_review=self._sample_nucleus_pending_review(
                                sample_id
                            ),
                        )
                    else:
                        reader = VerifiedVideoFrames(path)
                        try:
                            raw_width, raw_height = reader.raw_size
                            run_inputs = build_manual_measurement_run_inputs(
                                self._project_root,
                                sample_id,
                                source_path=path,
                                source_frame_count=reader.frame_count,
                                raw_width=raw_width,
                                raw_height=raw_height,
                                nucleus_pending_review=self._sample_nucleus_pending_review(
                                    sample_id
                                ),
                            )
                        finally:
                            reader.close()
                    manual = compute_and_persist_manual_measurements(
                        root=self._project_root,
                        sample_id=sample_id,
                        run_id=run_id,
                        run_inputs=run_inputs,
                    )
                    if manual.video.accepted_local_count > 0:
                        ok_any = True
                    else:
                        had_error = True
                        method_errors["manual"] = (
                            "Manual measurements unavailable: no accepted local samples."
                        )
                except Exception as exc:
                    had_error = True
                    method_errors["manual"] = str(exc)
        finally:
            self._metrics_inflight.discard(sample_id)
            if sample_id != self._current_sample_id:
                self.__dict__["_timing"] = previous_timing

        manual_failed = "manual" in method_errors
        partial_failure = bool(
            (run_motion and run_structural and (motion_failed or structural_failed))
            or structural_failed
            or (manual_failed and ok_any)
        )
        self._metric_error_by_sample[sample_id] = (had_error and not ok_any) or partial_failure
        if media_type is SampleMediaType.IMAGE:
            stale_image = self.__dict__.setdefault("_image_result_stale_by_sample", {})
            stale_image.pop(sample_id, None)
        method_error_store = self.__dict__.setdefault(
            "_metric_method_errors_by_sample", {}
        )
        if method_errors:
            method_error_store[sample_id] = method_errors
        else:
            method_error_store.pop(sample_id, None)
        if sample_id == self._current_sample_id:
            self.update_tracking_result_panel(sample_id)
            if bool(self.__dict__.get("_metric_analysis_view_active")):
                self._display_metric_analysis_view_for_current_sample()
        self._update_metric_freshness_label()
        self._refresh_analysis_if_visible()
        if (had_error and not ok_any) or partial_failure:
            return "error"
        return "analyzed"

    def run_metrics_for_sample_id(
        self,
        sample_id: str,
        *,
        show_dialog_on_block: bool = False,
    ) -> Optional[str]:
        """Explicitly compute metrics for one Sample by stable ``sample_id``."""
        sid = str(sample_id).strip()
        if not sid:
            return None
        if sid in self._metrics_inflight:
            if sid == self._current_sample_id:
                self._update_metric_freshness_label()
            return "running"
        manual_ready = False
        project_root = self.__dict__.get("_project_root")
        if (
            self._sample_media_type_for_id(sid)
            in {SampleMediaType.VIDEO, SampleMediaType.IMAGE}
            and project_root
        ):
            setup = evaluate_manual_measurement_setup(
                project_root,
                sid,
                nucleus_pending_review=self._sample_nucleus_pending_review(sid),
            )
            manual_ready = bool(setup.eligible)
        if not self._sample_has_valid_data_and_roi(sid) and not manual_ready:
            media = self._sample_media_type_for_id(sid)
            if media is SampleMediaType.IMAGE:
                message = (
                    "Run Metrics requires a Sample with valid Data, a cell boundary, "
                    "a Measurement Cutoff, and a nucleus."
                )
            else:
                message = (
                    "Run Metrics requires a Sample with valid Data, a cell boundary, "
                    "and a Measurement Cutoff, plus valid video timing or a confirmed nucleus."
                )
            if show_dialog_on_block:
                gui_dialogs.warning(self, "Run Metrics", message)
            elif sid == self._current_sample_id:
                self._update_metric_freshness_label()
            return "unavailable"
        if sid == self._current_sample_id:
            snap = self._workflow_snapshot_for_current()
            reason = snap.run_metrics_block_reason()
            if reason is not None and not manual_ready:
                if show_dialog_on_block:
                    gui_dialogs.warning(self, "Run Metrics", reason)
                self._sync_workflow_controls()
                return "unavailable"
        else:
            # Non-current samples: CellRegion + cutoff + media-specific gates.
            project_root = self.__dict__.get("_project_root")
            if project_root is not None and not manual_ready:
                ann = get_sample_annotation(project_root, sid)
                if cell_region_from_sample_annotation(ann) is None:
                    return "unavailable"
                nucleus, cutoff = scientific_annotations_from_annotation(ann)
                if cutoff is None:
                    return "unavailable"
                media = self._sample_media_type_for_id(sid)
                caps = capabilities_for(media)
                if media is SampleMediaType.VIDEO:
                    eligibility = self._video_eligibility_for_sample(sid)
                    if not eligibility.any_eligible:
                        return "unavailable"
                else:
                    if caps.requires_nucleus_for_run and nucleus is None:
                        return "unavailable"
        return self._compute_metrics_for_sample(sid)

    def _sample_display_label_for_id(
        self, sample_id: str, *, samples_df: pd.DataFrame | None = None
    ) -> str:
        row = self._persisted_sample_row_for_id(sample_id, samples_df=samples_df)
        if row:
            return sample_sidebar_display_label(row)
        item = self._find_sample_tree_item(sample_id)
        if item is not None:
            meta = self._tree_item_meta(item)
            if meta:
                return sample_sidebar_display_label(meta)
        sid = str(sample_id).strip()
        return sid or "Selected sample"

    def _missing_roi_display_names_for_samples(
        self, sample_ids: Sequence[str]
    ) -> list[str]:
        samples_df: pd.DataFrame | None = None
        project_root = self._workspace_project_root()
        if project_root is not None:
            samples_df = load_samples_csv(project_root / METADATA_DIR / SAMPLES_CSV)
        invalid: list[str] = []
        for sample_id in sample_ids:
            sid = str(sample_id).strip()
            if not sid:
                continue
            if not self._sample_has_valid_data_and_roi(sid):
                invalid.append(
                    self._sample_display_label_for_id(sid, samples_df=samples_df)
                )
        return invalid

    def _missing_roi_tooltip_for_samples(self, sample_ids: Sequence[str]) -> str:
        return format_missing_roi_tooltip_for_samples(
            self._missing_roi_display_names_for_samples(sample_ids)
        )

    def run_metrics_for_sample_ids(
        self,
        sample_ids: Sequence[str],
        *,
        show_dialog_on_block: bool = False,
    ) -> None:
        """Explicitly compute metrics for multiple Samples without loading them."""
        ordered: list[str] = []
        seen: set[str] = set()
        for raw_id in sample_ids:
            sid = str(raw_id).strip()
            if not sid or sid in seen:
                continue
            seen.add(sid)
            ordered.append(sid)
        if not ordered:
            return

        invalid_names = self._missing_roi_display_names_for_samples(ordered)
        if invalid_names:
            message = format_missing_roi_tooltip_for_samples(invalid_names)
            if show_dialog_on_block:
                gui_dialogs.warning(self, "Run Metrics", message)
            return

        for sid in ordered:
            QApplication.processEvents()
            self.run_metrics_for_sample_id(sid, show_dialog_on_block=False)

        self._update_metric_freshness_label()
        self._refresh_analysis_if_visible()

    def run_metrics_now_for_current_sample(self) -> None:
        sid = self._current_sample_id
        if not sid:
            return
        snap = self._workflow_snapshot_for_current()
        reason = snap.run_metrics_block_reason()
        if reason is not None:
            gui_dialogs.warning(self, "Run Metrics", reason)
            self._sync_workflow_controls()
            return
        self.run_metrics_for_sample_id(sid, show_dialog_on_block=True)

    # ----- Metric freshness state + rendering ------------------------------

    def _read_draft_tracking_payload(self, sid: str) -> Optional[dict[str, Any]]:
        if self._project_root is None:
            return None
        from actintrack_app.schema_compat import resolve_draft_tracking_path

        try:
            path = resolve_draft_tracking_path(self._project_root, sid)
            if path is None:
                return None
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None

    def _read_draft_optical_flow_payload(self, sid: str) -> Optional[dict[str, Any]]:
        if self._project_root is None:
            return None
        from actintrack_app.schema_compat import resolve_draft_optical_flow_path

        path = resolve_draft_optical_flow_path(self._project_root, sid)
        if path is None:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None

    def _metric_state_for_sample(self, sid: Optional[str]) -> str:
        inflight = self.__dict__.get("_metrics_inflight") or set()
        running = bool(sid) and sid in inflight
        if not sid or running:
            return classify_metric_state(
                sample_id=sid,
                has_valid_data_and_roi=False,
                running=running,
                track=None,
                optical_flow=None,
                stale=False,
                error_flag=False,
            )
        track = self._read_draft_tracking_payload(sid)
        of_payload = self._read_draft_optical_flow_payload(sid)
        orientation = self._read_draft_structural_orientation_payload(sid)
        media = self._sample_media_type_for_id(sid)
        video_structural_present = False
        video_structural_ok = False
        video_structural_stale = False
        if media is SampleMediaType.VIDEO:
            freshness = self._video_structural_freshness_for_sample(sid)
            if freshness is not None and freshness.presence == "present":
                video_structural_present = True
                snapshot = freshness.snapshot
                video_structural_ok = bool(
                    snapshot is not None
                    and snapshot.result.scientifically_valid_frame_count > 0
                )
                video_structural_stale = freshness.freshness != "current"
            elif freshness is not None and freshness.presence == "corrupt":
                video_structural_present = True
                video_structural_ok = False
        return classify_metric_state(
            sample_id=sid,
            has_valid_data_and_roi=bool(self._sample_has_valid_data_and_roi(sid)),
            running=False,
            track=track,
            optical_flow=of_payload,
            stale=(
                False
                if media is SampleMediaType.IMAGE
                else sample_is_stale(
                    self.__dict__.get("_tracking_result_stale_by_sample") or {},
                    self.__dict__.get("_optical_flow_stale_by_sample") or {},
                    sid,
                )
                and (track is not None or of_payload is not None)
            ),
            error_flag=bool(
                (self.__dict__.get("_metric_error_by_sample") or {}).get(sid)
            ),
            orientation=orientation,
            media_is_image=media is SampleMediaType.IMAGE,
            video_structural_present=video_structural_present,
            video_structural_ok=video_structural_ok,
            video_structural_stale=video_structural_stale,
            image_stale=(
                self._image_results_are_stale(sid)
                if media is SampleMediaType.IMAGE
                else False
            ),
        )

    def _last_analyzed_at_for_sample(self, sid: str) -> Optional[datetime]:
        stamps: list[datetime] = []
        for payload in (
            self._read_draft_tracking_payload(sid),
            self._read_draft_optical_flow_payload(sid),
            self._read_draft_structural_orientation_payload(sid),
        ):
            if not payload:
                continue
            raw = str(
                payload.get("analysis_timestamp_utc")
                or payload.get("analysis_run_id")
                or ""
            ).strip()
            if not raw:
                continue
            try:
                stamps.append(datetime.fromisoformat(raw))
            except ValueError:
                continue
        if not stamps:
            return None
        return max(stamps)

    def render_metric_display_lines(
        self, sid: Optional[str]
    ) -> tuple[str, str]:
        state = self._metric_state_for_sample(sid)
        last_ts = None
        if sid and state in ("analyzed", "stale", "running", "error"):
            last_ts = self._last_analyzed_at_for_sample(sid)
        return render_metric_display_lines(state, last_ts)

    def _workflow_snapshot_for_current(self):
        sid = self.__dict__.get("_current_sample_id")
        has_crop = False
        canvas = self.__dict__.get("canvas")
        if canvas is not None:
            has_crop = canvas.rect_roi() is not None
        media_type = self._sample_media_type_for_id(sid)
        caps = capabilities_for(media_type)
        timing = self.__dict__.get("_timing")
        if caps.requires_video_timing:
            timing_ready = bool(
                timing is not None and timing.is_calibrated_analysis_ready
            )
        else:
            timing_ready = True
        metrics_present = False
        if sid:
            if "_sample_has_measurable_draft_results" in self.__dict__:
                metrics_present = bool(
                    self.__dict__["_sample_has_measurable_draft_results"](sid)
                )
            else:
                try:
                    metrics_present = bool(
                        self._sample_has_measurable_draft_results(sid)
                    )
                except RuntimeError:
                    metrics_present = False
        stale_track = self.__dict__.get("_tracking_result_stale_by_sample") or {}
        stale_of = self.__dict__.get("_optical_flow_stale_by_sample") or {}
        inflight = self.__dict__.get("_metrics_inflight") or set()
        motion_present = False
        if sid:
            try:
                motion_present = bool(
                    self._read_draft_tracking_payload(sid)
                    or self._read_draft_optical_flow_payload(sid)
                )
            except RuntimeError:
                motion_present = bool(metrics_present)
        motion_stale = bool(
            motion_present and sample_is_stale(stale_track, stale_of, sid)
        )
        structural_current = False
        structural_present = False
        if sid and media_type is SampleMediaType.VIDEO:
            try:
                freshness = self._video_structural_freshness_for_sample(sid)
            except Exception:
                freshness = None
            if freshness is not None and freshness.presence in ("present", "corrupt"):
                structural_present = True
                structural_current = bool(freshness.is_current)
        motion_current = bool(motion_present and not motion_stale)
        if media_type is SampleMediaType.VIDEO:
            if motion_present or structural_present:
                metrics_stale = not motion_current and not structural_current
            else:
                metrics_stale = sample_is_stale(stale_track, stale_of, sid)
        else:
            metrics_stale = bool(sid) and self._image_results_are_stale(sid)
        return snapshot_from_live_inputs(
            WorkbenchLiveInputs(
                sample_id=sid,
                has_base_frame=self.__dict__.get("_base_frame") is not None,
                has_crop=has_crop,
                has_cell_region=self.__dict__.get("_cell_region") is not None,
                has_nucleus=self.__dict__.get("_nucleus_reference") is not None,
                has_cutoff=self.__dict__.get("_cutoff_boundary") is not None,
                timing_ready=timing_ready,
                metrics_present=metrics_present,
                metrics_stale=metrics_stale,
                metrics_running=bool(sid) and sid in inflight,
                nucleus_alignment_needs_review=nucleus_requires_alignment_review(
                    self.__dict__.get("_nucleus_reference"),
                    self.__dict__.get("_cutoff_boundary"),
                ),
                nucleus_pending_review=self._sample_nucleus_pending_review(sid),
                media_type=media_type,
            )
        )

    def _sync_workflow_controls(self) -> None:
        """Progressively reveal next setup actions from canonical state."""
        if self._defer_metric_transition_refresh("workflow"):
            return
        snap = self._workflow_snapshot_for_current()
        if self.__dict__.get("lbl_workflow_next") is not None:
            hint = snap.next_action_hint()
            self.lbl_workflow_next.setText(hint)
            self.lbl_workflow_next.setVisible(bool(hint))
        self._refresh_nucleus_cutoff_alignment_hint()
        self._refresh_pending_review_controls()
        if self.__dict__.get("btn_select_nucleus") is not None:
            self.btn_select_nucleus.setEnabled(
                snap.cell_region_ready and snap.has_cutoff
            )
        if self.__dict__.get("btn_clear_nucleus") is not None:
            self.btn_clear_nucleus.setEnabled(
                snap.has_sample and self.__dict__.get("_nucleus_reference") is not None
            )
        if self.__dict__.get("btn_advanced_cutoff") is not None:
            self.btn_advanced_cutoff.setEnabled(snap.cell_region_ready)
        if self.__dict__.get("btn_clear_cutoff") is not None:
            self.btn_clear_cutoff.setEnabled(
                snap.has_sample and self.__dict__.get("_cutoff_boundary") is not None
            )
        if self.__dict__.get("slider_cell_boundary") is not None:
            self.slider_cell_boundary.setEnabled(snap.has_sample)
        if self.__dict__.get("btn_run_metrics") is not None:
            reason = snap.run_metrics_block_reason()
            self.btn_run_metrics.setEnabled(snap.ready_to_run)
            tip = (
                (
                    "Compute F-actin Orientation for this Sample."
                    if snap.capabilities.is_image
                    else "Compute eligible motion and structural metrics for this Sample."
                )
                if reason is None
                else reason
            )
            self.btn_run_metrics.setToolTip(tip)
        if self.__dict__.get("btn_metric_analysis") is not None:
            ma_reason = snap.metric_analysis_block_reason()
            self.btn_metric_analysis.setEnabled(snap.metric_analysis_allowed)
            tip = (
                (
                    "Inspect persisted F-actin Orientation for this Sample."
                    if snap.capabilities.is_image
                    else "Inspect persisted tracks, overlays, and playback for this Sample."
                )
                if ma_reason is None
                else ma_reason
            )
            self.btn_metric_analysis.setToolTip(tip)
        self._update_sample_results_panel()
        self._sync_media_workbench_visibility(snap)

    def _sample_supports_temporal_tracking(self) -> bool:
        """True when the current sample's media class includes motion analysis."""
        return (
            self._sample_media_type_for_id(self._current_sample_id)
            is SampleMediaType.VIDEO
        )

    def _sync_metric_settings_for_media(self) -> None:
        """Show only the settings that apply to the current inspection mode."""
        stack = self.__dict__.get("_metric_settings_stack")
        spacer = self.__dict__.get("_metric_settings_spacer")
        if stack is None and spacer is None:
            return
        mode = str(self.__dict__.get("_cropped_metric_mode") or "template")
        show_mode_settings = (
            self._sample_supports_temporal_tracking()
            and mode in ("template", "optical_flow")
        ) or mode == INSPECTION_MODE_MANUAL_ORIENTATION
        if stack is not None and hasattr(stack, "setVisible"):
            stack.setVisible(show_mode_settings)
        if spacer is not None and hasattr(spacer, "setVisible"):
            spacer.setVisible(not show_mode_settings)

    def _sync_media_workbench_visibility(self, snap) -> None:
        """Hide video-only controls for IMAGE samples; restore for VIDEO."""
        caps = snap.capabilities
        is_image = caps.is_image
        nucleus_label = self.__dict__.get("lbl_nucleus_section")
        if nucleus_label is not None:
            nucleus_label.setText("Nucleus" if is_image else "Nucleus (optional)")
        timing_label = self.__dict__.get("lbl_timing_detected")
        if timing_label is not None:
            timing_label.setVisible(False)
        interval_host = self.__dict__.get("_acquisition_interval_host")
        if interval_host is not None:
            interval_host.setVisible(not is_image)
        spatial_host = self.__dict__.get("_spatial_calibration_host")
        if spatial_host is not None:
            spatial_host.setVisible(True)
        combo = self.__dict__.get("combo_metric_mode")
        if combo is not None:
            allowed = set(caps.metric_analysis_modes)
            current = str(self.__dict__.get("_cropped_metric_mode") or "")
            combo.blockSignals(True)
            combo.clear()
            labels = {
                "template": "Template Tracking",
                "optical_flow": "Optical Flow",
                "orientation": "F-actin Orientation",
                "manual_orientation": "Manual Filament Orientation",
            }
            for mode in caps.metric_analysis_modes:
                combo.addItem(labels.get(mode, mode), mode)
            combo.blockSignals(False)
            if current not in allowed and caps.metric_analysis_modes:
                self._cropped_metric_mode = caps.metric_analysis_modes[0]
            elif current in allowed:
                self._cropped_metric_mode = current
            self._sync_metric_mode_combo()
        self._sync_metric_settings_for_media()
        self._sync_trace_filaments_action(
            self.__dict__.get("_current_sample") is not None
            or bool(self.__dict__.get("_current_sample_id"))
        )
        if self.__dict__.get("btn_playback_toggle") is not None:
            self._update_playback_controls_state()

    def _sync_trace_filaments_action(self, sample_selected: bool) -> None:
        has_sample = self.__dict__.get("_current_sample") is not None
        button = self.__dict__.get("btn_trace_filaments")
        if button is not None:
            button.setVisible(bool(sample_selected))
            button.setEnabled(bool(sample_selected) and has_sample)
        action = self.__dict__.get("_act_trace_filaments")
        if action is not None:
            action.setEnabled(bool(sample_selected) and has_sample)
        manual_action = self.__dict__.get("_act_manual_filament_orientation")
        if manual_action is not None:
            selected = bool(sample_selected) and (
                self.__dict__.get("_current_sample") is not None
                or bool(self.__dict__.get("_current_sample_id"))
            )
            manual_action.setEnabled(selected)

    def _on_trace_filaments(self) -> None:
        from actintrack_app.manual_trace_dialog import open_trace_filaments_dialog

        open_trace_filaments_dialog(self)

    def _update_sample_results_panel(self) -> None:
        if self._defer_metric_transition_refresh("results"):
            return
        if self.__dict__.get("_metric_transition_flushing"):
            self.__dict__["_metric_transition_results_flushed"] = True
        if self.__dict__.get("_sample_load_refresh_deferred"):
            self.__dict__["_sample_load_refresh_pending"] = True
            return
        if self.__dict__.get("lbl_sample_results") is None:
            return
        sid = self._current_sample_id
        if not sid:
            populate_sample_results_rows(self, (), detail="Select a sample.")
            return
        snap = self._workflow_snapshot_for_current()
        if not snap.metrics_present:
            populate_sample_results_rows(
                self, (), detail="Run Metrics to populate."
            )
            return
        template = self.load_latest_tracking_result_for_sample(sid)
        of_view = self.load_latest_optical_flow_result_for_sample(sid)
        orientation = None
        if snap.media_type is SampleMediaType.IMAGE:
            orientation = load_latest_structural_orientation_result_view(
                sid,
                project_root=self._project_root,
            )
        template, of_view = self._attach_live_timing_to_views(template, of_view)
        timing = self.__dict__.get("_timing")
        if timing is not None:
            timing_label = timing.display_label()
            timing_confirmed = timing.is_calibrated_analysis_ready
        else:
            timing_label = "Video timing unavailable"
            timing_confirmed = False
        sparse_ok = template is not None and template.status == "success"
        of_ok = of_view is not None and of_view.status == "success"
        if snap.media_type is SampleMediaType.VIDEO:
            stale_track = self.__dict__.get("_tracking_result_stale_by_sample") or {}
            stale_of = self.__dict__.get("_optical_flow_stale_by_sample") or {}
            if sample_is_stale(stale_track, stale_of, sid):
                sparse_ok = False
                of_ok = False
        orient_ok = (
            orientation is not None and orientation.status == "success"
        )
        video_equal = None
        video_pooled = None
        video_note = ""
        show_video_orientation = False
        method_errors = (
            (self.__dict__.get("_metric_method_errors_by_sample") or {}).get(sid) or {}
        )
        orientation_note = ""
        image_orientation_stale = bool(
            (self.__dict__.get("_image_result_stale_by_sample") or {}).get(sid)
        )
        if snap.media_type is SampleMediaType.IMAGE:
            if self._sample_nucleus_pending_review(sid):
                orient_ok = False
                orientation_note = "Nucleus is pending review"
            elif image_orientation_stale:
                orient_ok = False
                orientation_note = "Outdated — run Metrics again"
            elif orientation is not None and orientation.status != "success":
                orientation_note = (
                    orientation.failure_reason or "F-actin Orientation failed."
                )
        if snap.media_type is SampleMediaType.VIDEO:
            show_video_orientation = True
            eligibility = self._video_eligibility_for_sample(sid)
            freshness = self._video_structural_freshness_for_sample(sid)
            summary = summarize_video_structural_freshness(
                freshness, sample_id=sid, require_current=True
            )
            video_equal, video_pooled, _video_coverage, video_note = (
                compact_sample_result_values(
                    summary,
                    failed_rerun_reason=str(method_errors.get("structural") or ""),
                )
            )
            if not eligibility.structural_eligible:
                video_note = (
                    eligibility.structural_block_reason
                    or "Video structural orientation is blocked."
                )
                video_equal = None
                video_pooled = None
            elif summary.presence == "missing":
                video_note = (
                    "No saved video structural orientation result. "
                    "Run Metrics to compute it."
                )
        manual_rows = self._manual_sample_result_rows(sid, method_errors)
        rows = build_sample_result_rows(
            sparse_px=template.general_movement_px_per_frame if sparse_ok else None,
            sparse_um_s=template.general_movement if sparse_ok else None,
            of_px=of_view.general_movement_px_per_frame if of_ok else None,
            of_um_s=of_view.general_movement if of_ok else None,
            toward_nucleus_um_s=(
                template.toward_nucleus_velocity
                if sparse_ok and snap.has_nucleus
                else None
            ),
            toward_nucleus_px=(
                template.toward_nucleus_px_per_frame
                if sparse_ok and snap.has_nucleus
                else None
            ),
            orientation_deg=(
                orientation.median_angle_deg
                if orient_ok and snap.has_nucleus
                else None
            ),
            tracks_used=template.tracks_used if sparse_ok else None,
            tracks_requested=template.tracks_requested if sparse_ok else None,
            timing_label=timing_label,
            timing_confirmed=timing_confirmed,
            has_nucleus=snap.has_nucleus,
            media_type=snap.media_type,
            video_orientation_equal_frame_text=video_equal,
            video_orientation_pooled_text=video_pooled,
            video_orientation_note=video_note,
            show_video_orientation=show_video_orientation,
            orientation_note=orientation_note,
            manual_rows=manual_rows,
        )
        populate_sample_results_rows(self, rows, stale=False)

    def _manual_sample_result_rows(
        self, sample_id: str, method_errors: dict[str, str]
    ) -> tuple:
        from actintrack_app.manual_filament_orientation_display import (
            load_manual_filament_orientation_display,
        )
        from actintrack_app.manual_measurement_run import evaluate_manual_measurement_setup
        from actintrack_app.manual_track_persistence import load_manual_tracks

        failed = str(method_errors.get("manual") or "").strip()
        setup = None
        tracks = None
        if self._project_root is not None:
            setup = evaluate_manual_measurement_setup(
                self._project_root,
                sample_id,
                nucleus_pending_review=self._sample_nucleus_pending_review(sample_id),
            )
            try:
                tracks = load_manual_tracks(self._project_root, sample_id)
            except Exception:
                tracks = None
        pending = ""
        if not failed and setup is not None and not setup.eligible and tracks is not None:
            pending = setup.reason or "Manual measurement setup is incomplete."
        display = None
        if self._project_root is not None:
            display = load_manual_filament_orientation_display(
                self._project_root,
                sample_id,
                media_path=self._sample_media_path(sample_id),
                nucleus_pending_review=self._sample_nucleus_pending_review(sample_id),
            )
        if display is None:
            return build_manual_sample_result_rows(
                presence="missing",
                freshness=None,
                is_current=False,
                failed_reason=failed,
                pending_reason=pending,
            )
        return build_manual_sample_result_rows(
            presence=display.presence,
            freshness=display.freshness,
            is_current=display.is_current,
            missing_reason=display.missing_reason,
            failed_reason=failed,
            pending_reason="" if display.presence == "present" else pending,
            pooled_median_deg=display.video_pooled_median_deg if display.is_current else None,
            equal_filaments_median_deg=(
                display.equal_filaments_median_deg if display.is_current else None
            ),
        )

    def _update_metric_freshness_label(self) -> None:
        if self._defer_metric_transition_refresh("freshness"):
            return
        if hasattr(self, "lbl_metric_status"):
            sid = self._current_sample_id
            _, last_line = self.render_metric_display_lines(sid)
            state = (
                self._metric_state_for_sample(sid)
                if sid
                else "unavailable_no_roi"
            )
            self.lbl_metric_status.setText(render_metric_status_value(state))
            if hasattr(self, "lbl_last_analyzed"):
                self.lbl_last_analyzed.setText(last_line)
        self._sync_workflow_controls()

    def _update_orientation_label(self) -> None:
        self.chk_mirror_y.blockSignals(True)
        self.chk_mirror_y.setChecked(self._orientation.mirror_y_axis)
        self.chk_mirror_y.blockSignals(False)
        self.spin_custom_angle.blockSignals(True)
        self.spin_custom_angle.setValue(self._orientation.rotation_angle_degrees)
        self.spin_custom_angle.blockSignals(False)

    def _oriented_frame(self) -> Optional[np.ndarray]:
        if self._base_frame is None:
            return None
        orientation = self._orientation
        orient_key = (
            getattr(orientation, "rotation_angle_degrees", 0),
            getattr(orientation, "mirror_y_axis", False),
            getattr(orientation, "flipped_180", False),
        )
        key = (id(self._base_frame), orient_key)
        cached = self.__dict__.get("_oriented_frame_cache")
        if cached is not None and self.__dict__.get("_oriented_frame_cache_key") == key:
            return cached
        out = apply_orientation(self._base_frame, orientation)
        self.__dict__["_oriented_frame_cache"] = out
        self.__dict__["_oriented_frame_cache_key"] = key
        return out

    def _clear_oriented_frame_cache(self) -> None:
        self.__dict__["_oriented_frame_cache"] = None
        self.__dict__["_oriented_frame_cache_key"] = None

    def _refresh_display(self, *, keep_roi: bool = True, sync_overlay: bool = True) -> None:
        oriented = self._oriented_frame()
        if oriented is None:
            self._refresh_roi_preview_panel()
            return
        roi = self.canvas.rect_roi() if keep_roi else None
        self.canvas.set_frame(oriented, keep_roi=keep_roi)
        if roi is not None:
            self._set_computational_crop(
                roi.clamp(oriented.shape[1], oriented.shape[0])
            )
        self._update_orientation_label()
        if keep_roi and roi is not None:
            self._autosave_roi(quiet=True)
        if sync_overlay:
            self._sync_scientific_overlay()
        self._refresh_roi_preview_panel()

    def _autosave_roi(self, *, quiet: bool = True) -> bool:
        """Persist the current annotation document, with or without RectROI.

        ``quiet`` is retained for callers. Save failures still surface through
        the existing warning dialog because the inspector no longer shows a
        save-status line.
        """
        del quiet
        if not isinstance(self._project_root, Path) or self._current_sample is None:
            return False
        has_roi = self.canvas.rect_roi() is not None
        status = STATUS_ROI_MARKED if has_roi else STATUS_UNANNOTATED
        try:
            ann = self._current_annotation_dict(status=status, require_roi=False)
        except ValueError as exc:
            QMessageBox.warning(self, "Save Cell Boundary", str(exc))
            return False

        sid = ann["sample_id"]
        previous_key = self._scientific_state_key_for_sample(sid)
        previous_cal_key = None
        if self._project_root is not None:
            previous_cal_key = calibration_state_key_from_annotation(
                get_sample_annotation(self._project_root, sid)
            )
        current_status = str(self._current_sample.get("processing_status", ""))
        if has_roi:
            new_status = self._status_after_roi_autosave(current_status)
        else:
            new_status = self._status_after_roi_cleared(current_status)
        try:
            crop_path = self._project_root / METADATA_DIR / CROP_METADATA_JSON
            save_sample_crop_annotation(crop_path, sid, ann)
            csv_update: dict[str, Any] = {
                "sample_id": sid,
                "notes": ann["notes"],
                "annotation_source": ann["annotation_source"],
                "review_status": ann.get("review_status", "approved"),
            }
            if new_status is not None:
                csv_update["processing_status"] = new_status
            update_samples_csv(
                self._project_root / METADATA_DIR / SAMPLES_CSV,
                csv_update,
            )
        except OSError as exc:
            QMessageBox.warning(
                self, "Save Cell Boundary", f"Could not save cell boundary:\n{exc}"
            )
            return False

        if new_status is not None:
            self._current_sample["processing_status"] = new_status
            self._update_sample_list_row_for_id(sid)
        self._loaded_annotation_source = ann["annotation_source"]
        self._roi_user_adjusted = False
        self._roi_autosave_pending = False
        self.__dict__["_force_pending_review"] = False
        if self._current_sample is not None:
            self._current_sample["review_status"] = str(
                ann.get("review_status", "approved")
            )
        self._metric_error_by_sample.pop(sid, None)
        method_errors = self.__dict__.get("_metric_method_errors_by_sample")
        if isinstance(method_errors, dict):
            method_errors.pop(sid, None)
        new_key = self._scientific_state_key_from_annotation(ann)
        media = self._sample_media_type_for_id(sid)
        new_cal_key = calibration_state_key_from_annotation(ann)
        effects = invalidation_for_scientific_edit(
            had_measurable_results=self._sample_has_measurable_draft_results(sid),
            geometry_changed=previous_key is not None and new_key != previous_key,
            motion_calibration_changed=(
                previous_cal_key is not None and new_cal_key != previous_cal_key
            ),
            media_is_image=media is SampleMediaType.IMAGE,
        )
        if (
            effects.mark_stale
            or effects.clear_live_caches
            or effects.discard_inspection_if_current
        ):
            self._mark_draft_metrics_stale(sid)
        self._update_metric_freshness_label()
        return True

    def _on_apply_custom_angle(self) -> None:
        self._exit_cropped_preview_mode()
        new_state = OrientationState(
            rotation_angle_degrees=float(self.spin_custom_angle.value()),
            flipped_180=self._orientation.flipped_180,
            mirror_y_axis=self._orientation.mirror_y_axis,
            manual_rotation_steps=[],
        )
        self._commit_orientation_change(new_state)

    def _on_mirror_y_axis(self, checked: bool) -> None:
        self._exit_cropped_preview_mode()
        new_state = OrientationState(
            rotation_angle_degrees=self._orientation.rotation_angle_degrees,
            flipped_180=self._orientation.flipped_180,
            mirror_y_axis=bool(checked),
            manual_rotation_steps=[],
        )
        self._commit_orientation_change(new_state)

    def _on_flip_180(self) -> None:
        self._exit_cropped_preview_mode()
        new_state = OrientationState(
            rotation_angle_degrees=self._orientation.rotation_angle_degrees,
            flipped_180=not self._orientation.flipped_180,
            mirror_y_axis=self._orientation.mirror_y_axis,
            manual_rotation_steps=[],
        )
        self._commit_orientation_change(new_state)

    def _on_reset_orientation(self) -> None:
        self._exit_cropped_preview_mode()
        self._commit_orientation_change(OrientationState())

    def _commit_orientation_change(self, new_state: OrientationState) -> None:
        old_state = self._orientation
        same = (
            old_state.rotation_angle_degrees == new_state.rotation_angle_degrees
            and old_state.mirror_y_axis == new_state.mirror_y_axis
            and old_state.flipped_180 == new_state.flipped_180
        )
        new_roi = None
        if not same and self._base_frame is not None:
            new_roi = self._reorient_open_annotations(old_state, new_state)
        self._orientation = new_state
        if not same:
            self._clear_prepared_cell_signal()
        self._refresh_display(keep_roi=False if new_roi is not None else True)
        if new_roi is not None:
            oriented = self._oriented_frame()
            if oriented is not None:
                new_roi = new_roi.clamp(oriented.shape[1], oriented.shape[0])
            self.canvas.set_rect_roi(new_roi)
        self._sync_scientific_overlay()
        if not same:
            sid = str(self._current_sample_id or "")
            if sid:
                self._mark_draft_metrics_stale(sid)
            self._autosave_roi(quiet=True)

    def _reorient_open_annotations(
        self, old_state: OrientationState, new_state: OrientationState
    ) -> RectROI | None:
        if self._base_frame is None:
            return None
        bh, bw = int(self._base_frame.shape[0]), int(self._base_frame.shape[1])
        old_w, _old_h = oriented_frame_size(bw, bh, old_state)
        new_w, new_h = oriented_frame_size(bw, bh, new_state)
        roi = self.canvas.rect_roi()
        new_roi = None
        if roi is not None:
            from actintrack_app.orientation import reorient_roi

            new_roi = reorient_roi(
                roi,
                raw_width=bw,
                raw_height=bh,
                old_state=old_state,
                new_state=new_state,
            ).clamp(new_w, new_h)
        self._nucleus_reference = reorient_nucleus_reference(
            self._nucleus_reference,
            raw_width=bw,
            raw_height=bh,
            old_state=old_state,
            new_state=new_state,
        )
        self._cutoff_boundary = reorient_cutoff_boundary(
            self._cutoff_boundary,
            old_oriented_width=old_w,
            raw_width=bw,
            raw_height=bh,
            old_state=old_state,
            new_state=new_state,
        )
        self._cell_region = reorient_cell_region(
            self._cell_region,
            raw_width=bw,
            raw_height=bh,
            old_state=old_state,
            new_state=new_state,
            new_frame_width=new_w,
            new_frame_height=new_h,
        )
        return new_roi

    def _sync_scientific_overlay(self) -> None:
        canvas = _py_attr(self, "canvas", None)
        if canvas is None:
            return
        preview_mode = _py_attr(self, "_preview_mode", "full")
        metric_view = bool(_py_attr(self, "_metric_analysis_view_active", False))
        oriented_fn = _py_attr(self, "_oriented_frame", None)
        oriented = oriented_fn() if callable(oriented_fn) else None
        # Clear only in Metric Analysis cropped preview (different coordinate space).
        # Full-sample playback must keep cutoff/nucleus/Cell Boundary visible.
        if oriented is None or metric_view or preview_mode == "cropped_tracking":
            setter = getattr(canvas, "set_scientific_overlay", None)
            if callable(setter):
                setter(
                    validity_mask=None,
                    cutoff_y=None,
                    nucleus_xy=None,
                    show_domain_caption=False,
                )
            return
        if not isinstance(oriented, np.ndarray):
            return
        oh, ow = oriented.shape[:2]
        mask = None
        cell = _py_attr(self, "_cell_region", None)
        cutoff = _py_attr(self, "_cutoff_boundary", None)
        nucleus = _py_attr(self, "_nucleus_reference", None)
        if cell is not None or cutoff is not None:
            mask = self._cached_display_validity_mask(ow, oh, cell, cutoff)
        nucleus_xy = None
        if nucleus is not None:
            nucleus_xy = (nucleus.x, nucleus.y)
        cutoff_y = None if cutoff is None else cutoff.y
        setter = getattr(canvas, "set_scientific_overlay", None)
        if callable(setter):
            setter(
                validity_mask=mask,
                cutoff_y=cutoff_y,
                nucleus_xy=nucleus_xy,
                show_domain_caption=True,
                nucleus_needs_review=bool(
                    self.__dict__.get("_nucleus_cutoff_alignment_review")
                ),
            )

    def _display_validity_key(
        self, ow: int, oh: int, cell, cutoff
    ) -> tuple:
        cell_key = cell.geometry_key() if cell is not None else None
        cutoff_key = (
            None
            if cutoff is None
            else (float(getattr(cutoff, "y", 0.0)), str(getattr(cutoff, "source", "")))
        )
        return (self.__dict__.get("_current_sample_id"), cell_key, cutoff_key, int(ow), int(oh))

    def _cached_display_validity_mask(self, ow: int, oh: int, cell, cutoff):
        key = self._display_validity_key(ow, oh, cell, cutoff)
        cache = self.__dict__.get("_decoded_media_cache")
        sid = str(self.__dict__.get("_current_sample_id") or "")
        if cache is not None and sid:
            entry = cache.peek(sid)
            if entry is not None and entry.validity_key == key and entry.validity_mask is not None:
                if entry.validity_mask.shape[:2] == (oh, ow):
                    return entry.validity_mask
        mask = valid_mask_crop_local(
            RectROI(0, 0, ow, oh),
            cell_region=cell,
            cutoff=cutoff,
        )
        if cache is not None and sid:
            cache.store_validity_mask(sid, mask, key)
        return mask

    def _set_scientific_placement_mode(self, mode: str | None) -> None:
        self._scientific_placement_mode = mode
        btn = self.__dict__.get("btn_select_nucleus")
        if btn is not None and hasattr(btn, "setChecked"):
            btn.blockSignals(True)
            btn.setChecked(mode == "nucleus")
            btn.blockSignals(False)
        canvas = self.__dict__.get("canvas")
        if canvas is not None and hasattr(canvas, "setCursor"):
            if mode in ("nucleus", "cutoff"):
                canvas.setCursor(Qt.CursorShape.CrossCursor)
            elif hasattr(canvas, "unsetCursor"):
                canvas.unsetCursor()
    def _refresh_nucleus_cutoff_alignment_hint(self) -> None:
        label = self.__dict__.get("lbl_nucleus_cutoff_hint")
        if label is None or not hasattr(label, "setText"):
            return
        if bool(self.__dict__.get("_nucleus_cutoff_alignment_review")):
            label.setText(NUCLEUS_ALIGNMENT_REVIEW_HINT)
            label.show()
            return
        label.setText("")
        label.hide()

    def _annotation_review_pending(self, sample_id: str | None = None) -> bool:
        sid = str(sample_id or self.__dict__.get("_current_sample_id") or "").strip()
        project_root = self.__dict__.get("_project_root")
        if not sid or not isinstance(project_root, Path):
            return False
        try:
            ann = get_sample_annotation(project_root, sid) or {}
        except Exception:
            return False
        return (
            str(ann.get("review_status", "")).strip().lower() == "pending"
            or bool(ann.get("requires_review"))
        )

    def _refresh_pending_review_controls(self) -> None:
        pending = self._annotation_review_pending()
        alignment = bool(self.__dict__.get("_nucleus_cutoff_alignment_review"))
        hint = self.__dict__.get("lbl_pending_review_hint")
        button = self.__dict__.get("btn_approve_review")
        if hint is not None:
            if pending and alignment:
                hint.setText(
                    "ROI is pending review, and the nucleus is off the cutoff. "
                    "Click Select Nucleus and place it on the Measurement Cutoff, "
                    "then click Approve Review."
                )
                hint.show()
            elif pending:
                hint.setText(
                    "ROI is pending review. Check the cell boundary, Measurement "
                    "Cutoff, and nucleus, then click Approve Review."
                )
                hint.show()
            elif alignment:
                hint.setText("")
                hint.hide()
            else:
                hint.setText("")
                hint.hide()
        if button is not None:
            button.setVisible(pending)
            button.setEnabled(pending and not alignment)

    def _on_approve_review(self) -> None:
        if self._project_root is None or self._current_sample is None:
            return
        if bool(self.__dict__.get("_nucleus_cutoff_alignment_review")):
            gui_dialogs.information(
                self,
                "Approve Review",
                "Click Select Nucleus and place the nucleus on the Measurement Cutoff first.",
            )
            return
        sid = str(self._current_sample["sample_id"])
        ann = get_sample_annotation(self._project_root, sid)
        if not ann:
            return
        updated = dict(ann)
        updated["review_status"] = "approved"
        updated["requires_review"] = False
        save_sample_crop_annotation(
            self._project_root / METADATA_DIR / CROP_METADATA_JSON, sid, updated
        )
        update_samples_csv(
            self._project_root / METADATA_DIR / SAMPLES_CSV,
            {"sample_id": sid, "review_status": "approved"},
        )
        self._current_sample["review_status"] = "approved"
        self._sync_workflow_controls()
        self._update_metric_freshness_label()
        self._update_sample_results_panel()

    def _mark_nucleus_cutoff_alignment_review(self) -> None:
        nucleus = self.__dict__.get("_nucleus_reference")
        cutoff = self.__dict__.get("_cutoff_boundary")
        self.__dict__["_nucleus_cutoff_alignment_review"] = (
            nucleus_requires_alignment_review(nucleus, cutoff)
        )
        self._refresh_nucleus_cutoff_alignment_hint()

    def on_nucleus_placed(self, x: float, y: float) -> None:
        cutoff = self.__dict__.get("_cutoff_boundary")
        if cutoff is None:
            self._scientific_placement_mode = None
            gui_dialogs.information(
                self if isinstance(self, QWidget) else None,
                "Select Nucleus",
                "Set the Measurement Cutoff first, then select the nucleus center.",
            )
            self._set_scientific_placement_mode(None)
            return
        self._nucleus_reference = NucleusReference(
            x=x, y=float(cutoff.y), source="manual"
        )
        self.__dict__["_nucleus_cutoff_alignment_review"] = False
        self._set_scientific_placement_mode(None)
        self._sync_scientific_overlay()
        self._refresh_nucleus_cutoff_alignment_hint()
        self._autosave_roi(quiet=True)
        sid = str(self._current_sample_id or "")
        if sid:
            self._mark_draft_metrics_stale(sid)
        self._update_metric_freshness_label()

    def on_cutoff_placed(self, y: float) -> None:
        self._cutoff_boundary = CutoffBoundary(y=y, source=CUTOFF_SOURCE_MANUAL)
        self.__dict__["_cutoff_intentionally_cleared"] = False
        self._set_scientific_placement_mode(None)
        self._mark_nucleus_cutoff_alignment_review()
        self._sync_scientific_overlay()
        self._autosave_roi(quiet=True)
        sid = str(self._current_sample_id or "")
        if sid:
            self._mark_draft_metrics_stale(sid)
        self._update_metric_freshness_label()

    def on_cutoff_dragged(self, y: float) -> None:
        previous = self.__dict__.get("_cutoff_boundary")
        source = CUTOFF_SOURCE_MANUAL
        if previous is not None and getattr(previous, "source", None):
            source = CUTOFF_SOURCE_MANUAL
        self._cutoff_boundary = CutoffBoundary(y=y, source=source)
        self._sync_scientific_overlay()

    def on_cutoff_edit_finished(self) -> None:
        self._sync_scientific_overlay()
        self._mark_nucleus_cutoff_alignment_review()
        self._autosave_roi(quiet=True)
        sid = str(self._current_sample_id or "")
        if sid:
            self._mark_draft_metrics_stale(sid)
        self._update_metric_freshness_label()

    def _on_set_nucleus_mode(self) -> None:
        if self.__dict__.get("_cutoff_boundary") is None:
            self._set_scientific_placement_mode(None)
            gui_dialogs.information(
                self if isinstance(self, QWidget) else None,
                "Select Nucleus",
                "Set the Measurement Cutoff first, then select the nucleus center.",
            )
            return
        if self.__dict__.get("_scientific_placement_mode") == "nucleus":
            self._set_scientific_placement_mode(None)
            return
        self._exit_cropped_preview_mode()
        self._set_scientific_placement_mode("nucleus")

    def _on_set_cutoff_mode(self) -> None:
        self._exit_cropped_preview_mode()
        self._set_scientific_placement_mode("cutoff")

    def _on_clear_nucleus(self) -> None:
        self._nucleus_reference = None
        self.__dict__["_nucleus_cutoff_alignment_review"] = False
        self._set_scientific_placement_mode(None)
        self._sync_scientific_overlay()
        self._refresh_nucleus_cutoff_alignment_hint()
        self._autosave_roi(quiet=True)
        sid = str(self._current_sample_id or "")
        if sid:
            self._mark_draft_metrics_stale(sid)
        self._update_metric_freshness_label()

    def _on_clear_cutoff(self) -> None:
        self._cutoff_boundary = None
        self.__dict__["_cutoff_intentionally_cleared"] = True
        self._mark_nucleus_cutoff_alignment_review()
        self._set_scientific_placement_mode(None)
        self._sync_scientific_overlay()
        self._autosave_roi(quiet=True)
        sid = str(self._current_sample_id or "")
        if sid:
            self._mark_draft_metrics_stale(sid)
        self._update_metric_freshness_label()

    def on_roi_changed(self, roi: Optional[RectROI]) -> None:
        if roi is None:
            return
        self._roi_user_adjusted = False
        self._roi_autosave_pending = True
        self._refresh_roi_preview_panel()
        self._sync_workflow_controls()

    def on_roi_edit_finished(self) -> None:
        self._autosave_roi(quiet=True)
        self._sync_workflow_controls()

    def on_crop_confirmed(self) -> None:
        """Legacy entry point kept for compatibility; runs cell-first setup."""
        self._ensure_cell_first_setup(persist=True, regenerate_cell=False)

    def _set_computational_crop(self, roi: Optional[RectROI]) -> None:
        canvas = self.__dict__.get("canvas")
        if canvas is None:
            return
        setter = getattr(canvas, "set_rect_roi", None)
        if not callable(setter):
            return
        try:
            setter(roi, notify=False)
        except TypeError:
            setter(roi)

    def _derive_computational_crop_from_cell(self) -> None:
        cell = self.__dict__.get("_cell_region")
        oriented = self._oriented_frame() if hasattr(self, "_oriented_frame") else None
        if cell is None or oriented is None:
            return
        fh, fw = int(oriented.shape[0]), int(oriented.shape[1])
        derived = computational_crop_from_cell_region(cell, fw, fh)
        self._set_computational_crop(derived)

    def _sync_cell_boundary_slider(self) -> None:
        slider = self.__dict__.get("slider_cell_boundary")
        if slider is None:
            return
        value = int(round(clamp_cell_boundary_sensitivity(
            self.__dict__.get("_cell_boundary_sensitivity")
        ) * 100.0))
        slider.blockSignals(True)
        slider.setValue(value)
        slider.blockSignals(False)

    def _on_cell_boundary_slider_changed(self, value: int) -> None:
        self.__dict__["_cell_boundary_sensitivity"] = clamp_cell_boundary_sensitivity(
            float(value) / 100.0
        )
        slider = self.__dict__.get("slider_cell_boundary")
        dragging = bool(slider is not None and slider.isSliderDown())
        if dragging:
            timer = self.__dict__.get("_cell_boundary_slider_timer")
            if timer is None:
                parent = self if isinstance(self, QWidget) else None
                timer = QTimer(parent)
                timer.setSingleShot(True)
                timer.timeout.connect(self._preview_cell_boundary_from_slider)
                self.__dict__["_cell_boundary_slider_timer"] = timer
            self.__dict__["_cell_boundary_preview_pending"] = True
            timer.start(80)
            return
        self._preview_cell_boundary_from_slider()
        self._commit_cell_boundary_sensitivity()

    def _cell_signal_prep_token(self) -> tuple[Any, ...] | None:
        """Identity for the current oriented frame used by CellRegion prep cache."""
        base = self.__dict__.get("_base_frame")
        if base is None or not hasattr(base, "shape"):
            return None
        try:
            shape = tuple(int(v) for v in base.shape[:2])
        except (TypeError, ValueError):
            return None
        if len(shape) < 2:
            return None
        sid = self.__dict__.get("_current_sample_id")
        orientation = self.__dict__.get("_orientation")
        orient_key = None
        if orientation is not None:
            orient_key = (
                getattr(orientation, "rotation_angle_degrees", 0),
                getattr(orientation, "mirror_y_axis", False),
                getattr(orientation, "flipped_180", False),
            )
        return (
            sid,
            self.__dict__.get("_frame_index"),
            orient_key,
            id(base),
            shape[0],
            shape[1],
        )

    def _prepared_cell_signal_for_oriented(
        self, oriented: np.ndarray
    ):
        """Reuse actin-signal prep across sensitivity changes for one sample frame."""
        token = self._cell_signal_prep_token()
        prepared = self.__dict__.get("_prepared_cell_signal")
        cached_token = self.__dict__.get("_prepared_cell_signal_token")
        if (
            prepared is not None
            and cached_token == token
            and prepared.shape == (int(oriented.shape[0]), int(oriented.shape[1]))
        ):
            return prepared
        try:
            prepared = prepare_cell_signal(oriented)
        except (ValueError, TypeError, AttributeError):
            # Low-contrast / stub frames fall through to suggest_* fallback.
            self._clear_prepared_cell_signal()
            return None
        self.__dict__["_prepared_cell_signal"] = prepared
        self.__dict__["_prepared_cell_signal_token"] = token
        return prepared

    def _clear_prepared_cell_signal(self) -> None:
        self.__dict__["_prepared_cell_signal"] = None
        self.__dict__["_prepared_cell_signal_token"] = None

    def _preview_cell_boundary_from_slider(self) -> None:
        self.__dict__["_cell_boundary_preview_pending"] = False
        oriented = self._oriented_frame() if hasattr(self, "_oriented_frame") else None
        if oriented is None:
            return
        canvas = self.__dict__.get("canvas")
        fallback = canvas.rect_roi() if canvas is not None else None
        prepared = self._prepared_cell_signal_for_oriented(oriented)
        self._cell_region = suggest_conservative_cell_region(
            oriented,
            fallback_rect=fallback,
            sensitivity=self.__dict__.get("_cell_boundary_sensitivity"),
            prepared=prepared,
        )
        self._derive_computational_crop_from_cell()
        self._sync_scientific_overlay()
        self._sync_workflow_controls()

    def _on_cell_boundary_slider_released(self) -> None:
        timer = self.__dict__.get("_cell_boundary_slider_timer")
        if timer is not None:
            timer.stop()
        self._preview_cell_boundary_from_slider()
        self._commit_cell_boundary_sensitivity()

    def _commit_cell_boundary_sensitivity(self) -> None:
        """Persist slider result. Does not run metrics. Marks metrics stale."""
        nucleus = self.__dict__.get("_nucleus_reference")
        timing = self.__dict__.get("_timing")
        cutoff = self.__dict__.get("_cutoff_boundary")
        intentionally_cleared = bool(
            self.__dict__.get("_cutoff_intentionally_cleared")
        )
        # Refresh automatic cutoffs with the new cell; never invent a cutoff
        # after the researcher deliberately cleared it.
        regenerate_cutoff = (
            not intentionally_cleared
            and cutoff is not None
            and getattr(cutoff, "source", None) == CUTOFF_SOURCE_AUTO
        )
        self._ensure_cell_first_setup(
            persist=True,
            regenerate_cell=True,
            regenerate_auto_cutoff=regenerate_cutoff,
        )
        self._nucleus_reference = nucleus
        self.__dict__["_timing"] = timing
        if intentionally_cleared or not regenerate_cutoff:
            self._cutoff_boundary = cutoff
        sid = str(self.__dict__.get("_current_sample_id") or "")
        if sid:
            self._mark_draft_metrics_stale(sid)
        self._sync_scientific_overlay()
        if (
            isinstance(self.__dict__.get("_project_root"), Path)
            and self.__dict__.get("_current_sample") is not None
        ):
            self._autosave_roi(quiet=True)
        self._update_metric_freshness_label()

    def _on_clear_roi(self) -> None:
        self._exit_cropped_preview_mode()
        self.canvas.set_rect_roi(None)
        self._roi_user_adjusted = True
        self._roi_autosave_pending = False
        self._persist_roi_cleared_for_current_sample()
        self._sync_scientific_overlay()
        self._update_metric_freshness_label()
        self._refresh_roi_preview_panel()

    def _persist_roi_cleared_for_current_sample(self) -> None:
        """Remove only the computational RectROI from the annotation document.

        CellRegion, NucleusReference, CutoffBoundary, and orientation remain.
        """
        if self._project_root is None or self._current_sample is None:
            return
        sid = str(self._current_sample.get("sample_id", "")).strip()
        if not sid:
            return
        current_status = str(self._current_sample.get("processing_status", ""))
        try:
            if current_status in _ADVANCED_SAMPLE_STATUSES:
                existing = get_sample_annotation(self._project_root, sid)
                if existing:
                    crop_path = self._project_root / METADATA_DIR / CROP_METADATA_JSON
                    save_sample_crop_annotation(
                        crop_path, sid, annotation_without_rect_roi(existing)
                    )
            else:
                self._autosave_roi(quiet=True)
        except OSError:
            return
        self._mark_draft_metrics_stale(sid)
        self._refresh_analysis_if_visible()

    def _tracking_params_from_ui(self) -> MotionIndexParams:
        return self._tracking_params_for_sample(str(self._current_sample_id or ""))

    def _tracking_params_for_sample(self, sample_id: str) -> MotionIndexParams:
        patch = int(self.spin_track_patch.value())
        if patch % 2 == 0:
            raise ValueError("Template patch size must be an odd integer.")
        if patch < 3:
            raise ValueError("Template patch size must be at least 3 px.")
        search_radius = int(self.spin_track_search.value())
        if search_radius < 1:
            raise ValueError("Search radius must be at least 1 px.")
        min_spacing = int(self.spin_track_spacing.value())
        if min_spacing < 1:
            raise ValueError("Minimum point spacing must be at least 1 px.")
        cal = self._scientific_calibration_for_sample(sample_id)
        return MotionIndexParams(
            num_starting_points=int(self.spin_track_points.value()),
            min_point_spacing_px=min_spacing,
            search_radius_px=search_radius,
            template_patch_size_px=patch,
            min_template_confidence=float(self.spin_track_confidence.value()),
            lookahead_frames=int(self.spin_track_lookahead.value()),
            microns_per_pixel=float(cal.microns_per_pixel),
            seconds_per_frame=float(cal.acquisition_interval_s),
            downward_direction="increasing_y",
            tracking_method=str(
                self.combo_track_method.currentData() or TRACKING_METHOD_BRIGHTEST_LOCAL
            ),
        )

    def _optical_flow_settings_for_sample(self, sample_id: str) -> OpticalFlowSettings:
        blur = int(self.combo_of_blur.currentData() or 0)
        cal = self._scientific_calibration_for_sample(sample_id)
        return OpticalFlowSettings(
            mask_percentile=float(self.spin_of_mask_percentile.value()),
            gaussian_blur_kernel=blur,
            pyr_scale=float(self.spin_of_pyr_scale.value()),
            levels=int(self.spin_of_levels.value()),
            winsize=int(self.spin_of_winsize.value()),
            iterations=int(self.spin_of_iterations.value()),
            poly_n=int(self.spin_of_poly_n.value()),
            poly_sigma=float(self.spin_of_poly_sigma.value()),
            microns_per_pixel=float(cal.microns_per_pixel),
            seconds_per_frame=float(cal.acquisition_interval_s),
        )

    def _on_show_metric_analysis_view(self) -> None:
        self.enter_metric_analysis_view_for_current_sample(quiet=False)

    def _on_run_metrics_clicked(self) -> None:
        self.run_metrics_now_for_current_sample()

    def _report_metric_view_blocked(self, message: str, *, quiet: bool) -> None:
        if quiet:
            self._show_metric_analysis_placeholder(message)
        else:
            gui_dialogs.warning(self, _METRIC_ANALYSIS_VIEW_LABEL, message)

    def enter_metric_analysis_view_for_current_sample(
        self,
        *,
        quiet: bool = False,
        resume_playback: bool = False,
    ) -> bool:
        with self._metric_transition():
            return self._enter_metric_analysis_view_for_current_sample_body(
                quiet=quiet,
                resume_playback=resume_playback,
            )

    def _enter_metric_analysis_view_for_current_sample_body(
        self,
        *,
        quiet: bool = False,
        resume_playback: bool = False,
    ) -> bool:
        if self._project_root is None or self._current_sample is None:
            if not quiet:
                QMessageBox.warning(
                    self, _METRIC_ANALYSIS_VIEW_LABEL, "Select a sample first."
                )
            return False

        snap = self._workflow_snapshot_for_current()
        sid = self._current_sample_id
        if not snap.metric_analysis_allowed and not self._metric_analysis_has_current_result(
            sid
        ):
            message = snap.metric_analysis_block_reason() or (
                "Run Metrics first."
            )
            self._report_metric_view_blocked(message, quiet=quiet)
            return False

        unrestricted_manual = self._manual_unrestricted_inspection_allowed(sid)
        if not unrestricted_manual:
            self._autosave_roi(quiet=True)
        check = self._validate_current_roi()
        if (not check.ok or check.roi_oriented is None) and not unrestricted_manual:
            message = check.message or (
                "Metric Analysis is unavailable because this Sample "
                "does not have a saved ROI."
            )
            self._report_metric_view_blocked(message, quiet=quiet)
            return False

        path = self._sample_file_path()
        if path is None or not path.exists():
            message = (
                "Metric Analysis is unavailable because this Sample "
                "does not have valid Data."
            )
            self._report_metric_view_blocked(message, quiet=quiet)
            return False
        media = self._metric_analysis_media_type(self._current_sample_id)
        if media is not SampleMediaType.IMAGE and not is_supported_video_path(path):
            message = (
                "Only AVI and MP4 videos, or JPG, JPEG, PNG, TIF, and TIFF images, "
                "are supported."
            )
            if quiet:
                self._show_metric_analysis_placeholder(message)
            else:
                QMessageBox.information(self, "Unsupported", message)
            return False
        if sid:
            self._cropped_metric_mode = self._preferred_metric_analysis_mode(sid)

        sid = self._current_sample_id
        has_results = bool(
            sid
            and (
                sid in self._tracking_results_by_sample
                or self._sample_has_persisted_metric_drafts(sid)
            )
        )
        if media is not SampleMediaType.IMAGE and not has_results:
            try:
                params = self._tracking_params_from_ui()
            except ValueError as exc:
                if quiet:
                    self._show_metric_analysis_placeholder(str(exc))
                else:
                    QMessageBox.warning(self, "Tracking Settings", str(exc))
                return False

            crop_w = int(check.roi_oriented.width)
            crop_h = int(check.roi_oriented.height)
            min_dim = (
                params.template_patch_size_px + (2 * params.search_radius_px) + 2
            )
            if min(crop_w, crop_h) < min_dim:
                message = (
                    f"The ROI ({crop_w}×{crop_h} px) is too small for patch size "
                    f"{params.template_patch_size_px} and search radius "
                    f"{params.search_radius_px}."
                )
                self._report_metric_view_blocked(message, quiet=quiet)
                return False

        self._display_metric_analysis_view_for_current_sample(
            resume_playback=resume_playback,
        )
        return True

    def _show_metric_analysis_placeholder(
        self, message: str, *, sticky: bool = False
    ) -> None:
        self._metric_analysis_view_active = True
        self._preview_pause()
        self._cropped_preview = None
        self.__dict__["_metric_analysis_session"] = None
        self.__dict__["_metric_analysis_orientation"] = None
        self.__dict__["_metric_analysis_block_message"] = (
            str(message) if sticky else None
        )
        self._preview_frame_index = 0
        self._center_stack.setCurrentIndex(0)
        self._preview_mode = "cropped_tracking"
        self.canvas.set_interactive(False)
        self.canvas.set_empty_state(message)
        self.canvas.set_orientation_legend_visible(False)
        self._set_preview_controls_visible(True)
        self._set_metric_mode_widgets_visible(True)
        self._sync_metric_mode_combo()
        self._set_tracking_settings_editable(True)
        self._show_cropped_metric_settings_view()
        self._update_optical_flow_qc_readout()
        self.update_tracking_result_panel()
        self._set_preview_mode_banner(_METRIC_ANALYSIS_VIEW_LABEL)
        if hasattr(self, "lbl_sample_frame"):
            self.lbl_sample_frame.setText("—")
        self.lbl_frame_info.setText("—")
        self._update_metric_analysis_button_visibility()

    def _set_preview_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "_preview_control_widgets", ()):
            widget.setVisible(visible)

    def _enter_cropped_preview_mode(
        self,
        analysis: CroppedPreviewAnalysis,
    ) -> None:
        self._preview_pause()
        self._discard_metric_analysis_inspection_state()
        self._center_stack.setCurrentIndex(0)
        self._metric_analysis_view_active = True
        self._preview_mode = "cropped_tracking"
        self._bind_metric_analysis_inspection(analysis)
        self._cropped_preview = analysis
        self.__dict__["_metric_analysis_block_message"] = None
        self._preview_frame_index = 0
        self.canvas.set_interactive(False)
        self._set_preview_controls_visible(True)
        self._set_metric_mode_widgets_visible(True)
        self._sync_metric_mode_combo()
        self._set_tracking_settings_editable(True)
        self._show_cropped_metric_settings_view()
        self._update_optical_flow_qc_readout()
        self._set_preview_mode_banner(_METRIC_ANALYSIS_VIEW_LABEL)
        count = max(1, len(analysis.frames))
        max_index = max(0, count - 1)
        self.slider_frame.setMaximum(max_index)
        self.spin_frame.setMaximum(max_index)
        self.slider_sample_frame.setMaximum(max_index)
        self._show_cropped_preview_frame(0)
        if analysis.tracking_warning:
            gui_dialogs.warning(
                self,
                _METRIC_ANALYSIS_VIEW_LABEL,
                analysis.tracking_warning,
            )
        self._update_metric_analysis_button_visibility()
        self._refresh_roi_preview_panel()

    def _exit_cropped_preview_mode(self) -> None:
        with self._metric_transition():
            if not self._metric_analysis_view_active:
                self._set_tracking_settings_editable(False)
                self._show_roi_controls_view()
                return
            self._metric_analysis_view_active = False
            self._set_tracking_settings_editable(False)
            self.reset_preview_state(clear_image=False, reset_roi_controls=True)
            self._set_preview_mode_banner(None)
            self._update_metric_analysis_button_visibility()
            if self._base_frame is not None:
                self._sync_sample_frame_ui(self._frame_index, self._total_frames)
                self._refresh_display(keep_roi=True)
            self._sync_scientific_overlay()
            self._sync_workflow_controls()

    def _on_preview_timer_tick(self) -> None:
        if self._preview_mode == "cropped_tracking" and self._cropped_preview is not None:
            count = len(self._cropped_preview.frames)
            if count <= 1:
                self._playback_pause()
                return
            next_index = self._preview_frame_index + 1
            if next_index >= count:
                if self._playback_loop_enabled():
                    next_index = 0
                else:
                    self._playback_pause()
                    return
            self._show_cropped_preview_frame(next_index)
            return
        if self._preview_mode == "full" and self._base_frame is not None:
            total = max(1, int(self._total_frames))
            if total <= 1:
                self._playback_pause()
                return
            next_index = int(self._frame_index) + 1
            if next_index >= total:
                if self._playback_loop_enabled():
                    next_index = 0
                else:
                    self._playback_pause()
                    return
            self._load_frame_index(next_index)
            return
        self._playback_pause()

    def _on_cropped_preview_frame_slider(self, value: int) -> None:
        self._on_sample_frame_slider(value)

    def _metric_analysis_valid_mask(self) -> np.ndarray | None:
        """Crop-local CellRegion ∩ cutoff mask matching the current inspection run."""
        session = self.__dict__.get("_metric_analysis_session")
        if session is not None and getattr(session, "valid_mask", None) is not None:
            return session.valid_mask
        analysis = self.__dict__.get("_cropped_preview")
        if analysis is not None and getattr(analysis, "valid_mask", None) is not None:
            return analysis.valid_mask
        if analysis is None or not getattr(analysis, "frames", None):
            return None
        h, w = analysis.frames[0].shape[:2]
        crop = None
        canvas = self.__dict__.get("canvas")
        if canvas is not None:
            crop = canvas.rect_roi()
        if crop is None or int(crop.width) != w or int(crop.height) != h:
            check = (
                self._validate_current_roi()
                if hasattr(self, "_validate_current_roi")
                else None
            )
            if check is not None and getattr(check, "roi_oriented", None) is not None:
                crop = check.roi_oriented
        if crop is None or int(crop.width) != w or int(crop.height) != h:
            return None
        sid = str(self.__dict__.get("_current_sample_id") or "")
        if sid:
            try:
                saved = self._saved_scientific_valid_mask_for_sample(sid, crop)
                if saved is not None:
                    return saved
            except Exception:
                pass
        cell = self.__dict__.get("_cell_region")
        cutoff = self.__dict__.get("_cutoff_boundary")
        if cell is not None or cutoff is not None:
            try:
                return valid_mask_crop_local(crop, cell_region=cell, cutoff=cutoff)
            except Exception:
                return None
        return None

    def _inspection_mode_has_result(self, mode: str) -> bool:
        """True when the selected Metric Analysis mode has a persisted current result."""
        sid = str(self.__dict__.get("_current_sample_id") or "")
        if mode == INSPECTION_MODE_MANUAL_ORIENTATION:
            cache = None
            session = self.__dict__.get("_metric_analysis_session")
            if session is not None:
                cache = getattr(session, "manual_metric_cache", None)
            if cache is None and sid:
                cache = self._current_manual_metric_cache_for_inspection(sid)
            return bool(cache is not None and cache.is_current)
        if mode == "orientation":
            if sid and self._metric_analysis_media_type(sid) is SampleMediaType.VIDEO:
                session = self.__dict__.get("_metric_analysis_session")
                snapshot = (
                    getattr(session, "video_structural_snapshot", None)
                    if session is not None
                    else None
                )
                if snapshot is None:
                    snapshot = self._current_video_structural_snapshot_for_inspection(
                        sid
                    )
                return bool(
                    snapshot is not None
                    and snapshot.result.scientifically_valid_frame_count > 0
                )
            orientation = self.__dict__.get("_metric_analysis_orientation")
            if orientation is None and sid:
                orientation = load_latest_structural_orientation_result(
                    sid, project_root=self.__dict__.get("_project_root")
                )
                self.__dict__["_metric_analysis_orientation"] = orientation
            return bool(
                orientation is not None
                and getattr(orientation, "has_valid_result", False)
            )
        if mode == "optical_flow":
            if sid and self._optical_flow_stale_by_sample.get(sid):
                return False
            view = (
                self.load_latest_optical_flow_result_for_sample(sid) if sid else None
            )
            return view is not None and str(getattr(view, "status", "")) == "success"
        analysis = self.__dict__.get("_cropped_preview")
        if analysis is None:
            return False
        return int(getattr(analysis, "num_tracks_with_valid_steps", 0) or 0) > 0

    def _show_metric_analysis_mode_empty_state(self, mode: str) -> None:
        block = self.__dict__.get("_metric_analysis_block_message")
        message = str(block) if block else empty_state_message_for_mode(mode)
        if not block and mode == INSPECTION_MODE_MANUAL_ORIENTATION:
            session = self.__dict__.get("_metric_analysis_session")
            cache = getattr(session, "manual_metric_cache", None) if session else None
            if cache is not None and cache.missing_reason:
                message = cache.missing_reason
        canvas = self.__dict__.get("canvas")
        if canvas is not None and hasattr(canvas, "set_empty_state"):
            canvas.set_empty_state(message)
            setter = getattr(canvas, "set_orientation_legend_visible", None)
            if callable(setter):
                setter(False)

    def _show_cropped_preview_frame(self, index: int) -> None:
        mode = str(self._cropped_metric_mode or "template")
        if self.__dict__.get("_metric_analysis_block_message") or (
            not self._inspection_mode_has_result(mode)
        ):
            self._show_metric_analysis_mode_empty_state(mode)
            return
        if self._cropped_preview is None:
            self._show_metric_analysis_mode_empty_state(mode)
            return
        count = len(self._cropped_preview.frames)
        index = max(0, min(index, count - 1))
        mode = str(self._cropped_metric_mode or "template")
        session = self.__dict__.get("_metric_analysis_session")
        if mode == "optical_flow":
            frame = self._cropped_preview.frames[index].copy()
            # Optical Flow inspection always shows the OF overlay.
            arrows = self._get_overlay_arrows_for_frame(index)
            if arrows:
                frame = render_optical_flow_overlay(frame, arrows)
        elif mode in ("orientation", INSPECTION_MODE_MANUAL_ORIENTATION):
            frame = self._cropped_preview.frames[index].copy()
        else:
            frame = render_cropped_tracking_frame(self._cropped_preview, index)
        mask = None
        if session is not None:
            mask = session.valid_mask
        if mask is None and mode != INSPECTION_MODE_MANUAL_ORIENTATION:
            mask = self._metric_analysis_valid_mask()
        if mask is not None and mask.shape == frame.shape[:2]:
            frame = apply_scientific_domain_to_preview(frame, mask)
        orientation = self.__dict__.get("_metric_analysis_orientation")
        if mode == "orientation":
            sid = str(self.__dict__.get("_current_sample_id") or "")
            media = (
                self._metric_analysis_media_type(sid)
                if sid
                else SampleMediaType.IMAGE
            )
            if media is SampleMediaType.VIDEO:
                snapshot = (
                    getattr(session, "video_structural_snapshot", None)
                    if session is not None
                    else None
                )
                source_index = source_frame_index_for_preview_slot(
                    getattr(session, "preview_source_frame_indices", None)
                    if session is not None
                    else None,
                    index,
                )
                overlay = None
                if snapshot is not None and source_index is not None:
                    overlay = overlay_result_for_original_frame(
                        snapshot, source_index
                    )
                if overlay is not None:
                    frame = render_structural_orientation_overlay(frame, overlay)
            else:
                if orientation is None and sid:
                    orientation = load_latest_structural_orientation_result(
                        sid, project_root=self.__dict__.get("_project_root")
                    )
                if orientation is not None and orientation.has_valid_result:
                    frame = render_structural_orientation_overlay(frame, orientation)
        manual_view = None
        if mode == INSPECTION_MODE_MANUAL_ORIENTATION:
            cache = getattr(session, "manual_metric_cache", None) if session else None
            source_index = source_frame_index_for_preview_slot(
                getattr(session, "preview_source_frame_indices", None)
                if session is not None
                else None,
                index,
            )
            if cache is None or source_index is None:
                self._show_metric_analysis_mode_empty_state(mode)
                return
            selected = ALL_FILAMENTS_ID
            combo = self.__dict__.get("combo_manual_metric_filament")
            if combo is not None:
                selected = str(combo.currentData() or ALL_FILAMENTS_ID)
            manual_view = frame_view_for_selection(
                cache,
                source_frame_index=source_index,
                track_id=selected,
            )
            self._update_manual_metric_readout(cache, manual_view)
            if not manual_view.decoded:
                canvas = self.__dict__.get("canvas")
                if canvas is not None and hasattr(canvas, "set_empty_state"):
                    canvas.set_empty_state(manual_view.empty_reason)
                return
            frame = render_manual_metric_overlay(frame, manual_view)
        nucleus_xy = None
        cutoff_y = None
        if mode == INSPECTION_MODE_MANUAL_ORIENTATION:
            cache = getattr(session, "manual_metric_cache", None) if session else None
            if cache is not None and cache.is_current:
                nucleus_xy = cache.nucleus_xy
        elif session is not None:
            nucleus_xy = session.nucleus_xy_crop
            cutoff_y = session.cutoff_y_crop
        else:
            nucleus_xy = getattr(self._cropped_preview, "nucleus_reference_xy_px", None)
            cutoff_y = getattr(self._cropped_preview, "cutoff_y_crop_px", None)
        frame = draw_metric_analysis_guides(
            frame,
            nucleus_xy=nucleus_xy,
            cutoff_y=cutoff_y,
            valid_mask=mask,
            draw_nucleus=mode != "orientation",
        )
        bounds = None
        if session is not None:
            bounds = session.view_bounds
        if bounds is None and mask is not None:
            bounds = analyzed_region_view_bounds(mask)
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            if x1 > x0 and y1 > y0 and (x0, y0, x1, y1) != (
                0,
                0,
                frame.shape[1],
                frame.shape[0],
            ):
                frame = crop_frame_to_view_bounds(frame, bounds)
        self._preview_frame_index = index
        self.canvas.set_preview_frame(frame)
        legend = getattr(self.canvas, "set_orientation_legend_visible", None)
        if callable(legend):
            legend(mode in ("orientation", INSPECTION_MODE_MANUAL_ORIENTATION))
        self.slider_frame.blockSignals(True)
        self.spin_frame.blockSignals(True)
        self.slider_sample_frame.blockSignals(True)
        self.slider_frame.setValue(index)
        self.spin_frame.setValue(index)
        self.slider_sample_frame.setValue(index)
        self.slider_frame.blockSignals(False)
        self.spin_frame.blockSignals(False)
        self.slider_sample_frame.blockSignals(False)
        h, w = frame.shape[:2]
        frame_text = f"Frame {index + 1} / {count}"
        source_index = None
        if mode in ("orientation", INSPECTION_MODE_MANUAL_ORIENTATION) and session is not None:
            source_index = source_frame_index_for_preview_slot(
                getattr(session, "preview_source_frame_indices", None),
                index,
            )
        if source_index is not None and mode == INSPECTION_MODE_MANUAL_ORIENTATION:
            cache = getattr(session, "manual_metric_cache", None) if session else None
            if cache is not None:
                frame_text = manual_metric_scope_label(cache, source_index)
            else:
                frame_text = f"Frame {int(source_index) + 1}"
        elif source_index is not None:
            frame_text = (
                f"Frame {index + 1} / {count} "
                f"(source index {source_index})"
            )
        if hasattr(self, "lbl_sample_frame"):
            self.lbl_sample_frame.setText(frame_text)
        self.lbl_frame_info.setText(
            f"Cropped preview {frame_text} ({w}×{h} px)"
        )

    def _sync_manual_metric_filament_selector(self, cache) -> None:
        combo = self.__dict__.get("combo_manual_metric_filament")
        if combo is None:
            return
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("All filaments", ALL_FILAMENTS_ID)
        if cache is not None and cache.is_current:
            for track_id in cache.track_ids:
                name = cache.names_by_track.get(track_id) or track_id
                color = cache.colors_by_track.get(track_id) or "#4fc3f7"
                combo.addItem(_manual_filament_swatch(color), str(name), track_id)
            selected = str(getattr(cache, "selected_track_id", ALL_FILAMENTS_ID) or "")
            index = combo.findData(selected)
            combo.setCurrentIndex(index if index >= 0 else 0)
        combo.blockSignals(False)

    def _on_manual_metric_filament_changed(self, _index: int) -> None:
        session = self.__dict__.get("_metric_analysis_session")
        cache = getattr(session, "manual_metric_cache", None) if session else None
        combo = self.__dict__.get("combo_manual_metric_filament")
        if cache is not None and combo is not None:
            cache.selected_track_id = str(combo.currentData() or ALL_FILAMENTS_ID)
        if (
            str(self.__dict__.get("_cropped_metric_mode") or "")
            == INSPECTION_MODE_MANUAL_ORIENTATION
            and self.__dict__.get("_cropped_preview") is not None
        ):
            self._show_cropped_preview_frame(
                int(self.__dict__.get("_preview_frame_index") or 0)
            )

    def _update_manual_metric_readout(self, cache, view) -> None:
        scope_label = self.__dict__.get("lbl_manual_metric_scope")
        median_label = self.__dict__.get("lbl_manual_metric_median")
        count_label = self.__dict__.get("lbl_manual_metric_count")
        reason_label = self.__dict__.get("lbl_manual_metric_reason")
        selected = str(getattr(cache, "selected_track_id", ALL_FILAMENTS_ID) or "")
        median_name = "Pooled median" if not selected else "Median"
        if scope_label is not None:
            scope_label.setText(view.scope_label)
        if median_label is not None:
            if view.median_deg is None:
                median_label.setText(f"{median_name} —")
            else:
                median_label.setText(f"{median_name} {view.median_deg:.3f}°")
        if count_label is not None:
            count = int(view.accepted_count)
            noun = "sample" if count == 1 else "samples"
            count_label.setText(f"Accepted {noun} {count}")
        if reason_label is not None:
            reason_label.setText(view.empty_reason)

    def _on_auto_suggest_roi(self) -> None:
        self._ensure_cell_first_setup(persist=True, regenerate_cell=False)

    def _validate_current_roi(self) -> RoiValidationResult:
        if self._base_frame is None:
            return RoiValidationResult(False, "No frame loaded. Select a sample first.")
        roi = self.canvas.rect_roi()
        if roi is None and self._project_root is not None and self._current_sample:
            ann = get_sample_annotation(
                self._project_root, str(self._current_sample["sample_id"])
            )
            if ann:
                _, roi = annotation_from_legacy(ann)
        if roi is None:
            return RoiValidationResult(
                False,
                "Please draw or load a rectangular ROI before previewing "
                "the cropped region.",
            )
        return validate_roi_for_sample(
            roi,
            base_frame=self._base_frame,
            orientation=self._orientation,
        )

    def _annotation_source_for_save(self) -> str:
        src = str(self._loaded_annotation_source or "manual")
        if self._roi_user_adjusted:
            if src in ("auto_suggested", "auto_suggested_adjusted"):
                return "auto_suggested_adjusted"
            if src in ("propagated", "propagated_adjusted"):
                return "propagated_adjusted"
            if src != "manual":
                return "propagated_adjusted"
        return src if src else "manual"

    def _suggestion_method_for_save(self) -> str | None:
        src = self._annotation_source_for_save()
        if src.startswith("auto_suggested"):
            return "f_actin_signal"
        return None

    def _current_annotation_dict(
        self, *, status: str, require_roi: bool = True
    ) -> dict[str, Any]:
        assert self._current_sample is not None and self._base_frame is not None
        oriented = self._oriented_frame()
        assert oriented is not None
        oh, ow = oriented.shape[:2]
        bh, bw = self._base_frame.shape[:2]
        roi_oriented = None
        roi_original = None
        if require_roi or self.canvas.rect_roi() is not None:
            check = self._validate_current_roi()
            if not check.ok:
                if require_roi:
                    raise ValueError(check.message)
            else:
                assert check.roi_oriented is not None and check.roi_original is not None
                roi_oriented = check.roi_oriented.clamp(ow, oh)
                roi_original = check.roi_original.clamp(bw, bh)
        if require_roi and roi_oriented is None:
            raise ValueError(
                "Please draw or load a rectangular ROI before previewing "
                "the cropped region."
            )
        ann_src = self._annotation_source_for_save()
        review = str(self._current_sample.get("review_status", "approved"))
        requires_review = status == STATUS_ROI_PROPAGATED
        if status == STATUS_ROI_MARKED and ann_src.startswith("auto_suggested"):
            review = "pending"
            requires_review = True
        elif status == STATUS_ROI_MARKED and ann_src.startswith("propagated"):
            review = "pending"
            requires_review = True
        roi_method = (
            "f_actin_signal_suggestion"
            if ann_src.startswith("auto_suggested")
            else "manual_rectangle"
        )
        ann = build_sample_annotation(
            sample_id=str(self._current_sample["sample_id"]),
            group=str(self._current_sample["group"]),
            batch_name=str(self._current_sample.get("batch_name", "")),
            batch_id=str(self._current_sample.get("batch_id", "")),
            original_file=str(self._current_sample["original_filename"]),
            stored_raw_path=str(self._current_sample["stored_path"]),
            reference_frame_index=self._reference_frame_index,
            orientation=self._orientation,
            roi=roi_oriented,
            roi_original=roi_original,
            original_dimensions={"width": bw, "height": bh},
            oriented_dimensions={"width": ow, "height": oh},
            notes=self._loaded_sample_notes.strip(),
            annotation_source=ann_src,
            suggestion_method=self._suggestion_method_for_save(),
            roi_method=roi_method,
            segmentation_method="manual",
            segmentation_parameters={},
            status=status,
            requires_review=requires_review,
            review_status=review if requires_review else "approved",
            nucleus_reference=self._nucleus_reference,
            cutoff_boundary=self._cutoff_boundary,
            cutoff_cleared=bool(self.__dict__.get("_cutoff_intentionally_cleared"))
            and self._cutoff_boundary is None,
            cell_region=self._cell_region,
            timing=self.__dict__.get("_timing"),
            scientific_calibration=self._current_scientific_calibration(),
            cell_boundary_sensitivity=clamp_cell_boundary_sensitivity(
                self.__dict__.get("_cell_boundary_sensitivity")
            ),
            cell_detection_parameters=detection_parameters_payload(
                self.__dict__.get("_cell_boundary_sensitivity")
            ),
        )
        previous = None
        project_root = self.__dict__.get("_project_root")
        current_sample = self.__dict__.get("_current_sample")
        if project_root is not None and current_sample is not None:
            previous = get_sample_annotation(
                project_root, str(current_sample["sample_id"])
            )
        previously_approved = bool(
            previous
            and str(previous.get("review_status", "")).strip().lower() == "approved"
            and not previous.get("requires_review")
        )
        force_pending = bool(self.__dict__.get("_force_pending_review"))
        needs_review_source = status == STATUS_ROI_PROPAGATED or (
            status == STATUS_ROI_MARKED
            and (
                str(ann.get("annotation_source", "")).startswith("auto_suggested")
                or str(ann.get("annotation_source", "")).startswith("propagated")
            )
        )
        if force_pending or (needs_review_source and not previously_approved):
            ann["review_status"] = "pending"
            ann["requires_review"] = True
        elif previously_approved and needs_review_source:
            ann["review_status"] = "approved"
            ann["requires_review"] = False
        return preserve_manual_measurement_settings(ann, previous)

    def _process_kwargs_from_sample(self) -> dict[str, Any]:
        assert self._current_sample is not None
        try:
            batch_number = int(self._current_sample.get("batch_number", 1) or 1)
        except ValueError:
            batch_number = 1
        is_video = str(self._current_sample.get("is_video", "")).lower() == "true"
        return {
            "batch_number": batch_number,
            "final_export_name": str(
                self._current_sample.get("final_export_name", "")
            ).strip(),
            "is_video": is_video,
        }

    def _confirm_overwrite(self, paths: list[Path]) -> bool:
        existing = [p for p in paths if p.exists()]
        if not existing:
            return True
        names = "\n".join(f"  • {p.name}" for p in existing[:5])
        if len(existing) > 5:
            names += f"\n  … +{len(existing) - 5} more"
        reply = QMessageBox.question(
            self,
            "Overwrite Outputs?",
            f"The following processed file(s) already exist:\n{names}\n\nOverwrite?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _confirm_pending_export(self, ann: dict[str, Any]) -> bool:
        if str(ann.get("review_status", "")) != "pending" and not ann.get(
            "requires_review"
        ):
            return True
        reply = QMessageBox.warning(
            self,
            "ROI Pending Review",
            "This ROI is marked pending review (e.g. propagated annotation). "
            "Export anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _on_process_sample(self) -> None:
        if self._project_root is None or self._current_sample is None:
            return
        try:
            ann = self._current_annotation_dict(status=STATUS_ROI_MARKED)
        except ValueError as e:
            QMessageBox.warning(self, "Export ROI", str(e))
            return
        if not self._confirm_pending_export(ann):
            return
        path = self._sample_file_path()
        if path is None or not path.exists():
            QMessageBox.warning(self, "Export ROI", "Imported video not found for this sample.")
            return
        if is_wip_sample_path(path):
            QMessageBox.information(
                self,
                "Unsupported",
                "Raw or 3D formats are not supported in the 2D crop workflow.",
            )
            return
        sid = str(self._current_sample["sample_id"])
        pk = self._process_kwargs_from_sample()
        if not pk["final_export_name"]:
            QMessageBox.warning(self, "Export ROI", "Export name is missing.")
            return
        check = self._validate_current_roi()
        assert check.roi_oriented is not None and check.roi_original is not None
        out_paths = list_output_paths_for_export(
            self._project_root,
            str(self._current_sample["group"]),
            str(self._current_sample.get("batch_name", "")),
            pk["final_export_name"],
            pk["is_video"],
        )
        if not self._confirm_overwrite(out_paths):
            return
        try:
            result = process_sample_roi(
                root=self._project_root,
                sample_row=self._current_sample,
                annotation=ann,
                source_path=path,
                orientation=self._orientation,
                roi_oriented=check.roi_oriented,
                roi_original=check.roi_original,
                overwrite=True,
                export_frames=False,
            )
            ann = merge_processed_into_annotation(ann, result)
            ann.update(result.get("export_metadata", {}))
            save_sample_crop_annotation(
                self._project_root / METADATA_DIR / CROP_METADATA_JSON, sid, ann
            )
            update_samples_csv(
                self._project_root / METADATA_DIR / SAMPLES_CSV,
                {
                    "sample_id": sid,
                    "processing_status": STATUS_PROCESSED,
                    "review_status": "approved",
                },
            )
            self._refresh_sample_list()
            QMessageBox.information(
                self,
                "Export Complete",
                f"Exported {result['frame_count']} frame(s) to:\n{result.get('output_file')}",
            )
        except FileExistsError as e:
            QMessageBox.warning(self, "Export ROI", str(e))
        except (MediaLoadError, OSError, ValueError) as e:
            QMessageBox.critical(self, "Export Failed", str(e))

    def _on_propagate_batch(self) -> None:
        if self._project_root is None or self._current_sample is None:
            return
        if self.canvas.rect_roi() is None:
            QMessageBox.warning(
                self,
                "Propagate",
                "Set orientation and ROI on the source sample first.",
            )
            return
        group = str(self._current_sample["group"])
        batch_name = str(self._current_sample.get("batch_name", ""))
        if not batch_name:
            QMessageBox.warning(
                self,
                "Propagate",
                "Current sample has no sample label in metadata. Re-import or migrate project.",
            )
            return
        dlg = PropagateDialog(self, group, batch_name)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        source_ann = self._current_annotation_dict(status=STATUS_ROI_MARKED)
        source_id = source_ann["sample_id"]
        scope = dlg.scope_key()
        selected = None
        if scope == SCOPE_SELECTED:
            selected = self.selected_sample_ids()
            if not selected:
                gui_dialogs.warning(self, "Propagate", "Select target samples in the list.")
                return
        targets = resolve_propagation_targets(
            self._project_root, source_id, scope, selected
        )
        if not targets:
            gui_dialogs.information(self, "Propagate", "No target samples for this scope.")
            return
        crop_data = load_crop_metadata(self._project_root / METADATA_DIR / CROP_METADATA_JSON)
        src_orient = source_ann.get("oriented_dimensions", {})
        src_w, src_h = int(src_orient.get("width", 0)), int(src_orient.get("height", 0))
        dim_warnings: list[str] = []
        to_write: list[dict] = []
        skipped = 0
        protected_skipped = 0
        for tgt in targets:
            tid = str(tgt["sample_id"])
            existing = crop_data.get("samples", {}).get(tid)
            tgt_status = str(tgt.get("processing_status", ""))
            if annotation_is_protected(tgt_status) or (
                existing and annotation_is_protected(str(existing.get("status", "")))
            ):
                protected_skipped += 1
                continue
            if existing and not dlg.overwrite():
                skipped += 1
                continue
            try:
                ann = propagate_annotation(
                    self._project_root,
                    source_ann,
                    tgt,
                    scaling_method=dlg.scaling_method(),
                )
                tgt_o = ann.get("oriented_dimensions", {})
                tw, th = int(tgt_o.get("width", 0)), int(tgt_o.get("height", 0))
                if src_w and src_h and (tw != src_w or th != src_h):
                    dim_warnings.append(
                        f"{tid}: {src_w}×{src_h} → {tw}×{th} ({dlg.scaling_method()})"
                    )
                to_write.append(ann)
            except (MediaLoadError, ValueError) as e:
                gui_dialogs.warning(self, "Propagate", f"Skipped {tid}: {e}")
        if not to_write:
            QMessageBox.information(
                self,
                "Propagate",
                f"No annotations written ({skipped} skipped).",
            )
            return
        if dim_warnings and dlg.scaling_method() == "same_coordinates":
            preview = "\n".join(dim_warnings[:6])
            if len(dim_warnings) > 6:
                preview += f"\n… +{len(dim_warnings) - 6} more"
            reply = QMessageBox.warning(
                self,
                "Dimension Mismatch",
                "Some targets differ in size from the source. "
                "Using the same pixel coordinates may place the ROI incorrectly.\n\n"
                f"{preview}\n\nContinue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        save_propagated_annotations(self._project_root, to_write)
        samples_path = self._project_root / METADATA_DIR / SAMPLES_CSV
        for ann in to_write:
            update_samples_csv(
                samples_path,
                {
                    "sample_id": ann["sample_id"],
                    "processing_status": STATUS_ROI_PROPAGATED,
                },
            )
        self._refresh_sample_list()
        QMessageBox.information(
            self,
            "Propagate",
            f"Propagated to {len(to_write)} sample(s). "
            f"{skipped} skipped (existing annotations). "
            f"{protected_skipped} skipped (approved/processed). "
            "Review and adjust each propagated ROI as needed.",
        )

    def _on_process_approved_batch(self) -> None:
        if self._project_root is None or self._current_sample is None:
            return
        group = str(self._current_sample["group"])
        batch_name = sanitize_batch_name(str(self._current_sample.get("batch_name", "")))
        sample_label = display_sample_label(
            int(self._current_sample.get("batch_number", 1) or 1),
            batch_name,
        )
        approved, skipped, _ = process_batch_approved_rois(
            root=self._project_root,
            group=group,
            batch_name=batch_name,
            overwrite=False,
            export_frames=False,
        )
        pre_skipped = len(skipped)
        if not approved:
            QMessageBox.information(
                self,
                "Sample Export",
                f"No ROI-marked data ready in {group} / {sample_label}.\n"
                f"Skipped (not marked or missing ROI): {pre_skipped}",
            )
            return
        reply = QMessageBox.question(
            self,
            "Process Marked ROIs in Sample",
            f"Condition Group: {group}\n"
            f"Sample: {sample_label}\n\n"
            f"Samples to export: {len(approved)}\n"
            f"Samples skipped: {pre_skipped}\n\n"
            "Only ROI-marked samples will be exported. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        all_out: list[Path] = []
        df = pd.read_csv(
            self._project_root / METADATA_DIR / SAMPLES_CSV,
            dtype=str,
            keep_default_na=False,
        )
        for sid in approved:
            row = df[df["sample_id"] == sid].iloc[0].to_dict()
            final_name = str(row.get("final_export_name", "")).strip()
            is_video = str(row.get("is_video", "")).lower() == "true"
            if final_name:
                all_out.extend(
                    list_output_paths_for_export(
                        self._project_root,
                        group,
                        batch_name,
                        final_name,
                        is_video,
                    )
                )
        if not self._confirm_overwrite(all_out):
            return
        _, _, report = process_batch_approved_rois(
            root=self._project_root,
            group=group,
            batch_name=batch_name,
            overwrite=True,
            export_frames=False,
        )
        self._refresh_sample_list()
        err_preview = ""
        if report.errors:
            err_preview = "\n\nIssues:\n" + "\n".join(report.errors[:8])
            if len(report.errors) > 8:
                err_preview += f"\n… +{len(report.errors) - 8} more"
        QMessageBox.information(
            self,
            "Sample Export Complete",
            f"Successful exports: {report.processed}\n"
            f"Failed: {report.failed}\n"
            f"Skipped: {pre_skipped + report.skipped}"
            f"{err_preview}",
        )

    def _tree_item_meta(self, item: QTreeWidgetItem | None) -> dict[str, Any] | None:
        if item is None:
            return None
        data = item.data(0, Qt.ItemDataRole.UserRole)
        return data if isinstance(data, dict) else None

    @staticmethod
    def _is_sample_tree_item(item: QTreeWidgetItem | None) -> bool:
        if item is None:
            return False
        data = item.data(0, Qt.ItemDataRole.UserRole)
        return isinstance(data, dict) and data.get("item_type") == ITEM_TYPE_SAMPLE

    def _iter_explorer_tree_items(self) -> list[QTreeWidgetItem]:
        items: list[QTreeWidgetItem] = []

        def walk(parent: QTreeWidgetItem) -> None:
            for idx in range(parent.childCount()):
                child = parent.child(idx)
                items.append(child)
                walk(child)

        for top_idx in range(self.tree_samples.topLevelItemCount()):
            top = self.tree_samples.topLevelItem(top_idx)
            if top is not None:
                items.append(top)
                walk(top)
        return items

    def _iter_sample_tree_items(self) -> list[QTreeWidgetItem]:
        return [
            item
            for item in self._iter_explorer_tree_items()
            if self._is_sample_tree_item(item)
        ]

    def _find_sample_tree_item(self, sample_id: str) -> QTreeWidgetItem | None:
        target = str(sample_id)
        for item in self._iter_sample_tree_items():
            meta = self._tree_item_meta(item)
            if meta and str(meta.get("sample_id", "")) == target:
                return item
        return None

    def _selected_condition_group_id_from_tree(self) -> str | None:
        item = self.tree_samples.currentItem()
        if item is None:
            return None
        meta = self._tree_item_meta(item)
        gid = tree_item_condition_group_id(meta)
        if gid:
            return gid
        parent = item.parent()
        while parent is not None:
            meta = self._tree_item_meta(parent)
            gid = tree_item_condition_group_id(meta)
            if gid:
                return gid
            parent = parent.parent()
        return None

    def _sync_combo_from_tree_selection(self) -> None:
        gid = self._selected_condition_group_id_from_tree()
        if gid and self._project_root is not None:
            self._refresh_condition_group_combo(select=gid)
            self._set_last_import_breed(gid)

    def _item_condition_group_id(self, item: QTreeWidgetItem | None) -> str | None:
        return tree_item_condition_group_id(self._tree_item_meta(item))

    def _item_sample_id(self, item: QTreeWidgetItem | None) -> str | None:
        return tree_item_sample_id(self._tree_item_meta(item))

    def selected_sample_ids(self) -> list[str]:
        ids: list[str] = []
        for item in self.tree_samples.selectedItems():
            sid = self._item_sample_id(item)
            if sid:
                ids.append(sid)
        return ids

    def selected_sample_ids_in_single_condition_group(self) -> list[str]:
        """Sample IDs when Explorer selection is multi-select within one Condition Group."""
        sample_ids = self.selected_sample_ids()
        if not sample_ids:
            return []
        group_ids = {
            gid
            for item in self.tree_samples.selectedItems()
            if (gid := self._item_condition_group_id(item))
        }
        if len(group_ids) != 1:
            return []
        return sample_ids

    def _sample_ids_for_explorer_group_item(
        self,
        group_item: QTreeWidgetItem,
        *,
        condition_group_id: str | None = None,
    ) -> list[str]:
        """Real child Sample IDs under a Condition Group row, in Explorer order."""
        gid = str(condition_group_id or "").strip() or None
        ids: list[str] = []
        seen: set[str] = set()
        for index in range(group_item.childCount()):
            child = group_item.child(index)
            meta = self._tree_item_meta(child)
            if not meta or meta.get("item_type") != ITEM_TYPE_SAMPLE:
                continue
            if gid is not None:
                child_gid = tree_item_condition_group_id(meta)
                if child_gid and child_gid != gid:
                    continue
            sid = str(meta.get("sample_id", "")).strip()
            if not sid or sid in seen:
                continue
            seen.add(sid)
            ids.append(sid)
        return ids

    def _sample_ids_for_condition_group_from_project(
        self, condition_group_id: str
    ) -> list[str]:
        """Authoritative child Sample IDs for a Condition Group from workspace metadata."""
        project_root = self._workspace_project_root()
        if project_root is None:
            return []
        gid = str(condition_group_id).strip()
        if not gid:
            return []
        df = load_samples_csv(project_root / METADATA_DIR / SAMPLES_CSV)
        if df.empty:
            return []
        ids: list[str] = []
        seen: set[str] = set()
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            if row_condition_group_id(row_dict) != gid:
                continue
            sid = str(row_dict.get("sample_id", "")).strip()
            if not sid or sid in seen:
                continue
            seen.add(sid)
            ids.append(sid)
        return ids

    def _order_sample_ids_for_condition_group(
        self,
        condition_group_id: str,
        project_ids: list[str],
        *,
        group_item: QTreeWidgetItem | None = None,
    ) -> list[str]:
        """Merge project Sample IDs with Explorer tree order."""
        if not project_ids:
            return []
        project_set = set(project_ids)
        tree_ids: list[str] = []
        gid = str(condition_group_id).strip()
        if group_item is not None:
            tree_ids = self._sample_ids_for_explorer_group_item(
                group_item,
                condition_group_id=gid,
            )
        elif gid and getattr(self, "tree_samples", None) is not None:
            for index in range(self.tree_samples.topLevelItemCount()):
                top = self.tree_samples.topLevelItem(index)
                meta = self._tree_item_meta(top)
                if (
                    meta
                    and meta.get("item_type") == ITEM_TYPE_CONDITION_GROUP
                    and str(meta.get("condition_group_id", "")).strip() == gid
                ):
                    tree_ids = self._sample_ids_for_explorer_group_item(
                        top,
                        condition_group_id=gid,
                    )
                    break

        ordered: list[str] = []
        seen: set[str] = set()
        for sid in tree_ids:
            if sid in project_set and sid not in seen:
                seen.add(sid)
                ordered.append(sid)
        for sid in project_ids:
            if sid not in seen:
                seen.add(sid)
                ordered.append(sid)
        return ordered

    def sample_ids_for_condition_group(
        self,
        condition_group_id: str,
        *,
        group_item: QTreeWidgetItem | None = None,
    ) -> list[str]:
        """Return real child Sample IDs for a Condition Group in Explorer order."""
        gid = str(condition_group_id).strip()
        if not gid:
            return []
        project_root = self._workspace_project_root()
        if project_root is None:
            if group_item is not None:
                return self._sample_ids_for_explorer_group_item(
                    group_item,
                    condition_group_id=gid,
                )
            return []
        project_ids = self._sample_ids_for_condition_group_from_project(gid)
        return self._order_sample_ids_for_condition_group(
            gid,
            project_ids,
            group_item=group_item,
        )

    def _add_blocked_run_metrics_menu_note(
        self,
        menu: QMenu,
        run_action,
        missing_names: list[str],
    ) -> None:
        run_action.setEnabled(False)
        run_action.setToolTip(format_missing_roi_tooltip_for_samples(missing_names))
        note_action = menu.addAction(
            format_missing_roi_menu_note_for_samples(missing_names)
        )
        note_action.setEnabled(False)

    def _normalize_explorer_selection(self) -> None:
        if self._normalizing_explorer_selection:
            return
        selected = self.tree_samples.selectedItems()
        keep, normalized = normalize_explorer_tree_selection(
            selected,
            current_item=self.tree_samples.currentItem(),
        )
        if not normalized:
            return

        previous_sample_id = self._current_sample_id
        self._normalizing_explorer_selection = True
        load_after: QTreeWidgetItem | None = None
        try:
            self.tree_samples.blockSignals(True)
            selection_model = self.tree_samples.selectionModel()
            if selection_model is not None:
                selection_model.clearSelection()
                for item in keep:
                    selection_model.select(
                        self.tree_samples.indexFromItem(item),
                        QItemSelectionModel.SelectionFlag.Select,
                    )
            current = self.tree_samples.currentItem()
            if current is not None and current not in keep and keep:
                self.tree_samples.setCurrentItem(keep[0])
                current = keep[0]
            elif keep:
                current = self.tree_samples.currentItem()
            if (
                current is not None
                and self._is_sample_tree_item(current)
                and self._item_sample_id(current) != previous_sample_id
            ):
                load_after = current
        finally:
            self.tree_samples.blockSignals(False)
            self._normalizing_explorer_selection = False

        if load_after is not None:
            self._load_sample_from_tree_item(load_after)


    def _on_explorer_item_selection_changed(self) -> None:
        self._normalize_explorer_selection()

    # --- Project / import (unchanged core) ---

    def _load_project(self, root: Path, status_msg: str) -> None:
        try:
            self._close_measurement_inspectors()
            root = Path(root).resolve()
            if not is_valid_project(root):
                create_project_structure(root)
            migrate_workspace_schema(root)
            repair_batch_registry(root)
            self._release_metric_preview_reuse()
            self._project_root = root
            saved_breed = get_last_import_breed(root)
            if saved_breed:
                self._last_import_breed = saved_breed
            add_recent(root, root)
            self._refresh_recent_menu()
            self._update_workspace_label()
            self._set_active_sample(None)
            self.reset_preview_state(
                clear_image=True,
                placeholder=self._SELECT_SAMPLE_HINT,
            )
            self._refresh_condition_group_combo()
            self._refresh_sample_list()
        except OSError as e:
            gui_dialogs.critical(self, "Project Error", str(e))

    def _set_last_import_breed(self, breed: str | None) -> None:
        if not breed or self._project_root is None:
            return
        if not condition_group_exists(self._project_root, breed):
            return
        self._last_import_breed = breed
        set_last_import_breed(self._project_root, breed)

    def _current_condition_group(self) -> str | None:
        """Return the selected stable condition_group_id, if any."""
        if self._project_root is None:
            return None
        from_tree = self._selected_condition_group_id_from_tree()
        if from_tree:
            resolved = resolve_condition_group_id(self._project_root, from_tree)
            if resolved:
                return resolved
        data = self.combo_filter_group.currentData()
        if isinstance(data, str) and data.strip():
            return resolve_condition_group_id(self._project_root, data)
        text = self.combo_filter_group.currentText().strip()
        if not text or text.startswith("("):
            return None
        return resolve_condition_group_id(self._project_root, text)

    def _refresh_condition_group_combo(self, *, select: str | None = None) -> None:
        if self._project_root is None:
            self.combo_filter_group.blockSignals(True)
            self.combo_filter_group.clear()
            self.combo_filter_group.blockSignals(False)
            return
        records = list_condition_group_records(self._project_root)
        preferred = select or self.combo_filter_group.currentData()
        if not preferred and self._last_import_breed:
            preferred = self._last_import_breed
        self.combo_filter_group.blockSignals(True)
        self.combo_filter_group.clear()
        if records:
            for record in records:
                self.combo_filter_group.addItem(record.name, record.id)
            idx = -1
            if preferred:
                idx = self.combo_filter_group.findData(preferred)
                if idx < 0:
                    resolved = resolve_condition_group_id(
                        self._project_root, str(preferred)
                    )
                    if resolved:
                        idx = self.combo_filter_group.findData(resolved)
            if idx >= 0:
                self.combo_filter_group.setCurrentIndex(idx)
            else:
                self.combo_filter_group.setCurrentIndex(0)
        else:
            self.combo_filter_group.addItem(
                "(create a Condition Group first)",
                "",
            )
            self.combo_filter_group.setCurrentIndex(0)
        self.combo_filter_group.blockSignals(False)

    def _on_create_condition_group(self) -> None:
        if self._require_project_root() is None:
            return
        name, ok = QInputDialog.getText(
            self,
            "New Condition Group",
            "Condition Group name:",
        )
        if not ok:
            return
        try:
            record = create_condition_group(self._project_root, name)
        except ValueError as exc:
            gui_dialogs.warning(self, "New Condition Group", str(exc))
            return
        self._refresh_condition_group_combo(select=record.id)
        self._refresh_sample_list()

    def _on_rename_condition_group(self) -> None:
        if self._project_root is None:
            return
        current = self._current_condition_group()
        if not current:
            QMessageBox.information(
                self,
                "Rename Condition Group",
                "Create or select a Condition Group first.",
            )
            return
        current_name = get_condition_group_name(self._project_root, current)
        new_name, ok = QInputDialog.getText(
            self,
            "Rename Condition Group",
            "New name:",
            text=current_name,
        )
        if not ok or not new_name.strip():
            return
        try:
            renamed = rename_condition_group(
                self._project_root, current, new_name.strip()
            )
        except (ValueError, OSError) as exc:
            gui_dialogs.warning(self, "Rename Condition Group", str(exc))
            return
        self._set_last_import_breed(current)
        self._refresh_condition_group_combo(select=current)
        self._refresh_sample_list()
        self._refresh_analysis_if_visible()
        self.update_tracking_result_panel()

    def _on_delete_condition_group(self) -> None:
        if self._project_root is None:
            return
        current = self._current_condition_group()
        if not current:
            QMessageBox.information(
                self,
                "Delete Condition Group",
                "Create or select a Condition Group first.",
            )
            return
        if condition_group_has_samples(self._project_root, current):
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.NoIcon)
            box.setWindowTitle("Condition Group Not Empty")
            box.setText("Delete the Samples in this Condition Group first.")
            box.setStandardButtons(QMessageBox.StandardButton.Ok)
            box.exec()
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.NoIcon)
        box.setWindowTitle("Delete Condition Group")
        box.setText("Delete this empty Condition Group?")
        delete_btn = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        cancel_btn = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel_btn)
        box.exec()
        if box.clickedButton() is not delete_btn:
            return
        try:
            delete_empty_condition_group(self._project_root, current)
        except ValueError as exc:
            gui_dialogs.warning(self, "Delete Condition Group", str(exc))
            return
        current_name = get_condition_group_name(self._project_root, current)
        self._refresh_condition_group_combo()
        self._refresh_sample_list()
        self._refresh_analysis_if_visible()

    def _on_filter_group_changed(self) -> None:
        """Legacy hook; filter combo is hidden — tree drives group selection."""
        group = self._current_condition_group()
        if group:
            self._set_last_import_breed(group)

    def _after_import_refresh(
            self,
        *,
        group: str | None = None,
        batch_name: str | None = None,
    ) -> None:
        if group and condition_group_exists(self._project_root, group):
            self.combo_filter_group.blockSignals(True)
            idx = self.combo_filter_group.findData(group)
            if idx < 0:
                idx = self.combo_filter_group.findText(group)
            if idx >= 0:
                self.combo_filter_group.setCurrentIndex(idx)
            self.combo_filter_group.blockSignals(False)
            self._set_last_import_breed(group)
        self._refresh_sample_list()
        if group and batch_name:
            self._select_first_video_in_batch(group, batch_name)

    def _select_first_video_in_batch(self, group: str, batch_name: str) -> None:
        safe = sanitize_batch_name(batch_name)
        for item in self._iter_sample_tree_items():
            meta = self._tree_item_meta(item)
            if not meta:
                continue
            if str(meta.get("group")) != group:
                continue
            if sanitize_batch_name(str(meta.get("batch_name", ""))) != safe:
                continue
            self.tree_samples.setCurrentItem(item)
            return
        for item in self._iter_explorer_tree_items():
            meta = self._tree_item_meta(item)
            if not meta or meta.get("item_type") != ITEM_TYPE_EMPTY_SAMPLE:
                continue
            if str(meta.get("group")) != group:
                continue
            if sanitize_batch_name(str(meta.get("batch_name", ""))) != safe:
                continue
            self.tree_samples.setCurrentItem(item)
            return

    def _ensure_filter_group_valid(self) -> str:
        """Return the selected Condition Group name, or empty when none exist."""
        group = self._current_condition_group()
        return group or ""

    def _selected_batch_record(self) -> dict[str, str] | None:
        if self._project_root is None:
            return None
        group = self._ensure_filter_group_valid()
        name = self._context_batch_name(group)
        if not name:
            return None
        return get_batch_by_name(self._project_root, group, name)

    @staticmethod
    def _batch_list_header_text(
        root: Path | None, group_id: str, batch: dict[str, Any]
    ) -> str:
        num = int(batch.get("batch_number", 1) or 1)
        name = str(batch.get("batch_name", "")).strip()
        sample_label = display_sample_label(num, name)
        group_label = (
            get_condition_group_name(root, group_id) if root is not None else group_id
        )
        if sanitize_batch_name(name) == sanitize_batch_name(display_batch_name(num)):
            return f"──── {group_label} / {sample_label} ────"
        return f"──── {group_label} / {sample_label}: {name} ────"

    def _context_batch_name(self, group: str | None = None) -> str | None:
        """Sample name for menu actions: current data file's sample, or ask if ambiguous."""
        if self._project_root is None:
            return None
        group = group or self._ensure_filter_group_valid()
        if self._current_sample and str(self._current_sample.get("group")) == group:
            name = str(self._current_sample.get("batch_name", "")).strip()
            if name:
                return name
        batches = list_batches(self._project_root, group)
        if not batches:
            return None
        if len(batches) == 1:
            return str(batches[0]["batch_name"])
        labels = [self._batch_list_header_text(self._project_root, group, b) for b in batches]
        names = [str(b["batch_name"]) for b in batches]
        picked, ok = QInputDialog.getItem(
            self,
            "Select Sample",
            f"Choose a sample in {group}:",
            labels,
            0,
            False,
        )
        if not ok or not picked:
            return None
        idx = labels.index(picked)
        return names[idx]

    def _pick_batch_name_to_rename(self, group: str) -> str | None:
        batches = list_batches(self._project_root, group) if self._project_root else []
        if not batches:
            gui_dialogs.information(
                self, "Rename Sample", "No samples exist for this condition group."
            )
            return None
        labels = [self._batch_list_header_text(self._project_root, group, b) for b in batches]
        names = [str(b["batch_name"]) for b in batches]
        picked, ok = QInputDialog.getItem(
            self,
            "Rename Sample",
            f"Sample to rename in {group}:",
            labels,
            0,
            False,
        )
        if not ok or not picked:
            return None
        return names[labels.index(picked)]

    def _import_media_files_into_group(
        self,
        breed: str,
        sources: list[Path],
        *,
        dialog_title: str = "Add Sample",
    ) -> list:
        """Canonical multi-file import into one Condition Group (picker or drop)."""
        if self._project_root is None or not sources:
            return []
        self._last_import_dir = sources[0].parent
        breadcrumb(
            "gui.import_media: selected",
            count=len(sources),
            first=str(sources[0]),
            group=breed,
        )
        results = create_samples_from_data_files(self._project_root, breed, sources)
        successes = [r for r in results if r.succeeded]
        failures = [r for r in results if r.error]
        if not successes:
            summary = format_sample_import_summary(results, total_selected=len(sources))
            breadcrumb("gui.import_media: all failed", count=len(failures))
            gui_dialogs.warning(self, dialog_title, summary)
            return results
        breadcrumb(
            "gui.import_media: create returned, refreshing UI",
            succeeded=len(successes),
            failed=len(failures),
        )
        first = successes[0]
        batch = first.batch
        assert batch is not None
        self._set_last_import_breed(breed)
        if self._current_condition_group() != breed:
            self._refresh_condition_group_combo(select=breed)
        if self._preview_mode == "cropped_tracking":
            self.reset_preview_state(clear_image=True)
        self._after_import_refresh(group=breed, batch_name=str(batch["batch_name"]))
        for result in successes:
            if result.batch is not None:
                self._auto_suggest_roi_for_new_sample(
                    str(result.batch.get("sample_id", ""))
                )
        self._refresh_analysis_if_visible()
        if failures:
            summary = format_sample_import_summary(results, total_selected=len(sources))
            gui_dialogs.warning(self, dialog_title, summary)
        return results

    def _on_explorer_external_files_dropped(
        self, condition_group_id: str, paths: list
    ) -> None:
        """Import dropped files into the drop-target Condition Group."""
        if self._require_project_root() is None:
            return
        breed = str(condition_group_id or "").strip()
        if not breed:
            return
        sources = [Path(p) for p in paths]
        self._import_media_files_into_group(
            breed, sources, dialog_title="Import Files"
        )

    def _on_add_sample(self, group: str | None = None) -> None:
        if self._require_project_root() is None:
            return
        breed = group or self._current_condition_group()
        if not breed:
            QMessageBox.information(
                self,
                "Add Sample",
                "Create a Condition Group before adding Samples.",
            )
            return
        path_strs, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Sample",
            str(self._default_import_dir()),
            DATA_IMPORT_FILTER,
        )
        if not path_strs:
            return
        sources = [Path(p) for p in path_strs]
        self._import_media_files_into_group(breed, sources, dialog_title="Add Sample")

    def _auto_suggest_roi_for_new_sample(self, sample_id: str) -> None:
        """Persist an auto-suggested ROI for a freshly added Sample.

        ``_after_import_refresh`` already selected the Sample and ran the
        auto-suggestion onto the canvas (when confidence is high enough). Here
        we persist that suggestion so the Sample becomes "Cell boundary set".
        If no ROI was suggested, the Sample stays "Raw".
        """
        if self._project_root is None or self._current_sample is None:
            return
        sid = str(self._current_sample.get("sample_id", "")).strip()
        if not sid or (sample_id and sid != str(sample_id).strip()):
            return
        status = str(self._current_sample.get("processing_status", ""))
        if status not in _ROI_STATUS_UPGRADE_FROM and status != "":
            return
        suggested = self.canvas.rect_roi() is not None and str(
            self._loaded_annotation_source
        ).startswith("auto_suggested")
        if suggested:
            self._autosave_roi(quiet=True)
        else:
            gui_dialogs.warning(
                self,
                "Cell Boundary",
                "Could not auto-suggest an ROI — mark one manually.",
            )
        self._update_metric_freshness_label()

    def _select_sample_header(self, group: str, batch_name: str) -> None:
        safe = sanitize_batch_name(batch_name)
        for item in self._iter_explorer_tree_items():
            meta = self._tree_item_meta(item)
            if not meta:
                continue
            if str(meta.get("group")) != group:
                continue
            if sanitize_batch_name(str(meta.get("batch_name", ""))) != safe:
                continue
            if meta.get("item_type") in (ITEM_TYPE_EMPTY_SAMPLE, ITEM_TYPE_SAMPLE):
                self.tree_samples.setCurrentItem(item)
                return

    def _on_rename_batch(self) -> None:
        if self._project_root is None:
            return
        group = self._ensure_filter_group_valid()
        old = self._pick_batch_name_to_rename(group)
        if not old:
            return
        new_name, ok = QInputDialog.getText(
            self,
            "Rename Sample",
            "New sample name:",
            text=old,
        )
        if not ok or not new_name.strip():
            return
        try:
            rename_batch(self._project_root, group, old, new_name.strip())
            self._refresh_sample_list()
        except (ValueError, OSError) as e:
            gui_dialogs.critical(self, "Rename Sample", str(e))

    def _update_workspace_label(self) -> None:
        if self._project_root is None:
            self.lbl_workspace.setText("—")
            self.lbl_workspace.setToolTip("")
            return
        path = str(self._project_root)
        self.lbl_workspace.setToolTip(path)
        folder_name = explorer_workspace_display_name(self._project_root)
        container_width = 0
        if hasattr(self, "_left_sidebar") and self._left_sidebar.isVisible():
            container_width = self._left_sidebar.width()
        elif hasattr(self, "lbl_workspace"):
            container_width = self.lbl_workspace.width()
        width = explorer_workspace_elide_width(container_width)
        elided = self.lbl_workspace.fontMetrics().elidedText(
            folder_name, Qt.TextElideMode.ElideRight, width
        )
        self.lbl_workspace.setText(elided)

    def _default_import_dir(self) -> Path:
        if self._last_import_dir.exists():
            return self._last_import_dir
        if self._default_source_root.exists():
            return self._default_source_root
        return self._project_root or Path.home()

    def _on_select_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Project folder", str(self._workspace_root)
        )
        if folder:
            self._load_project(Path(folder), "Project loaded")

    def _remember_explorer_group_expansion(self) -> None:
        self._explorer_group_expansion_by_id.update(
            collect_condition_group_expansion_state(self.tree_samples)
        )

    def _explorer_group_has_tree_children(
        self,
        group_id: str,
        df: pd.DataFrame,
    ) -> bool:
        batches = list_batches(self._project_root, group_id)
        group_df = (
            df[df["condition_group_id"].astype(str) == group_id]
            if "condition_group_id" in df.columns
            else df[df["group"].astype(str) == group_id]
        )
        return bool(batches) or not group_df.empty

    def _expanded_state_for_explorer_group(
        self,
        group_id: str,
        *,
        has_children: bool,
    ) -> bool:
        return default_expanded_state_for_condition_group(
            group_id,
            has_children=has_children,
            remembered=self._explorer_group_expansion_by_id,
        )

    def _add_explorer_group_item(
        self,
        group_id: str,
        display_name: str,
    ) -> QTreeWidgetItem:
        item = QTreeWidgetItem([display_name])
        item.setData(
            0,
            Qt.ItemDataRole.UserRole,
            condition_group_tree_meta(group_id),
        )
        configure_condition_group_tree_item(item)
        self.tree_samples.addTopLevelItem(item)
        return item

    def _add_explorer_sample_item(
        self,
        parent: QTreeWidgetItem,
        row: pd.Series,
    ) -> QTreeWidgetItem:
        row_dict = row.to_dict()
        label = sample_sidebar_display_label(row_dict)
        item = QTreeWidgetItem([label])
        item.setData(0, Qt.ItemDataRole.UserRole, sample_tree_meta(row_dict))
        status = str(row_dict.get("processing_status", ""))
        color = STATUS_COLORS.get(status)
        if color:
            item.setForeground(0, QBrush(color))
        parent.addChild(item)
        return item

    def _add_explorer_empty_sample_item(
        self,
        parent: QTreeWidgetItem,
        group_id: str,
        batch: dict[str, Any],
    ) -> QTreeWidgetItem:
        batch_name = str(batch.get("batch_name", ""))
        label = empty_sample_sidebar_label(batch_name)
        item = QTreeWidgetItem([label])
        item.setData(
            0,
            Qt.ItemDataRole.UserRole,
            empty_sample_tree_meta(
                group_id,
                batch_name,
                batch_number=int(batch.get("batch_number", 1) or 1),
            ),
        )
        item.setForeground(0, QBrush(QColor("#666666")))
        parent.addChild(item)
        return item

    def _populate_explorer_group(
        self,
        parent: QTreeWidgetItem,
        group_id: str,
        df: pd.DataFrame,
    ) -> None:
        sync_registry_from_samples(self._project_root)
        batches = list_batches(self._project_root, group_id)
        group_df = (
            df[df["condition_group_id"].astype(str) == group_id]
            if "condition_group_id" in df.columns
            else df[df["group"].astype(str) == group_id]
        )

        if not batches and not group_df.empty:
            sync_registry_from_samples(self._project_root)
            batches = list_batches(self._project_root, group_id)

        seen_batches: set[str] = set()
        for batch in batches:
            batch_name = str(batch["batch_name"])
            safe = sanitize_batch_name(batch_name)
            seen_batches.add(safe)
            batch_rows = group_df[
                group_df["batch_name"].astype(str).apply(sanitize_batch_name) == safe
            ]
            if batch_rows.empty:
                self._add_explorer_empty_sample_item(parent, group_id, batch)
                continue
            batch_rows = batch_rows.sort_values(
                by=["frame_number", "sample_id"],
                key=lambda col: col.astype(str),
            )
            for _, row in batch_rows.iterrows():
                self._add_explorer_sample_item(parent, row)

        orphan = group_df[
            ~group_df["batch_name"]
            .astype(str)
            .apply(sanitize_batch_name)
            .isin(seen_batches)
        ]
        if not orphan.empty:
            for batch_name in sorted(
                orphan["batch_name"].astype(str).unique(),
                key=lambda n: sanitize_batch_name(n),
            ):
                safe = sanitize_batch_name(batch_name)
                orphan_batch = {
                    "batch_name": batch_name,
                    "batch_number": parse_batch_number_from_name(batch_name) or 0,
                }
                batch_rows = orphan[
                    orphan["batch_name"]
                    .astype(str)
                    .apply(sanitize_batch_name)
                    == safe
                ].sort_values(
                    by=["frame_number", "sample_id"],
                    key=lambda col: col.astype(str),
                )
                if batch_rows.empty:
                    self._add_explorer_empty_sample_item(
                        parent, group_id, orphan_batch
                    )
                else:
                    for _, row in batch_rows.iterrows():
                        self._add_explorer_sample_item(parent, row)

    def _refresh_sample_list(self) -> None:
        keep_id = (
            str(self._current_sample["sample_id"])
            if self._current_sample
            else None
        )
        self._remember_explorer_group_expansion()
        self.tree_samples.blockSignals(True)
        self.tree_samples.clear()
        if self._project_root is None:
            self.lbl_explorer_empty.setVisible(False)
            self.tree_samples.blockSignals(False)
            return
        try:
            df, _missing_ids = sync_samples_with_disk(self._project_root)
        except Exception as e:
            self.tree_samples.blockSignals(False)
            gui_dialogs.warning(self, "Metadata", str(e))
            return

        records = list_condition_group_records(self._project_root)
        if not records:
            self.lbl_explorer_empty.setVisible(True)
            self._set_active_sample(None)
            self._clear_preview_pane()
            self.tree_samples.blockSignals(False)
            return

        self.lbl_explorer_empty.setVisible(False)
        for record in records:
            has_children = self._explorer_group_has_tree_children(record.id, df)
            should_expand = self._expanded_state_for_explorer_group(
                record.id,
                has_children=has_children,
            )
            group_item = self._add_explorer_group_item(
                record.id,
                record.name,
            )
            self._populate_explorer_group(group_item, record.id, df)
            group_item.setExpanded(should_expand)

        if keep_id:
            item = restore_selected_sample_by_id(self.tree_samples, keep_id)
            if item is None:
                self._set_active_sample(None)
                self._clear_preview_pane()
        else:
            sample_items = self._iter_sample_tree_items()
            if sample_items:
                self.tree_samples.setCurrentItem(sample_items[0])
            else:
                self._set_active_sample(None)
                self._clear_preview_pane()

        self._sync_combo_from_tree_selection()
        self.tree_samples.blockSignals(False)
        current = self.tree_samples.currentItem()
        if current is not None and self._is_sample_tree_item(current):
            self._load_sample_from_tree_item(current)

    def _on_remove_missing_samples(self) -> None:
        if self._project_root is None:
            return
        _, missing_ids = sync_samples_with_disk(self._project_root)
        if not missing_ids:
            return
        if self._ask_yes_no(
            "Remove Missing Samples",
            f"Remove {len(missing_ids)} Sample(s) whose copied video data is missing?",
            informative="Only workspace metadata is updated.",
        ):
            remove_samples_from_metadata(self._project_root, missing_ids)
            self._refresh_sample_list()

    def _clear_preview_pane(self) -> None:
        self.lbl_auto_export_name.setText("Auto name: —")
        self.edit_export_name.blockSignals(True)
        self.edit_export_name.clear()
        self.edit_export_name.blockSignals(False)
        self.reset_preview_state(
            clear_image=True,
            placeholder=self._SELECT_SAMPLE_HINT,
        )

    def _on_explorer_selection_changed(
        self,
        current: Optional[QTreeWidgetItem],
        _previous: Optional[QTreeWidgetItem],
    ) -> None:
        if self._normalizing_explorer_selection:
            return
        self._sync_combo_from_tree_selection()
        if current is None:
            self._metric_analysis_view_active = False
            self._set_active_sample(None)
            self.reset_preview_state(
                clear_image=True,
                placeholder=self._SELECT_SAMPLE_HINT,
            )
            self.update_tracking_result_panel()
            return
        if not self._is_sample_tree_item(current):
            return
        self._load_sample_from_tree_item(current)

    @contextmanager
    def _metric_transition(self):
        """Share reads and coalesce UI refreshes for one outermost transition."""
        depth = int(self.__dict__.get("_metric_transition_depth") or 0)
        self.__dict__["_metric_transition_depth"] = depth + 1
        if depth == 0:
            self.__dict__["_metric_transition_refresh"] = {
                "freshness": False,
                "results": False,
                "workflow": False,
            }
        failed = False
        with sample_load_read_scope():
            try:
                yield
            except Exception:
                failed = True
                raise
            finally:
                self.__dict__["_metric_transition_depth"] = depth
                if depth == 0:
                    pending = self.__dict__.pop("_metric_transition_refresh", {})
                    self.__dict__["_metric_transition_flushing"] = True
                    self.__dict__["_metric_transition_results_flushed"] = False
                    try:
                        if pending.get("freshness"):
                            self._update_metric_freshness_label()
                        elif pending.get("workflow"):
                            self._sync_workflow_controls()
                        elif pending.get("results"):
                            self._update_sample_results_panel()
                    except Exception:
                        if not failed:
                            raise
                    finally:
                        self.__dict__.pop("_metric_transition_flushing", None)
                        self.__dict__.pop("_metric_transition_results_flushed", None)

    def _defer_metric_transition_refresh(self, kind: str) -> bool:
        if int(self.__dict__.get("_metric_transition_depth") or 0) <= 0:
            return False
        pending = self.__dict__.setdefault(
            "_metric_transition_refresh",
            {"freshness": False, "results": False, "workflow": False},
        )
        pending[kind] = True
        return True

    def _release_metric_preview_reuse(self) -> None:
        self.__dict__["_metric_preview_reuse"] = None

    def _preview_reuse_nbytes(self, frames: Any) -> int:
        if isinstance(frames, dict):
            values = frames.values()
        else:
            values = frames
        total = 0
        for frame in values:
            total += int(getattr(frame, "nbytes", 0) or 0)
        return total

    def _preview_reuse_limit(self) -> int:
        return int(
            self.__dict__.get(
                "_metric_preview_reuse_max_bytes",
                _METRIC_PREVIEW_REUSE_MAX_BYTES,
            )
        )

    def _preview_reuse_entry_frames(self, entry: Any) -> Any:
        value = entry[1] if isinstance(entry, tuple) and len(entry) == 2 else entry
        if isinstance(value, dict):
            return value.get("frames")
        return value

    def _preview_reuse_retained_nbytes(self, *, exclude_kind: str | None = None) -> int:
        bucket = self.__dict__.get("_metric_preview_reuse")
        if not isinstance(bucket, dict):
            return 0
        total = 0
        for kind, entry in bucket.items():
            if kind in {"sample_id", "project_root"} or kind == exclude_kind:
                continue
            total += self._preview_reuse_nbytes(self._preview_reuse_entry_frames(entry))
        return total

    def _preview_reuse_can_retain(self, kind: str, frames: Any) -> bool:
        """Decide retention from current pixels, before any extra cache copy."""
        incoming = self._preview_reuse_nbytes(frames)
        limit = self._preview_reuse_limit()
        if incoming > limit:
            return False
        if self._preview_reuse_retained_nbytes(exclude_kind=kind) + incoming <= limit:
            return True
        return incoming <= limit

    def _preview_reuse_evict_other_kinds(self, kind: str) -> None:
        bucket = self.__dict__.get("_metric_preview_reuse")
        if not isinstance(bucket, dict):
            return
        for other in list(bucket):
            if other not in {kind, "sample_id", "project_root"}:
                bucket.pop(other, None)

    def _metric_preview_reuse_get(self, kind: str, key: tuple) -> Any:
        bucket = self.__dict__.get("_metric_preview_reuse")
        if not isinstance(bucket, dict):
            return None
        if bucket.get("sample_id") != str(self.__dict__.get("_current_sample_id") or ""):
            self._release_metric_preview_reuse()
            return None
        if bucket.get("project_root") != str(self.__dict__.get("_project_root") or ""):
            self._release_metric_preview_reuse()
            return None
        entry = bucket.get(kind)
        if not isinstance(entry, tuple) or entry[0] != key:
            return None
        return entry[1]

    def _metric_preview_reuse_put(self, kind: str, key: tuple, value: Any) -> None:
        sample_id = str(self.__dict__.get("_current_sample_id") or "")
        if not sample_id:
            return
        frames = value.get("frames") if isinstance(value, dict) else value
        if not self._preview_reuse_can_retain(kind, frames):
            return
        incoming = self._preview_reuse_nbytes(frames)
        if self._preview_reuse_retained_nbytes(exclude_kind=kind) + incoming > self._preview_reuse_limit():
            self._preview_reuse_evict_other_kinds(kind)
        bucket = self.__dict__.get("_metric_preview_reuse")
        project_root = str(self.__dict__.get("_project_root") or "")
        if (
            not isinstance(bucket, dict)
            or bucket.get("sample_id") != sample_id
            or bucket.get("project_root") != project_root
        ):
            bucket = {"sample_id": sample_id, "project_root": project_root}
            self.__dict__["_metric_preview_reuse"] = bucket
        bucket[kind] = (key, value)

    def _load_sample_from_tree_item(self, item: QTreeWidgetItem) -> None:
        with self._metric_transition():
            self._load_sample_from_tree_item_body(item)

    def _load_sample_from_tree_item_body(self, item: QTreeWidgetItem) -> None:
        data = self._tree_item_meta(item)
        if not data or data.get("item_type") != ITEM_TYPE_SAMPLE:
            return

        sid = str(data.get("sample_id", ""))
        was_metric_analysis_view = bool(
            self.__dict__.get("_metric_analysis_view_active")
        )
        if (
            not was_metric_analysis_view
            and sid
            and sid == self.__dict__.get("_current_sample_id")
            and self.__dict__.get("_base_frame") is not None
            and self.__dict__.get("_preview_mode", "full") == "full"
        ):
            self._set_active_sample(data)
            return

        resume_playback = self._preview_playing if was_metric_analysis_view else False
        self._playback_pause()

        self._set_active_sample(data)
        group = str(data.get("group", ""))
        if (
            group
            and self._project_root is not None
            and condition_group_exists(self._project_root, group)
            and self._current_condition_group() != group
        ):
            self._refresh_condition_group_combo(select=group)
        if data.get("processing_status") == "missing_file":
            return

        self._preview_page.setUpdatesEnabled(False)
        try:
            if was_metric_analysis_view:
                self._clear_sample_specific_metric_state()
                self._ensure_metric_view_shell_visible()
                self._set_preview_mode_banner(f"{_METRIC_ANALYSIS_VIEW_LABEL} — loading…")
                if not self._load_sample_data_context(render_full_preview=False):
                    self._show_metric_analysis_placeholder(
                        "Metric Analysis is unavailable because this Sample "
                        "does not have valid Data."
                    )
                else:
                    self.update_tracking_result_panel(sid)
                    self._display_metric_analysis_view_for_current_sample(
                        resume_playback=resume_playback,
                    )
            else:
                self.reset_preview_state(clear_image=False)
                self._load_full_roi_preview_for_current_sample()
        finally:
            self._preview_page.setUpdatesEnabled(True)
            self._preview_page.update()
        self._update_metric_freshness_label()

    def _sample_file_path(self) -> Optional[Path]:
        if self._project_root is None or self._current_sample is None:
            return None
        return self._project_root / str(self._current_sample["stored_path"])

    def _apply_annotation_from_dict(
        self, ann: dict[str, Any], *, render_canvas: bool = True
    ) -> None:
        self._orientation, roi = annotation_from_legacy(ann)
        self._nucleus_reference, self._cutoff_boundary = (
            scientific_annotations_from_annotation(ann)
        )
        self._mark_nucleus_cutoff_alignment_review()
        self.__dict__["_cutoff_intentionally_cleared"] = (
            self._cutoff_boundary is None
            and bool(ann.get("cutoff_cleared"))
        )
        self._cell_region = cell_region_from_sample_annotation(ann)
        loaded_cal = calibration_from_annotation(ann)
        self.__dict__["_scientific_calibration"] = loaded_cal
        sid = str(ann.get("sample_id") or self.__dict__.get("_current_sample_id") or "")
        if sid:
            cache = self.__dict__.setdefault("_scientific_calibration_by_sample", {})
            cache[sid] = loaded_cal
        loaded_timing = timing_from_annotation(ann)
        self.__dict__["_timing"] = loaded_cal.to_timing_metadata(
            observed_video_fps=(
                loaded_timing.observed_video_fps if loaded_timing is not None else None
            ),
            confirmed=True,
        )
        saved_sensitivity = cell_boundary_sensitivity_from_annotation(ann)
        self.__dict__["_cell_boundary_sensitivity"] = clamp_cell_boundary_sensitivity(
            saved_sensitivity
        )
        self._reference_frame_index = int(ann.get("reference_frame_index", 0))
        self._loaded_sample_notes = str(ann.get("notes", ""))
        canvas = self.__dict__.get("canvas")
        defer = canvas is not None and hasattr(canvas, "begin_display_update")
        if defer:
            canvas.begin_display_update()
        try:
            if render_canvas:
                self._refresh_display(keep_roi=False, sync_overlay=False)
                if roi is not None:
                    oriented = self._oriented_frame()
                    if oriented is not None:
                        self._set_computational_crop(
                            roi.clamp(oriented.shape[1], oriented.shape[0])
                        )
            elif roi is not None:
                oriented = self._oriented_frame()
                if oriented is not None:
                    self._set_computational_crop(
                        roi.clamp(oriented.shape[1], oriented.shape[0])
                    )
                else:
                    self._set_computational_crop(roi)
            else:
                self._set_computational_crop(None)
            self._loaded_annotation_source = str(ann.get("annotation_source", "manual"))
            self._roi_user_adjusted = False
            self._roi_autosave_pending = False
            self._update_orientation_label()
            self._refresh_roi_preview_panel()
            # Saved CellRegion is authoritative; generate only when missing (legacy).
            had_saved_cell = self._cell_region is not None
            self._ensure_cell_first_setup(
                persist=True,
                regenerate_cell=False,
                regenerate_auto_cutoff=False,
                sync_overlay=False,
            )
            self._sync_cell_boundary_slider()
            if had_saved_cell:
                # Do not recompute a persisted CellRegion on reopen.
                pass
            if render_canvas:
                self._sync_scientific_overlay()
            self._update_metric_freshness_label()
            if self.__dict__.get("lbl_timing_detected") is not None:
                self._ensure_timing_for_current_sample(persist_observed=False)
        finally:
            if defer:
                canvas.end_display_update()

    def _current_scientific_calibration(self) -> SampleScientificCalibration:
        cal = self.__dict__.get("_scientific_calibration")
        if isinstance(cal, SampleScientificCalibration):
            return cal
        return legacy_default_calibration()

    def _scientific_calibration_for_sample(
        self, sample_id: str
    ) -> SampleScientificCalibration:
        sid = str(sample_id or "").strip()
        cache = self.__dict__.setdefault("_scientific_calibration_by_sample", {})
        if sid and sid in cache:
            return cache[sid]
        if sid and isinstance(self.__dict__.get("_project_root"), Path):
            loaded = calibration_from_annotation(
                get_sample_annotation(self._project_root, sid)
            )
            cache[sid] = loaded
            return loaded
        current_id = str(self.__dict__.get("_current_sample_id") or "")
        if sid and sid == current_id:
            current = self.__dict__.get("_scientific_calibration")
            if isinstance(current, SampleScientificCalibration):
                return current
        return legacy_default_calibration()

    def _set_current_scientific_calibration(
        self, calibration: SampleScientificCalibration
    ) -> None:
        self.__dict__["_scientific_calibration"] = calibration
        sid = str(self.__dict__.get("_current_sample_id") or "")
        if sid:
            cache = self.__dict__.setdefault("_scientific_calibration_by_sample", {})
            cache[sid] = calibration
        timing = self.__dict__.get("_timing")
        fps = timing.observed_video_fps if isinstance(timing, TimingMetadata) else None
        self.__dict__["_timing"] = calibration.to_timing_metadata(
            observed_video_fps=fps,
            confirmed=True,
        )

    def _persist_current_scientific_calibration(self) -> None:
        if self._project_root is None or self._current_sample is None:
            return
        sid = str(self._current_sample.get("sample_id", "")).strip()
        if not sid:
            return
        cal = self._current_scientific_calibration()
        existing = get_sample_annotation(self._project_root, sid)
        if existing is None:
            return
        timing = self.__dict__.get("_timing")
        fps = timing.observed_video_fps if isinstance(timing, TimingMetadata) else None
        updated = merge_calibration_into_annotation(
            existing, cal, observed_video_fps=fps
        )
        crop_path = self._project_root / METADATA_DIR / CROP_METADATA_JSON
        save_sample_crop_annotation(crop_path, sid, updated)

    def _commit_scientific_calibration(
        self,
        calibration: SampleScientificCalibration,
        *,
        persist: bool = True,
    ) -> None:
        previous = self._current_scientific_calibration()
        self._set_current_scientific_calibration(calibration)
        sid = str(self.__dict__.get("_current_sample_id") or "")
        changed = previous.motion_calibration_key() != calibration.motion_calibration_key()
        if persist and sid:
            self._persist_current_scientific_calibration()
        if changed and sid:
            media = self._sample_media_type_for_id(sid)
            effects = invalidation_for_scientific_edit(
                had_measurable_results=self._sample_has_measurable_motion_draft_results(
                    sid
                ),
                geometry_changed=False,
                motion_calibration_changed=True,
                media_is_image=media is SampleMediaType.IMAGE,
            )
            if (
                effects.mark_stale
                or effects.clear_live_caches
                or effects.discard_inspection_if_current
            ):
                self._mark_draft_metrics_stale(sid)
        self._sync_timing_ui_from_state()
        self._update_metric_freshness_label()

    def _on_acquisition_interval_editing_finished(self) -> None:
        if self.__dict__.get("_timing_ui_syncing"):
            return
        edit = self.__dict__.get("edit_acquisition_interval")
        if edit is None:
            return
        previous = self._current_scientific_calibration()
        try:
            value = parse_calibration_number(edit.text(), field="acquisition_interval_s")
        except InvalidScientificCalibration:
            self._show_calibration_validation_error(
                "Acquisition interval must be a finite number greater than zero."
            )
            self._sync_timing_ui_from_state()
            return
        source = (
            CALIBRATION_SOURCE_PROTOCOL_DEFAULT
            if math.isclose(value, 60.0, rel_tol=0.0, abs_tol=1e-12)
            else CALIBRATION_SOURCE_RESEARCHER_ENTERED
        )
        self._clear_calibration_validation_error()
        self._commit_scientific_calibration(
            previous.with_acquisition_interval(value, source=source)
        )

    def _on_spatial_calibration_editing_finished(self) -> None:
        if self.__dict__.get("_timing_ui_syncing"):
            return
        edit = self.__dict__.get("edit_microns_per_pixel")
        if edit is None:
            return
        previous = self._current_scientific_calibration()
        try:
            value = parse_calibration_number(edit.text(), field="microns_per_pixel")
        except InvalidScientificCalibration:
            self._show_calibration_validation_error(
                "Spatial calibration must be a finite number greater than zero."
            )
            self._sync_timing_ui_from_state()
            return
        source = (
            CALIBRATION_SOURCE_PROTOCOL_DEFAULT
            if math.isclose(value, 0.265, rel_tol=0.0, abs_tol=1e-12)
            else CALIBRATION_SOURCE_RESEARCHER_ENTERED
        )
        self._clear_calibration_validation_error()
        self._commit_scientific_calibration(
            previous.with_microns_per_pixel(value, source=source)
        )

    def _show_calibration_validation_error(self, message: str) -> None:
        status = self.__dict__.get("lbl_timing_status")
        if status is None:
            return
        status.setText(message)
        status.show()

    def _clear_calibration_validation_error(self) -> None:
        status = self.__dict__.get("lbl_timing_status")
        if status is None:
            return
        timing = self._effective_timing()
        if timing.is_calibrated_analysis_ready:
            status.hide()
            status.setText("")

    def _effective_timing(self) -> TimingMetadata:
        timing = self.__dict__.get("_timing")
        if timing is not None:
            return timing
        return TimingMetadata.unresolved()

    def _require_calibrated_timing(self) -> TimingMetadata:
        return require_calibrated_timing(self.__dict__.get("_timing"))

    def _sync_timing_ui_from_state(self) -> None:
        self.__dict__["_timing_ui_syncing"] = True
        try:
            cal = self._current_scientific_calibration()
            edit_interval = self.__dict__.get("edit_acquisition_interval")
            if edit_interval is not None:
                edit_interval.setText(
                    format_calibration_number(cal.acquisition_interval_s)
                )
            edit_mpp = self.__dict__.get("edit_microns_per_pixel")
            if edit_mpp is not None:
                edit_mpp.setText(format_calibration_number(cal.microns_per_pixel))
            if self.__dict__.get("lbl_timing_detected") is not None:
                timing = self._effective_timing()
                self.lbl_timing_detected.setText(timing.display_label())
            self._sync_timing_status_label()
        finally:
            self.__dict__["_timing_ui_syncing"] = False

    def _sync_timing_status_label(self) -> None:
        if self.__dict__.get("lbl_timing_status") is None:
            return
        timing = self._effective_timing()
        if timing.is_calibrated_analysis_ready:
            self.lbl_timing_status.hide()
            self.lbl_timing_status.setText("")
            return
        self.lbl_timing_status.setText(MISSING_VIDEO_TIMING_MESSAGE)
        self.lbl_timing_status.show()

    def _ensure_timing_for_current_sample(self, *, persist_observed: bool = False) -> None:
        """Apply per-sample acquisition interval; probe container FPS as playback only.

        Missing or malformed FPS does not block calibrated VIDEO analysis.
        Samples without an explicit CAL1 calibration keep the 60 s/frame fallback.
        """
        path = self._sample_file_path()
        media = self._sample_media_type_for_id(
            self.__dict__.get("_current_sample_id")
        )
        observed = None
        if media is SampleMediaType.VIDEO and path is not None:
            observed = probe_video_playback_fps(path)
        sid = ""
        if self._current_sample is not None:
            sid = str(self._current_sample.get("sample_id", ""))
        cal = self._scientific_calibration_for_sample(sid)
        self.__dict__["_scientific_calibration"] = cal
        if sid:
            cache = self.__dict__.setdefault("_scientific_calibration_by_sample", {})
            cache[sid] = cal
        loaded: TimingMetadata | None = None
        if self._project_root is not None and sid:
            ann = get_sample_annotation(self._project_root, sid)
            loaded = timing_from_annotation(ann)
            if loaded is None:
                try:
                    from actintrack_app.schema_compat import resolve_draft_tracking_path

                    draft_path = resolve_draft_tracking_path(self._project_root, sid)
                except Exception:
                    draft_path = None
                if draft_path is not None and draft_path.is_file():
                    try:
                        draft = json.loads(draft_path.read_text(encoding="utf-8"))
                        loaded = timing_from_result_payload(draft)
                    except (OSError, json.JSONDecodeError, TypeError, ValueError):
                        loaded = None
        self.__dict__["_loaded_timing_provenance"] = loaded
        fps = observed
        if fps is None and loaded is not None:
            fps = loaded.observed_video_fps
        self.__dict__["_timing"] = cal.to_timing_metadata(
            observed_video_fps=fps,
            confirmed=True,
        )

        self._sync_timing_ui_from_state()
        if media is SampleMediaType.IMAGE:
            return
        if (
            persist_observed
            and self._project_root is not None
            and self._current_sample is not None
            and self.__dict__.get("canvas") is not None
            and self.canvas.rect_roi() is not None
        ):
            self._autosave_roi(quiet=True)

    def _ensure_missing_cell_region(self, *, persist: bool = True) -> None:
        """Generate CellRegion once when a sample has none persisted."""
        self._ensure_cell_first_setup(persist=persist, regenerate_cell=False)

    def _ensure_cell_first_setup(
        self,
        *,
        persist: bool = True,
        regenerate_cell: bool = False,
        regenerate_auto_cutoff: bool = True,
        sync_overlay: bool = True,
    ) -> None:
        """Identify CellRegion, derive computational crop, and default cutoff.

        Existing persisted CellRegion is never overwritten unless
        ``regenerate_cell`` is True (researcher moved the sensitivity slider).
        Nucleus and timing are not modified.
        """
        oriented_fn = getattr(self, "_oriented_frame", None)
        oriented = oriented_fn() if callable(oriented_fn) else None
        if oriented is None:
            return
        canvas = getattr(self, "canvas", None)
        fallback = canvas.rect_roi() if canvas is not None else None
        sensitivity = clamp_cell_boundary_sensitivity(
            self.__dict__.get("_cell_boundary_sensitivity")
        )
        generated_cell = False
        derived_crop = False
        generated_cutoff = False
        if regenerate_cell or self.__dict__.get("_cell_region") is None:
            prepared = self._prepared_cell_signal_for_oriented(oriented)
            self._cell_region = suggest_conservative_cell_region(
                oriented,
                fallback_rect=fallback,
                sensitivity=sensitivity,
                prepared=prepared,
            )
            generated_cell = True
        if self._cell_region is not None and (
            generated_cell or fallback is None
        ):
            self._derive_computational_crop_from_cell()
            derived_crop = True
        cutoff = self.__dict__.get("_cutoff_boundary")
        cutoff_is_auto = cutoff is not None and getattr(cutoff, "source", None) == CUTOFF_SOURCE_AUTO
        intentionally_cleared = bool(
            self.__dict__.get("_cutoff_intentionally_cleared")
        )
        should_suggest = (
            not intentionally_cleared
            and (
                cutoff is None
                or (regenerate_auto_cutoff and cutoff_is_auto)
            )
        )
        if should_suggest:
            suggested = suggest_default_cutoff_boundary(
                oriented, cell_region=self._cell_region
            )
            if suggested is not None:
                self._cutoff_boundary = suggested
                self.__dict__["_cutoff_intentionally_cleared"] = False
                generated_cutoff = True
        if generated_cell:
            self._loaded_annotation_source = "auto_suggested"
            self._roi_user_adjusted = False
            if regenerate_cell:
                self.__dict__["_force_pending_review"] = True
        if sync_overlay:
            self._sync_scientific_overlay()
        self._sync_cell_boundary_slider()
        if (
            persist
            and (generated_cell or derived_crop or generated_cutoff)
            and isinstance(self.__dict__.get("_project_root"), Path)
            and self.__dict__.get("_current_sample") is not None
        ):
            self._autosave_roi(quiet=True)

    def _apply_auto_suggested_roi(self, *, render_canvas: bool) -> None:
        """First-load cell-first initialization (no researcher crop step)."""
        self._ensure_cell_first_setup(persist=True, regenerate_cell=False)

    def _update_current_sample_panel_fields(
        self, sid: str, frame: np.ndarray, idx: int, total: int
    ) -> None:
        assert self._current_sample is not None
        self._sync_sample_frame_ui(idx, total)
        h, w = frame.shape[:2]
        self.lbl_frame_info.setText(f"Frame {idx}/{max(0, total-1)} ({w}×{h})")
        auto_name = (
            display_export_name_for_row(self._project_root, self._current_sample)
            if self._project_root is not None
            else str(self._current_sample.get("auto_export_name", ""))
        )
        custom = str(self._current_sample.get("custom_export_name", "")).strip()
        final_name = custom or auto_name
        self.lbl_auto_export_name.setText(f"Auto name: {auto_name or '—'}")
        self.edit_export_name.blockSignals(True)
        self.edit_export_name.setText(final_name)
        self.edit_export_name.blockSignals(False)
        self._update_playback_controls_state()

    def _load_sample_data_context(self, *, render_full_preview: bool = True) -> bool:
        with self._metric_transition():
            self.__dict__["_sample_load_refresh_deferred"] = True
            self.__dict__["_sample_load_refresh_pending"] = False
            try:
                return self._load_sample_data_context_body(
                    render_full_preview=render_full_preview
                )
            finally:
                self.__dict__["_sample_load_refresh_deferred"] = False
                if self.__dict__.pop("_sample_load_refresh_pending", False):
                    if int(self.__dict__.get("_metric_transition_depth") or 0) > 0:
                        self._defer_metric_transition_refresh("results")
                    else:
                        self._update_sample_results_panel()

    def _load_sample_data_context_body(self, *, render_full_preview: bool = True) -> bool:
        path = self._sample_file_path()
        if path is None or not path.exists():
            if render_full_preview:
                gui_dialogs.warning(self, "Load", "File not found.")
            return False
        if self._project_root is None or self._current_sample is None:
            return False
        sid = str(self._current_sample["sample_id"])
        ann = get_sample_annotation(self._project_root, sid)
        ref_idx = int(ann.get("reference_frame_index", 0)) if ann else 0
        cache = self.__dict__.get("_decoded_media_cache")
        cached = cache.get(sid, path, frame_index=ref_idx) if cache is not None else None
        if cached is not None:
            frame, idx, total = cached.frame, cached.frame_index, cached.total_frames
        else:
            try:
                frame, idx, total = load_media_frame(path, ref_idx)
            except MediaLoadError as e:
                if render_full_preview:
                    gui_dialogs.critical(self, "Load", str(e))
                return False
            if cache is not None:
                identity = source_file_identity(path)
                if identity is not None:
                    path_key, mtime_ns, size = identity
                    cache.put(
                        CachedSampleMedia(
                            sample_id=sid,
                            path_key=path_key,
                            mtime_ns=mtime_ns,
                            size=size,
                            frame=frame,
                            frame_index=idx,
                            total_frames=total,
                        )
                    )
        self._base_frame = frame
        self._clear_oriented_frame_cache()
        self._frame_index = idx
        self._reference_frame_index = idx
        self._total_frames = total
        self._orientation = OrientationState()
        self._nucleus_reference = None
        self._cutoff_boundary = None
        self.__dict__["_cutoff_intentionally_cleared"] = False
        self._cell_region = None
        self._clear_prepared_cell_signal()
        self._scientific_placement_mode = None
        self.__dict__["_timing"] = None
        self.__dict__["_scientific_calibration"] = legacy_default_calibration()
        self.__dict__["_cell_boundary_sensitivity"] = CELL_BOUNDARY_SENSITIVITY_DEFAULT
        self._update_current_sample_panel_fields(sid, frame, idx, total)

        if ann:
            self._apply_annotation_from_dict(ann, render_canvas=render_full_preview)
        elif render_full_preview:
            self._loaded_sample_notes = ""
            self._refresh_display(keep_roi=False)
            self._apply_auto_suggested_roi(render_canvas=True)
            if self.__dict__.get("lbl_timing_detected") is not None:
                self._ensure_timing_for_current_sample(persist_observed=True)
        else:
            self._loaded_sample_notes = ""
            self.canvas.set_rect_roi(None)
            self._apply_auto_suggested_roi(render_canvas=False)
            if self.__dict__.get("lbl_timing_detected") is not None:
                self._ensure_timing_for_current_sample(persist_observed=False)

        if render_full_preview:
            self._preview_mode = "full"
            self._set_preview_mode_banner(None)
            self.update_tracking_result_panel()
            self._update_metric_analysis_button_visibility()
        self._update_metric_freshness_label()
        return True

    def _load_full_roi_preview_for_current_sample(self) -> None:
        self._load_sample_data_context(render_full_preview=True)

    def _on_frame_slider(self, value: int) -> None:
        self.spin_frame.blockSignals(True)
        self.spin_frame.setValue(value)
        self.spin_frame.blockSignals(False)
        self._load_frame_index(value)

    def _on_frame_spin(self, value: int) -> None:
        self.slider_frame.blockSignals(True)
        self.slider_frame.setValue(value)
        self.slider_frame.blockSignals(False)
        self._load_frame_index(value)

    def _load_frame_index(self, index: int) -> None:
        if self._preview_mode == "cropped_tracking" and self._cropped_preview is not None:
            if self._preview_playing:
                self._playback_pause()
            self._show_cropped_preview_frame(index)
            return
        path = self._sample_file_path()
        if path is None:
            return
        roi = self.canvas.rect_roi()
        try:
            frame, idx, total = load_media_frame(path, index)
        except MediaLoadError as e:
            gui_dialogs.critical(self, "Load", str(e))
            return
        self._base_frame = frame
        self._clear_oriented_frame_cache()
        self._frame_index = idx
        self._total_frames = total
        self._refresh_display(keep_roi=True)
        if roi is not None:
            oriented = self._oriented_frame()
            if oriented is not None:
                self.canvas.set_rect_roi(
                    roi.clamp(oriented.shape[1], oriented.shape[0])
                )
        h, w = frame.shape[:2]
        self.lbl_frame_info.setText(f"Frame {idx}/{max(0, total-1)} ({w}×{h})")
        self._sync_sample_frame_ui(idx, total)
        self._update_playback_controls_state()

    def _refresh_recent_menu(self) -> None:
        refresh_recent_workspaces_menu(self)

    def _on_export_name_edited(self) -> None:
        if self._project_root is None or self._current_sample is None:
            return
        sid = str(self._current_sample["sample_id"])
        auto_name = str(self._current_sample.get("auto_export_name", ""))
        text = self.edit_export_name.text().strip()
        custom = None if text == auto_name or not text else text
        try:
            result = set_custom_export_name(self._project_root, sid, custom)
            self._current_sample.update(result)
        except ValueError as e:
            gui_dialogs.warning(self, "Export Name", str(e))
            self.edit_export_name.blockSignals(True)
            self.edit_export_name.setText(
                str(self._current_sample.get("final_export_name", auto_name))
            )
            self.edit_export_name.blockSignals(False)

    def _menu_new_workspace(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "New workspace folder", str(self._workspace_root)
        )
        if folder:
            root = Path(folder)
            create_project_structure(root)
            self._load_project(root, "New workspace created")

    def _menu_refresh_workspace(self) -> None:
        if self._project_root is None:
            return
        migrate_workspace_schema(self._project_root)
        repair_batch_registry(self._project_root)
        self._refresh_sample_list()

    def _menu_open_workspace_folder(self) -> None:
        if self._project_root is None:
            return
        import subprocess
        import sys

        path = str(self._project_root)
        if sys.platform == "darwin":
            subprocess.run(["open", path], check=False)
        elif sys.platform.startswith("win"):
            subprocess.run(["explorer", path], check=False)
        else:
            subprocess.run(["xdg-open", path], check=False)

    def _after_purge_refresh(self, *, prefer_sample_id: str | None = None) -> None:
        if prefer_sample_id:
            row = self._sample_row_for_id(prefer_sample_id)
            self._set_active_sample(row or {"sample_id": prefer_sample_id})
        else:
            self._set_active_sample(None)
        self._refresh_sample_list()
        self.update_tracking_result_panel()

    def _populate_roi_actions_menu(
        self, menu: QMenu, *, inside_roi: bool = True
    ) -> None:
        menu.clear()
        set_nucleus = menu.addAction("Set Nucleus")
        set_nucleus.setToolTip("Click the nucleus center on the preview.")
        set_nucleus.triggered.connect(self._on_set_nucleus_mode)
        set_cutoff = menu.addAction("Set Cutoff")
        set_cutoff.setToolTip("Click to place a horizontal biological cutoff.")
        set_cutoff.triggered.connect(self._on_set_cutoff_mode)
        if inside_roi:
            export_roi = menu.addAction("Export ROI")
            export_roi.setToolTip(
                "Export processed outputs to the processed/ folder "
                "using the auto-generated export name."
            )
            export_roi.triggered.connect(self._on_process_sample)
        if _py_attr(self, "_nucleus_reference", None) is not None:
            clear_n = menu.addAction("Clear Nucleus")
            clear_n.triggered.connect(self._on_clear_nucleus)
        if _py_attr(self, "_cutoff_boundary", None) is not None:
            clear_c = menu.addAction("Clear Cutoff")
            clear_c.triggered.connect(self._on_clear_cutoff)

    def _ask_yes_no(
        self,
        title: str,
        text: str,
        *,
        informative: str = "",
    ) -> bool:
        return gui_dialogs.ask_yes_no(self, title, text, informative=informative)

    def _ask_remove_workspace_raw(
        self,
        *,
        title: str = "Copied Video Data",
        text: str = "Remove the workspace's copied video data for this file?",
    ) -> bool | None:
        """Return True to remove copied video data, False to keep, None if cancelled."""
        chk = QCheckBox("Also remove the workspace's copied video data")
        chk.setChecked(False)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.NoIcon)
        box.setWindowTitle(title)
        box.setText(text)
        box.setCheckBox(chk)
        box.setStandardButtons(
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel
        )
        if box.exec() != QMessageBox.StandardButton.Ok:
            return None
        return chk.isChecked()

    def _confirm_delete_sample(self) -> bool:
        return self._confirm_delete_samples(count=1)

    def _confirm_delete_samples(
        self,
        count: int,
        *,
        group_name: str | None = None,
    ) -> bool:
        title, text = format_delete_samples_confirmation(
            count=count, group_name=group_name
        )
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.NoIcon)
        box.setWindowTitle(title)
        box.setText(text)
        delete_btn = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        cancel_btn = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel_btn)
        box.exec()
        return box.clickedButton() is delete_btn

    def _confirm_typed_phrase(
        self,
        title: str,
        message: str,
        phrase: str,
    ) -> bool:
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel(message))
        layout.addWidget(QLabel(f'Type "{phrase}" to confirm:'))
        edit = QLineEdit()
        layout.addWidget(edit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        return edit.text().strip() == phrase

    def _show_purge_summary(self, title: str, stats: dict[str, Any]) -> None:
        lines = [f"  • {k}: {v}" for k, v in stats.items() if v not in (None, "", [])]
        QMessageBox.information(
            self,
            title,
            "Operation finished.\n\n" + ("\n".join(lines) if lines else "Done."),
        )

    def _on_explorer_context_menu(self, pos) -> None:
        if self._require_project_root() is None:
            return
        item = self.tree_samples.itemAt(pos)
        menu = QMenu(self)
        meta = self._tree_item_meta(item)

        if item is None:
            menu.addAction(
                "New Condition Group",
                self._on_create_condition_group,
            )
            self._add_explorer_refresh_action(menu)
            menu.exec(self.tree_samples.viewport().mapToGlobal(pos))
            return

        item_type = meta.get("item_type") if meta else None

        if item_type == ITEM_TYPE_CONDITION_GROUP:
            group_id = str(meta.get("condition_group_id", ""))
            group_sample_ids = self.sample_ids_for_condition_group(
                group_id,
                group_item=item,
            )
            if group_sample_ids:
                run_action = menu.addAction(
                    "Run Metrics for Condition Group",
                    lambda ids=tuple(group_sample_ids): self._ctx_run_metrics_for_condition_group(
                        list(ids)
                    ),
                )
                missing_names = self._missing_roi_display_names_for_samples(
                    group_sample_ids
                )
                if missing_names:
                    self._add_blocked_run_metrics_menu_note(
                        menu,
                        run_action,
                        missing_names,
                    )
            menu.addAction(
                "Add Sample(s)",
                lambda gid=group_id: self._on_add_sample(gid),
            )
            menu.addAction(
                "Rename Condition Group",
                lambda gid=group_id: self._ctx_rename_condition_group(gid),
            )
            menu.addAction(
                "Delete Condition Group",
                lambda gid=group_id: self._ctx_delete_condition_group(gid),
            )
            self._add_explorer_refresh_action(menu)
        elif is_draggable_sample_meta(meta):
            sample_id = str(meta.get("sample_id", "")).strip()
            group = str(meta.get("group", self._ensure_filter_group_valid()))
            batch_name = str(meta.get("batch_name", ""))
            selected_ids = self.selected_sample_ids_in_single_condition_group()
            is_clicked_selected = item in self.tree_samples.selectedItems()
            if is_clicked_selected and len(selected_ids) > 1:
                run_action = menu.addAction(
                    "Run Metrics for Selected Samples",
                    lambda ids=tuple(selected_ids): self._ctx_run_metrics_for_selected_samples(
                        list(ids)
                    ),
                )
                missing_names = self._missing_roi_display_names_for_samples(
                    selected_ids
                )
                if missing_names:
                    self._add_blocked_run_metrics_menu_note(
                        menu,
                        run_action,
                        missing_names,
                    )
            else:
                run_action = menu.addAction(
                    "Run Metrics",
                    lambda sid=sample_id: self._ctx_run_metrics_for_sample(sid),
                )
                if not self._sample_has_valid_data_and_roi(sample_id):
                    run_action.setEnabled(False)
            menu.addAction(
                "Replace Data",
                lambda g=group, b=batch_name: self._ctx_replace_sample_data(g, b),
            )
            menu.addSeparator()
            menu.addAction(
                "Rename Sample",
                lambda g=group, b=batch_name: self._ctx_rename_batch(g, b),
            )
            if is_clicked_selected and len(selected_ids) > 1:
                group_label = group
                root = self._project_root
                if isinstance(root, Path):
                    group_label = get_condition_group_name(root, group) or group
                menu.addAction(
                    f"Delete {len(selected_ids)} Samples",
                    lambda ids=tuple(selected_ids), gname=group_label: (
                        self._ctx_delete_selected_samples(list(ids), group_name=gname)
                    ),
                )
            else:
                menu.addAction(
                    "Delete Sample",
                    lambda g=group, b=batch_name: self._ctx_delete_batch(g, b),
                )
            self._add_explorer_refresh_action(menu)
        elif item_type == ITEM_TYPE_EMPTY_SAMPLE:
            group = str(meta.get("group", self._ensure_filter_group_valid()))
            batch_name = str(meta.get("batch_name", ""))
            menu.addAction(
                "Replace Data",
                lambda g=group, b=batch_name: self._ctx_replace_sample_data(g, b),
            )
            menu.addSeparator()
            menu.addAction(
                "Rename Sample",
                lambda g=group, b=batch_name: self._ctx_rename_batch(g, b),
            )
            menu.addAction(
                "Delete Sample",
                lambda g=group, b=batch_name: self._ctx_delete_batch(g, b),
            )
            self._add_explorer_refresh_action(menu)
        else:
            menu.addAction(
                "New Condition Group",
                self._on_create_condition_group,
            )
            self._add_explorer_refresh_action(menu)

        if not menu.isEmpty():
            menu.exec(self.tree_samples.viewport().mapToGlobal(pos))

    def _ctx_rename_condition_group(self, group_id: str) -> None:
        self._refresh_condition_group_combo(select=group_id)
        self._on_rename_condition_group()

    def _ctx_run_metrics_for_sample(self, sample_id: str) -> None:
        self.run_metrics_for_sample_id(sample_id, show_dialog_on_block=True)

    def _ctx_run_metrics_for_selected_samples(self, sample_ids: list[str]) -> None:
        self.run_metrics_for_sample_ids(sample_ids, show_dialog_on_block=True)

    def _ctx_run_metrics_for_condition_group(self, sample_ids: list[str]) -> None:
        self.run_metrics_for_sample_ids(sample_ids, show_dialog_on_block=True)

    def _ctx_delete_condition_group(self, group_id: str) -> None:
        self._refresh_condition_group_combo(select=group_id)
        self._on_delete_condition_group()

    def _ctx_replace_sample_data(self, group: str, batch_name: str) -> None:
        if self._project_root is None or not group or not batch_name:
            gui_dialogs.warning(
                self,
                "Replace Data",
                "Could not determine the sample for data replacement.",
            )
            return
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Replace Data",
            str(self._default_import_dir()),
            DATA_IMPORT_FILTER,
        )
        if not path_str:
            return
        source = Path(path_str)
        self._last_import_dir = source.parent
        row = get_primary_data_row(self._project_root, group, batch_name)
        if row and sample_has_derived_state(self._project_root, str(row["sample_id"])):
            reply = QMessageBox.question(
                self,
                "Replace Data",
                "This sample has ROI, tracking, or processed outputs.\n\n"
                "Replacing the imported video will clear those derived results. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        if self._preview_mode == "cropped_tracking":
            self.reset_preview_state(clear_image=True)
        try:
            updated = replace_sample_data(
                self._project_root, group, batch_name, source
            )
        except ValueError as exc:
            gui_dialogs.warning(self, "Replace Data", str(exc))
            return
        except (MediaLoadError, OSError) as exc:
            gui_dialogs.warning(self, "Replace Data", f"Import failed: {exc}")
            return
        if row is not None:
            cache = self.__dict__.get("_decoded_media_cache")
            if cache is not None:
                cache.invalidate(str(row.get("sample_id", "")))
        self._clear_oriented_frame_cache()
        final_batch_name = str(updated.get("batch_name", batch_name))
        self._set_last_import_breed(group)
        self.reset_preview_state(clear_image=True)
        self._after_import_refresh(group=group, batch_name=final_batch_name)
        self._refresh_analysis_if_visible()

    def _ctx_rename_batch(self, group: str, batch_name: str) -> None:
        if self._project_root is None:
            return
        new_name, ok = QInputDialog.getText(
            self,
            "Rename Sample",
            "New sample name:",
            text=batch_name,
        )
        if not ok or not new_name.strip():
            return
        try:
            rename_batch(self._project_root, group, batch_name, new_name.strip())
            self._refresh_sample_list()
            self._select_sample_header(group, sanitize_batch_name(new_name))
        except (ValueError, OSError) as e:
            gui_dialogs.critical(self, "Rename Sample", str(e))

    def _ctx_purge_file_annotations(self, sample_id: str) -> None:
        if self._project_root is None:
            return
        if not self._ask_yes_no(
            "Purge Sample Annotations",
            "Clear annotations, previews, and processed outputs for this sample?",
            informative=(
                "The sample entry and the workspace's copied video will be kept."
            ),
        ):
            return
        try:
            stats = purge_sample_annotations_only(self._project_root, sample_id)
            self._invalidate_tracking_result_for_sample(sample_id)
            self._after_purge_refresh(prefer_sample_id=sample_id)
            self._show_purge_summary("Purge Complete", stats)
        except (ValueError, OSError) as e:
            gui_dialogs.warning(self, "Purge", str(e))

    def _ctx_purge_file_complete(
        self, sample_id: str, meta: dict[str, Any]
    ) -> None:
        if self._project_root is None:
            return
        if not self._ask_yes_no(
            "Remove Sample",
            "Remove this sample from the workspace?",
            informative=(
                "This removes its metadata, annotations, previews, and processed "
                "outputs. Files on your computer outside this workspace are not "
                "deleted."
            ),
        ):
            return
        remove_raw = self._ask_remove_workspace_raw()
        if remove_raw is None:
            return
        try:
            stats = purge_sample_completely(
                self._project_root,
                sample_id,
                remove_workspace_raw=remove_raw,
            )
            group = str(meta.get("group", ""))
            batch_name = str(meta.get("batch_name", ""))
            self._invalidate_tracking_result_for_sample(sample_id)
            self._set_active_sample(None)
            self._after_purge_refresh()
            self._show_purge_summary("Purge Complete", stats)
            if group and batch_name and not batch_has_samples(
                self._project_root, group, batch_name
            ):
                num = parse_batch_number_from_name(batch_name) or 1
                sample_label = display_sample_label(num, batch_name)
                if self._ask_yes_no(
                    "Empty Sample",
                    f'Remove empty Sample "{sample_label}"?',
                ):
                    delete_empty_batch(self._project_root, group, batch_name)
            self._refresh_sample_list()
        except (ValueError, OSError) as e:
            gui_dialogs.warning(self, "Purge", str(e))

    def _ctx_delete_file(self, sample_id: str, meta: dict[str, Any]) -> None:
        if self._project_root is None:
            return
        if not self._ask_yes_no(
            "Remove Sample",
            "Remove this sample and its imported video from the workspace?",
            informative=(
                "This removes its metadata, annotations, previews, and processed "
                "outputs. The workspace's copied video data can be removed in the "
                "next step if you choose."
            ),
        ):
            return
        remove_raw = self._ask_remove_workspace_raw()
        if remove_raw is None:
            return
        try:
            delete_sample_from_batch(
                self._project_root,
                sample_id,
                remove_workspace_raw=remove_raw,
            )
            group = str(meta.get("group", ""))
            batch_name = str(meta.get("batch_name", ""))
            self._invalidate_tracking_result_for_sample(sample_id)
            self._set_active_sample(None)
            self._after_purge_refresh()
            if group and batch_name and not batch_has_samples(
                self._project_root, group, batch_name
            ):
                num = parse_batch_number_from_name(batch_name) or 1
                sample_label = display_sample_label(num, batch_name)
                if self._ask_yes_no(
                    "Empty Sample",
                    f'Remove empty Sample "{sample_label}"?',
                ):
                    delete_empty_batch(self._project_root, group, batch_name)
                    self._refresh_sample_list()
        except (ValueError, OSError) as e:
            gui_dialogs.critical(self, "Delete Failed", str(e))

    def _ctx_purge_batch_annotations(self, group: str, batch_name: str) -> None:
        if self._project_root is None:
            return
        num = parse_batch_number_from_name(batch_name) or 1
        sample_label = display_sample_label(num, batch_name)
        if not self._ask_yes_no(
            "Clear Sample Annotations",
            f"Clear annotations and processed outputs for {sample_label}?",
            informative=(
                "Data entries and the workspace's copied video data will be kept."
            ),
        ):
            return
        try:
            stats = purge_batch_annotations(self._project_root, group, batch_name)
            self._after_purge_refresh()
            self._show_purge_summary("Purge Complete", stats)
        except (ValueError, OSError) as e:
            gui_dialogs.warning(self, "Purge", str(e))

    def _ctx_complete_batch_purge(self, group: str, batch_name: str) -> None:
        if self._project_root is None:
            return
        if not self._confirm_typed_phrase(
            "Complete Sample Purge",
            "This will completely remove this Sample from the workspace, including "
            "its label, data entries, annotations, previews, and processed outputs. "
            "You can optionally remove the workspace's copied video data next. "
            "Files outside this workspace are not deleted. This cannot be undone.",
            "PURGE SAMPLE",
        ):
            QMessageBox.information(
                self, "Cancelled", 'Type exactly "PURGE SAMPLE" to run this action.'
            )
            return
        remove_raw = self._ask_remove_workspace_raw(
            text="Also remove the workspace's copied video data for this Sample?",
        )
        if remove_raw is None:
            return
        try:
            stats = complete_batch_purge(
                self._project_root,
                group,
                batch_name,
                remove_workspace_raw=remove_raw,
            )
            self._current_sample = None
            self._after_purge_refresh()
            self._show_purge_summary("Complete Sample Purge", stats)
        except (ValueError, OSError) as e:
            gui_dialogs.warning(self, "Purge", str(e))

    def _current_selection_in_batch(self, group: str, batch_name: str) -> bool:
        if not self._current_sample:
            return False
        return (
            str(self._current_sample.get("group", "")) == group
            and sanitize_batch_name(str(self._current_sample.get("batch_name", "")))
            == sanitize_batch_name(batch_name)
        )

    def _clear_preview_before_sample_delete(
        self, group: str, batch_name: str
    ) -> None:
        if (
            self._current_selection_in_batch(group, batch_name)
            or self._preview_mode == "cropped_tracking"
        ):
            self.reset_preview_state(
                clear_image=True,
                placeholder=self._SELECT_SAMPLE_HINT,
            )

    def _delete_one_sample_canonical(
        self, group: str, batch_name: str
    ) -> dict[str, Any]:
        """Canonical single-sample deletion without confirmation or UI refresh."""
        sample_name = sanitize_batch_name(batch_name)
        has_files = batch_has_samples(self._project_root, group, batch_name)
        if has_files:
            stats = delete_sample_and_artifacts(
                self._project_root,
                group,
                batch_name,
                remove_workspace_raw=True,
            )
        else:
            delete_empty_batch(self._project_root, group, batch_name)
            stats = {"batch_name": sample_name, "empty": True}
        self._clear_preview_before_sample_delete(group, batch_name)
        return stats

    def _ctx_delete_selected_samples(
        self,
        sample_ids: list[str],
        *,
        group_name: str | None = None,
    ) -> None:
        if self._project_root is None or not sample_ids:
            return
        targets: list[tuple[str, str, str]] = []
        for sid in sample_ids:
            row = self._persisted_sample_row_for_id(sid)
            if not row:
                item = self._find_sample_tree_item(sid)
                meta = self._tree_item_meta(item) if item is not None else None
                if not meta:
                    continue
                row = meta
            group = str(row.get("group", "")).strip()
            batch_name = str(row.get("batch_name", "")).strip()
            if group and batch_name:
                targets.append((sid, group, batch_name))
        if not targets:
            return
        if not self._confirm_delete_samples(
            len(targets), group_name=group_name
        ):
            return
        failures: list[str] = []
        deleted = 0
        current_id = str(self.__dict__.get("_current_sample_id") or "")
        for sid, group, batch_name in targets:
            try:
                self._delete_one_sample_canonical(group, batch_name)
                deleted += 1
                self._invalidate_tracking_result_for_sample(sid)
            except (ValueError, OSError) as exc:
                label = self._sample_display_label_for_id(sid)
                failures.append(f"{label}: {exc}")
        if current_id and any(sid == current_id for sid, _g, _b in targets):
            self._set_active_sample(None)
        self._after_purge_refresh()
        self._refresh_analysis_if_visible()
        if failures:
            failed_text = "\n".join(f"  • {item}" for item in failures)
            gui_dialogs.warning(
                self,
                "Delete Samples",
                f"Deleted {deleted} of {len(targets)} sample(s).\n\n"
                f"Failed:\n{failed_text}",
            )

    def _ctx_delete_batch(self, group: str, batch_name: str) -> None:
        if self._project_root is None:
            return
        sample_name = sanitize_batch_name(batch_name)
        if not self._confirm_delete_samples(count=1):
            return
        try:
            self._delete_one_sample_canonical(group, batch_name)
            self._set_active_sample(None)
            self._after_purge_refresh()
            self._refresh_analysis_if_visible()
        except (ValueError, OSError) as e:
            gui_dialogs.warning(self, "Delete Sample", str(e))

    def _menu_purge_filtered(self) -> None:
        if self._project_root is None:
            return
        dlg = PurgeFilteredDialog(self, self._project_root)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        ids = dlg.selected_sample_ids()
        if not ids:
            gui_dialogs.information(self, "Purge", "No samples match the filters.")
            return
        if not self._ask_yes_no(
            "Confirm Filtered Purge",
            f"Clear annotations and processed outputs for {len(ids)} Sample(s)?",
            informative="The workspace's copied video data will be kept.",
        ):
            return
        stats = purge_filtered_samples(self._project_root, ids)
        self._refresh_sample_list()
        QMessageBox.information(
            self,
            "Purge Complete",
            f"Updated {stats['samples_updated']} sample(s).",
        )

    def _menu_delete_empty_batch(self) -> None:
        if self._project_root is None:
            return
        group = self._ensure_filter_group_valid()
        batch_name = pick_empty_batch_name(self, self._project_root, group)
        if not batch_name:
            return
        num = parse_batch_number_from_name(batch_name) or 1
        sample_label = display_sample_label(num, batch_name)
        if not self._ask_yes_no(
            "Delete Empty Sample",
            f'Remove empty Sample "{sample_label}" from this Condition Group?',
        ):
            return
        try:
            delete_empty_batch(self._project_root, group, batch_name)
            self._after_purge_refresh()
        except ValueError as e:
            gui_dialogs.warning(self, "Delete Sample", str(e))

    def _menu_delete_file_from_batch(self) -> None:
        if self._project_root is None or self._current_sample is None:
            gui_dialogs.warning(self, "Delete", "Select a sample in Explorer first.")
            return
        sid = str(self._current_sample["sample_id"])
        self._ctx_delete_file(sid, self._current_sample)

    def _menu_review_batch(self) -> None:
        self._refresh_sample_list()

    def _menu_how_to_run(self) -> None:
        readme = resource_path("README.md")
        text = (
            "Typical workflow:\n\n"
            "1. Create or open a workspace (File menu).\n"
            "2. Create a Condition Group and import VIDEO (AVI/MP4) and/or "
            "IMAGE (JPG/JPEG/PNG/TIF/TIFF) samples.\n"
            "3. Review the CellRegion, set the Measurement Cutoff, and place "
            "a Nucleus when Toward Nucleus or Orientation is required.\n"
            "4. Set per-sample scientific calibration (acquisition interval "
            "and µm/pixel). Playback FPS is not biological timing.\n"
            "5. Run Metrics, inspect Sample Results, then compare Condition "
            "Groups in Analysis.\n"
        )
        if readme.is_file():
            text += f"\nFor installation and setup, see:\n{readme}"
        gui_dialogs.information(self, "Getting Started", text)

    def _menu_about(self) -> None:
        QMessageBox.about(
            self,
            "About ActinTrackCV",
            f"ActinTrackCV {__version__}\n\n"
            "ActinTrackCV analyzes Arabidopsis reproductive-cell F-actin "
            "fluorescence microscopy (VIDEO: AVI/MP4; IMAGE: JPG/JPEG/PNG/TIF/TIFF).\n\n"
            "VIDEO metrics: General Movement, Optical Flow, and Toward Nucleus. "
            "IMAGE metric: structural F-actin Orientation "
            "(0° radial · 90° tangential).\n\n"
            "Review the CellRegion, set the Measurement Cutoff, place a Nucleus "
            "when required, and set per-sample scientific calibration before "
            "Run Metrics. Playback FPS is not biological timing.",
        )

    def _confirm_project_root_if_source_folder(self, root: Path) -> Optional[Path]:
        if root.resolve() != DEFAULT_SOURCE_ROOT.resolve():
            return root
        reply = QMessageBox.question(
            self,
            "Use workspace?",
            "Use the default workspace folder instead of the development source folder?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            return self._workspace_root
        return root if reply == QMessageBox.StandardButton.No else None


def run_app() -> None:
    breadcrumb("app start", version=__version__)
    _install_gui_exception_reporting()
    app = QApplication(sys.argv)
    app.setApplicationName("ActinTrackCV")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("ActinTrackCV")
    from actintrack_app.gui_styles import apply_application_design_system

    apply_application_design_system(app)
    icon = _app_qicon()
    if icon is not None:
        app.setWindowIcon(icon)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


def _install_gui_exception_reporting() -> None:
    """Report uncaught callback exceptions without swallowing them.

    Preserves the full traceback via logging/breadcrumb and shows a concise
    dialog when a Qt application is available. The previous excepthook still
    runs so failures remain visible to developers and crash reporters.
    """
    import traceback

    previous = sys.excepthook

    def _hook(exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        details = "".join(traceback.format_exception(exc_type, exc, tb))
        breadcrumb(
            "uncaught_gui_exception",
            exception_type=getattr(exc_type, "__name__", str(exc_type)),
            exception=str(exc),
            traceback_tail=details[-2500:],
        )
        app = QApplication.instance()
        if app is not None:
            try:
                QMessageBox.critical(
                    None,
                    "Unexpected Error",
                    (
                        f"{getattr(exc_type, '__name__', 'Error')}: {exc}\n\n"
                        "The action did not complete. See the application log "
                        "for the full traceback."
                    ),
                )
            except Exception:
                pass
        previous(exc_type, exc, tb)

    sys.excepthook = _hook
