"""Application menu bar and purge/cleanup dialogs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from actintrack_app.condition_group_manager import list_condition_group_records
from actintrack_app.gui_user_strings import processing_status_display

if TYPE_CHECKING:
    from actintrack_app.gui import MainWindow


class PurgeFilteredDialog(QDialog):
    def __init__(self, parent: QWidget, root: Path):
        super().__init__(parent)
        self.setWindowTitle("Filtered Cleanup — Preview")
        self._root = Path(root).resolve()
        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.combo_group = QComboBox()
        self.combo_group.addItem("(any condition group)", "")
        for record in list_condition_group_records(self._root):
            self.combo_group.addItem(record.name, record.id)
        self.edit_batch = QLineEdit()
        self.edit_batch.setPlaceholderText("Sample name or number (optional)")
        self.combo_status = QComboBox()
        self.combo_status.addItem("(any status)", "")
        for code in (
            "raw_imported",
            "unannotated",
            "imported",
            "roi_marked",
            "roi_propagated_needs_review",
            "roi_approved",
            "processed",
            "motion_index_generated",
            "motion_index_failed",
            "failed",
            "missing_file",
        ):
            self.combo_status.addItem(processing_status_display(code), code)
        self.combo_file_type = QComboBox()
        self.combo_file_type.addItem("(any type)", "")
        self.combo_file_type.addItem("Video (AVI/MP4)", "video")
        self.combo_annotation = QComboBox()
        self.combo_annotation.addItem("(any)", "")
        self.combo_annotation.addItem("Manual", "manual")
        self.combo_annotation.addItem("Propagated", "propagated")
        self.combo_annotation.addItem("Automatic", "automatic")
        self.combo_review = QComboBox()
        self.combo_review.addItem("(any)", "")
        self.combo_review.addItem("Pending", "pending")
        self.combo_review.addItem("Approved", "approved")
        self.combo_review.addItem("Rejected", "rejected")
        form.addRow("Condition Group:", self.combo_group)
        form.addRow("Sample name/number:", self.edit_batch)
        form.addRow("Sample status:", self.combo_status)
        form.addRow("File type:", self.combo_file_type)
        form.addRow("Annotation source:", self.combo_annotation)
        form.addRow("Review status:", self.combo_review)
        layout.addLayout(form)

        self.list_preview = QListWidget()
        layout.addWidget(
            QLabel(
                "Matching samples (annotations and processed outputs will be removed):"
            )
        )
        layout.addWidget(self.list_preview)

        btn_row = QHBoxLayout()
        self.btn_refresh = QPushButton("Update Preview")
        self.btn_refresh.clicked.connect(self._update_preview)
        btn_row.addWidget(self.btn_refresh)
        layout.addLayout(btn_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._update_preview()

    def _filters(self) -> dict:
        from actintrack_app.batch_manager import sanitize_batch_name

        group = self.combo_group.currentData() or None
        batch_text = self.edit_batch.text().strip()
        batch_name = None
        batch_number = None
        if batch_text:
            if batch_text.isdigit():
                batch_number = int(batch_text)
            else:
                batch_name = batch_text
        status = self.combo_status.currentData() or None
        if status == "":
            status = None
        file_type = self.combo_file_type.currentData() or None
        if file_type == "":
            file_type = None
        ann = self.combo_annotation.currentData()
        annotation_source = None if ann in (None, "") else str(ann)
        rev = self.combo_review.currentData()
        review_status = None if rev in (None, "") else str(rev)
        return {
            "group": group or None,
            "batch_name": batch_name,
            "batch_number": batch_number,
            "processing_status": status,
            "file_type": file_type,
            "annotation_source": annotation_source,
            "review_status": review_status,
        }

    def _update_preview(self) -> None:
        from actintrack_app.purge_manager import filter_samples_for_purge

        self.list_preview.clear()
        df = filter_samples_for_purge(self._root, **self._filters())
        for _, row in df.iterrows():
            self.list_preview.addItem(
                f"{row['sample_id']}  {row.get('final_export_name', '')}  "
                f"[{processing_status_display(str(row.get('processing_status', '')))}]  "
                f"{row.get('original_filename', '')}"
            )
        if df.empty:
            self.list_preview.addItem("(no samples match filters)")

    def selected_sample_ids(self) -> list[str]:
        from actintrack_app.purge_manager import filter_samples_for_purge

        df = filter_samples_for_purge(self._root, **self._filters())
        return df["sample_id"].astype(str).tolist()


class GlobalPurgeConfirmDialog(QDialog):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle("Purge All Annotated/Processed Data")
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "This will delete all annotations, ROI selections, previews, "
                "processed outputs, and exported cropped files across the workspace. "
                "Copied video data in the workspace will be kept. This cannot be undone."
            )
        )
        layout.addWidget(QLabel("Type PURGE to confirm:"))
        self.edit_confirm = QLineEdit()
        layout.addWidget(self.edit_confirm)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._try_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _try_accept(self) -> None:
        if self.edit_confirm.text().strip() == "PURGE":
            self.accept()
        else:
            QMessageBox.warning(
                self,
                "Confirmation Required",
                'You must type exactly "PURGE" to continue.',
            )


def setup_application_menus(window: "MainWindow") -> None:
    """File / Workspace / Sample / Analysis / Help — native menu bar."""
    mb = window.menuBar()

    file_menu = mb.addMenu("&File")
    act_new = QAction("&New Workspace…", window)
    act_new.triggered.connect(window._menu_new_workspace)
    file_menu.addAction(act_new)

    act_open = QAction("&Open Workspace…", window)
    act_open.triggered.connect(window._on_select_project)
    file_menu.addAction(act_open)

    window._recent_menu = file_menu.addMenu("Recent &Workspaces")
    window._refresh_recent_menu()

    file_menu.addSeparator()
    act_exit = QAction("E&xit", window)
    act_exit.triggered.connect(window.close)
    file_menu.addAction(act_exit)

    ws_menu = mb.addMenu("&Workspace")
    act_refresh = QAction("&Refresh Workspace", window)
    act_refresh.triggered.connect(window._menu_refresh_workspace)
    ws_menu.addAction(act_refresh)

    act_open_folder = QAction("Open Workspace &Folder", window)
    act_open_folder.triggered.connect(window._menu_open_workspace_folder)
    ws_menu.addAction(act_open_folder)

    act_remove_missing = QAction("Remove Missing Files…", window)
    act_remove_missing.setToolTip(
        "Remove Samples whose copied video data is missing from the workspace."
    )
    act_remove_missing.triggered.connect(window._on_remove_missing_samples)
    ws_menu.addAction(act_remove_missing)

    ws_menu.addSeparator()
    act_new_group = QAction("New &Condition Group…", window)
    act_new_group.triggered.connect(window._on_create_condition_group)
    ws_menu.addAction(act_new_group)

    act_rename_group = QAction("Rename Condition &Group…", window)
    act_rename_group.triggered.connect(window._on_rename_condition_group)
    ws_menu.addAction(act_rename_group)

    act_delete_group = QAction("Delete Condition &Group…", window)
    act_delete_group.triggered.connect(window._on_delete_condition_group)
    ws_menu.addAction(act_delete_group)

    ws_menu.addSeparator()
    from actintrack_app.purge_cleanup_dialog import open_purge_cleanup_dialog

    act_purge_cleanup = QAction("Purge / &Cleanup…", window)
    act_purge_cleanup.triggered.connect(lambda: open_purge_cleanup_dialog(window))
    ws_menu.addAction(act_purge_cleanup)

    act_purge_filtered = QAction("Advanced Filtered Cleanup…", window)
    act_purge_filtered.triggered.connect(window._menu_purge_filtered)
    ws_menu.addAction(act_purge_filtered)

    sample_menu = mb.addMenu("&Sample")
    act_create = QAction("&Add Sample…", window)
    act_create.triggered.connect(window._on_add_sample)
    sample_menu.addAction(act_create)

    act_rename = QAction("&Rename Sample…", window)
    act_rename.triggered.connect(window._on_rename_batch)
    sample_menu.addAction(act_rename)

    act_trace = QAction("&Trace Filaments…", window)
    act_trace.setToolTip("Trace named F-actin filaments on the current video sample.")
    act_trace.triggered.connect(window._on_trace_filaments)
    act_trace.setEnabled(False)
    sample_menu.addAction(act_trace)
    window._act_trace_filaments = act_trace

    analysis_menu = mb.addMenu("&Analysis")
    act_view_analysis = QAction("View &Analysis…", window)
    act_view_analysis.triggered.connect(window.show_analysis_view)
    analysis_menu.addAction(act_view_analysis)
    act_manual_orientation = QAction("Manual &Filament Orientation…", window)
    act_manual_orientation.setToolTip(
        "Review saved manual Filament Orientation for the current video sample."
    )
    act_manual_orientation.triggered.connect(window._on_manual_filament_orientation)
    act_manual_orientation.setEnabled(False)
    analysis_menu.addAction(act_manual_orientation)
    window._act_manual_filament_orientation = act_manual_orientation

    help_menu = mb.addMenu("&Help")
    act_how = QAction("Getting Started…", window)
    act_how.triggered.connect(window._menu_how_to_run)
    help_menu.addAction(act_how)

    act_about = QAction("About ActinTrackCV", window)
    act_about.triggered.connect(window._menu_about)
    help_menu.addAction(act_about)


def refresh_recent_workspaces_menu(window: "MainWindow") -> None:
    from actintrack_app.recent_workspaces import load_recent

    window._recent_menu.clear()
    if window._project_root is None:
        empty = window._recent_menu.addAction("(none)")
        empty.setEnabled(False)
        return
    paths = load_recent(window._project_root)
    if not paths:
        empty = window._recent_menu.addAction("(none)")
        empty.setEnabled(False)
        return
    for p in paths:
        act = QAction(p, window)
        act.triggered.connect(
            lambda checked=False, path=p: window._load_project(
                Path(path), "Recent workspace"
            )
        )
        window._recent_menu.addAction(act)
