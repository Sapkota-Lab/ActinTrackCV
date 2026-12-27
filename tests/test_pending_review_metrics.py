"""Pending nucleus/ROI review blocks orientation until Approve Review."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox

from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.manual_measurement_run import evaluate_manual_measurement_setup
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    ManualMeasurementSettings,
    save_manual_measurement_settings,
)
from actintrack_app.manual_trace_dialog import TraceFilamentsDialog
from actintrack_app.manual_track_persistence import save_manual_tracks
from actintrack_app.manual_tracks import add_track, confirm_frame, new_manual_track_document
from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.metadata import get_sample_annotation, save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.schema_compat import (
    draft_structural_orientation_path,
    draft_video_structural_orientation_path,
)


RAW_W, RAW_H = 64, 48
PATH = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))


def _frame(value: int = 40) -> np.ndarray:
    frame = np.full((RAW_H, RAW_W, 3), int(value), dtype=np.uint8)
    frame[8:16, 8:16] = (255, value, 0)
    cv2.line(frame, (10, 12), (40, 30), (220, 220, 220), 2)
    return frame


def _write_video(path: Path) -> bool:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (RAW_W, RAW_H)
    )
    if not writer.isOpened():
        writer.release()
        return False
    try:
        for value in (30, 90, 150):
            writer.write(_frame(value))
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


class PendingReviewMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace(self, kind: str) -> tuple[Path, str, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        if kind == "image":
            source = tmp / "cell.png"
            cv2.imwrite(str(source), _frame())
        else:
            source = tmp / "clip.avi"
            if not _write_video(source):
                self.skipTest("MJPG encoder is unavailable")
        _batch, row = create_sample_from_data(root, breed, source)
        return root, str(row["sample_id"]), root / str(row["stored_path"])

    def _open_active(self, root: Path, sample_id: str) -> MainWindow:
        with patch("actintrack_app.gui.default_workspace_root", return_value=root), patch(
            "actintrack_app.gui.DEFAULT_SOURCE_ROOT", root
        ):
            window = MainWindow()
        window.show()
        QApplication.processEvents()
        row = window._sample_row_for_id(sample_id)
        window._set_active_sample(row)
        window._load_sample_data_context()
        QApplication.processEvents()
        cutoff = window._cutoff_boundary
        self.assertIsNotNone(cutoff)
        window.on_nucleus_placed(20.0, float(cutoff.y))
        QApplication.processEvents()
        self.addCleanup(window.close)
        return window

    def _keep_pending_with_measurable_geometry(
        self, window: MainWindow, root: Path, sample_id: str, stored: Path
    ) -> None:
        crop = RectROI(8, 8, 48, 32)
        row = window._sample_row_for_id(sample_id) or {}
        save_sample_crop_annotation(
            root / METADATA_DIR / CROP_METADATA_JSON,
            sample_id,
            build_sample_annotation(
                sample_id=sample_id,
                group=str(row.get("group", "")),
                batch_name=str(row.get("batch_name", stored.stem)),
                batch_id=str(row.get("batch_id", "")),
                original_file=str(row.get("original_filename", stored.name)),
                stored_raw_path=str(row.get("stored_path", "")),
                reference_frame_index=0,
                orientation=OrientationState(),
                roi=crop,
                original_dimensions={"width": RAW_W, "height": RAW_H},
                oriented_dimensions={"width": RAW_W, "height": RAW_H},
                annotation_source="auto_suggested",
                review_status="pending",
                requires_review=True,
                nucleus_reference=NucleusReference(x=20.0, y=36.0),
                cutoff_boundary=CutoffBoundary(y=36.0),
                cell_region=CellRegion.from_rect(crop),
            ),
        )
        window._load_sample_data_context()
        QApplication.processEvents()

    def _prepare_manual(self, root: Path, sample_id: str, stored: Path) -> None:
        document = new_manual_track_document(
            sample_id=sample_id,
            source_path=str(stored),
            source_filename=stored.name,
            raw_width=RAW_W,
            raw_height=RAW_H,
        )
        add_track(
            document,
            track_id="trk_a",
            name="Cable",
            color="#4fc3f7",
            start_frame=0,
        )
        confirm_frame(document, "trk_a", 0, PATH)
        save_manual_tracks(root, document)
        save_manual_measurement_settings(
            root, sample_id, ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True)
        )

    def _result_texts(self, window: MainWindow) -> str:
        window._update_sample_results_panel()
        QApplication.processEvents()
        return " ".join(
            label.text()
            for label in window._sample_results_rows_host.findChildren(QLabel)
            if label.text()
        )

    def _exercise(self, kind: str) -> None:
        root, sample_id, stored = self._workspace(kind)
        window = self._open_active(root, sample_id)
        self._keep_pending_with_measurable_geometry(window, root, sample_id, stored)
        self._prepare_manual(root, sample_id, stored)
        self.assertTrue(window._sample_nucleus_pending_review(sample_id))
        ann = get_sample_annotation(root, sample_id) or {}
        self.assertEqual(str(ann.get("review_status")), "pending")
        setup = evaluate_manual_measurement_setup(
            root,
            sample_id,
            nucleus_pending_review=window._sample_nucleus_pending_review(sample_id),
        )
        self.assertFalse(setup.eligible)
        self.assertIn("pending review", (setup.reason or "").lower())
        self.assertFalse(window.btn_approve_review.isHidden())
        self.assertTrue(window.btn_approve_review.isEnabled())
        self.assertIn("Approve Review", window.lbl_pending_review_hint.text())

        dialog = TraceFilamentsDialog(
            window,
            root=root,
            sample_id=sample_id,
            media_path=stored,
            orientation=window._orientation,
        )
        dialog.show()
        QApplication.processEvents()
        self.assertFalse(dialog.btn_run_metrics.isEnabled())
        self.assertIn("pending review", dialog.btn_run_metrics.toolTip().lower())
        self.assertIn("Approve Review", dialog.lbl_measurement.text())

        if kind == "image":
            self.assertFalse(window.btn_run_metrics.isEnabled())
            self.assertEqual(
                window._workflow_snapshot_for_current().run_metrics_block_reason(),
                "Nucleus is pending review",
            )
            self.assertEqual(
                window.run_metrics_for_sample_id(sample_id),
                "unavailable",
            )
            self.assertFalse(draft_structural_orientation_path(root, sample_id).is_file())
        else:
            eligibility = window._video_eligibility_for_sample(sample_id)
            self.assertTrue(eligibility.motion_eligible)
            self.assertFalse(eligibility.structural_eligible)
            self.assertEqual(
                eligibility.structural_block_reason, "Nucleus is pending review"
            )
            self.assertTrue(window.btn_run_metrics.isEnabled())
            status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "analyzed")
            self.assertFalse(
                draft_video_structural_orientation_path(root, sample_id).is_file()
            )
            texts = self._result_texts(window)
            self.assertIn("Nucleus is pending review", texts)
            self.assertNotIn("Manual Filament Orientation (pooled median)", texts)

        with patch.object(QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok):
            dialog._run_metrics_from_editor()
        self.assertNotEqual(
            dialog.lbl_run_outcome.text(),
            "Analysis → Manual Filament Orientation",
        )
        self.assertFalse(dialog._manual_result_is_current())
        dialog.close()

        window.btn_approve_review.click()
        QApplication.processEvents()
        self.assertFalse(window._sample_nucleus_pending_review(sample_id))
        self.assertTrue(window.btn_approve_review.isHidden())
        setup = evaluate_manual_measurement_setup(root, sample_id)
        self.assertTrue(setup.eligible)

        dialog = TraceFilamentsDialog(
            window,
            root=root,
            sample_id=sample_id,
            media_path=stored,
            orientation=window._orientation,
        )
        dialog.show()
        QApplication.processEvents()
        self.assertTrue(dialog.btn_run_metrics.isEnabled())
        with patch.object(QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok):
            dialog._run_metrics_from_editor()
        self.assertTrue(dialog._manual_result_is_current())
        self.assertEqual(
            dialog.lbl_run_outcome.text(),
            "Analysis → Manual Filament Orientation",
        )
        if kind == "image":
            self.assertTrue(draft_structural_orientation_path(root, sample_id).is_file())
        else:
            self.assertTrue(
                draft_video_structural_orientation_path(root, sample_id).is_file()
            )
        dialog.close()
        window._autosave_roi(quiet=True)
        self.assertFalse(window._sample_nucleus_pending_review(sample_id))

    def test_pending_image_resolves_then_runs(self) -> None:
        self._exercise("image")

    def test_pending_video_resolves_then_runs(self) -> None:
        self._exercise("video")


if __name__ == "__main__":
    unittest.main()
