"""Active-sample image freshness, autosave, and nucleus labels."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QMessageBox

from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.manual_trace_dialog import TraceFilamentsDialog
from actintrack_app.metadata import save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR


RAW_W, RAW_H = 64, 48


def _image_frame() -> np.ndarray:
    frame = np.full((RAW_H, RAW_W, 3), 40, dtype=np.uint8)
    frame[8:16, 8:16] = (255, 40, 0)
    cv2.line(frame, (10, 12), (40, 30), (220, 220, 220), 2)
    return frame


def _write_video(path: Path) -> bool:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (RAW_W, RAW_H),
    )
    if not writer.isOpened():
        writer.release()
        return False
    try:
        for value in (30, 90, 150):
            frame = _image_frame()
            frame[:] = (value, value, value)
            cv2.line(frame, (10, 12), (40, 30), (220, 220, 220), 2)
            writer.write(frame)
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


class ImageMetricFreshnessTests(unittest.TestCase):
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
            cv2.imwrite(str(source), _image_frame())
        else:
            source = tmp / "clip.avi"
            if not _write_video(source):
                self.skipTest("MJPG encoder is unavailable")
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        stored = root / str(row["stored_path"])
        crop = RectROI(8, 8, 48, 32)
        ann = build_sample_annotation(
            sample_id=sample_id,
            group=breed,
            batch_name=str(row.get("batch_name", source.stem)),
            batch_id=str(row.get("batch_id", "")),
            original_file=str(row.get("original_filename", source.name)),
            stored_raw_path=str(row.get("stored_path", "")),
            reference_frame_index=0,
            orientation=OrientationState(),
            roi=crop,
            original_dimensions={"width": RAW_W, "height": RAW_H},
            oriented_dimensions={"width": RAW_W, "height": RAW_H},
            review_status="approved",
            nucleus_reference=NucleusReference(x=20.0, y=36.0),
            cutoff_boundary=CutoffBoundary(y=36.0),
            cell_region=CellRegion.from_rect(crop),
        )
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, ann)
        return root, sample_id, stored

    def _open_active(self, root: Path, sample_id: str) -> MainWindow:
        with patch("actintrack_app.gui.default_workspace_root", return_value=root), patch(
            "actintrack_app.gui.DEFAULT_SOURCE_ROOT", root
        ):
            window = MainWindow()
        window.show()
        QApplication.processEvents()
        row = window._sample_row_for_id(sample_id)
        self.assertIsNotNone(row)
        window._set_active_sample(row)
        window._load_sample_data_context()
        QApplication.processEvents()
        self.assertEqual(window._current_sample_id, sample_id)
        self.addCleanup(window.close)
        return window

    def _assert_current_image_run(self, window: MainWindow, sample_id: str) -> None:
        snap = window._workflow_snapshot_for_current()
        self.assertTrue(snap.metrics_present)
        self.assertFalse(snap.metrics_stale)
        self.assertNotEqual(snap.next_action_hint(), "Setup changed — run Metrics again.")
        self.assertEqual(window._metric_state_for_sample(sample_id), "analyzed")
        self.assertNotIn("Setup changed", window.lbl_workflow_next.text())

    def test_active_image_workbench_run_stays_current_after_autosave_and_refresh(self) -> None:
        root, sample_id, _stored = self._workspace("image")
        window = self._open_active(root, sample_id)
        window.btn_run_metrics.click()
        QApplication.processEvents()
        self._assert_current_image_run(window, sample_id)
        window._tracking_result_stale_by_sample[sample_id] = True
        window._optical_flow_stale_by_sample[sample_id] = True
        window._autosave_roi(quiet=True)
        window._refresh_display(keep_roi=True)
        window._update_metric_freshness_label()
        window._update_sample_results_panel()
        QApplication.processEvents()
        self._assert_current_image_run(window, sample_id)
        window._on_tracking_setting_changed()
        QApplication.processEvents()
        self._assert_current_image_run(window, sample_id)

    def test_active_image_trace_filaments_run_stays_current(self) -> None:
        root, sample_id, stored = self._workspace("image")
        window = self._open_active(root, sample_id)
        dialog = TraceFilamentsDialog(
            window,
            root=root,
            sample_id=sample_id,
            media_path=stored,
            orientation=window._orientation,
        )
        dialog.show()
        QApplication.processEvents()
        dialog.session.add_named_track("Cable")
        dialog.session.begin_edit()
        dialog.session.add_point(10.0, 12.0)
        dialog.session.add_point(28.0, 20.0)
        dialog.session.add_point(40.0, 30.0)
        dialog._confirm_trace()
        dialog.edit_spacing.setText("5")
        dialog.edit_spacing.editingFinished.emit()
        QApplication.processEvents()
        with patch.object(QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok):
            dialog._run_metrics_from_editor()
        dialog.close()
        QApplication.processEvents()
        window._autosave_roi(quiet=True)
        window._update_metric_freshness_label()
        self._assert_current_image_run(window, sample_id)

    def test_image_geometry_edit_marks_genuine_stale(self) -> None:
        root, sample_id, _stored = self._workspace("image")
        window = self._open_active(root, sample_id)
        window.btn_run_metrics.click()
        QApplication.processEvents()
        self._assert_current_image_run(window, sample_id)
        window._nucleus_reference = NucleusReference(x=22.0, y=36.0)
        window._autosave_roi(quiet=True)
        window._update_metric_freshness_label()
        QApplication.processEvents()
        snap = window._workflow_snapshot_for_current()
        self.assertTrue(snap.metrics_stale)
        self.assertEqual(snap.next_action_hint(), "Setup changed — run Metrics again.")
        self.assertEqual(window._metric_state_for_sample(sample_id), "stale")
        window.btn_run_metrics.click()
        QApplication.processEvents()
        self._assert_current_image_run(window, sample_id)

    def test_nucleus_label_switches_with_active_image_and_video(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        image_source = tmp / "cell.png"
        cv2.imwrite(str(image_source), _image_frame())
        video_source = tmp / "clip.avi"
        if not _write_video(video_source):
            self.skipTest("MJPG encoder is unavailable")
        ids = []
        for source in (image_source, video_source):
            _batch, row = create_sample_from_data(root, breed, source)
            sample_id = str(row["sample_id"])
            crop = RectROI(8, 8, 48, 32)
            ann = build_sample_annotation(
                sample_id=sample_id,
                group=breed,
                batch_name=str(row.get("batch_name", source.stem)),
                batch_id=str(row.get("batch_id", "")),
                original_file=str(row.get("original_filename", source.name)),
                stored_raw_path=str(row.get("stored_path", "")),
                reference_frame_index=0,
                orientation=OrientationState(),
                roi=crop,
                original_dimensions={"width": RAW_W, "height": RAW_H},
                oriented_dimensions={"width": RAW_W, "height": RAW_H},
                review_status="approved",
                nucleus_reference=NucleusReference(x=20.0, y=36.0),
                cutoff_boundary=CutoffBoundary(y=36.0),
                cell_region=CellRegion.from_rect(crop),
            )
            save_sample_crop_annotation(
                root / METADATA_DIR / CROP_METADATA_JSON, sample_id, ann
            )
            ids.append(sample_id)
        window = self._open_active(root, ids[0])
        self.assertEqual(window.lbl_nucleus_section.text(), "Nucleus")
        video_row = window._sample_row_for_id(ids[1])
        window._set_active_sample(video_row)
        window._load_sample_data_context()
        QApplication.processEvents()
        self.assertEqual(window._current_sample_id, ids[1])
        self.assertEqual(window.lbl_nucleus_section.text(), "Nucleus (optional)")
        image_row = window._sample_row_for_id(ids[0])
        window._set_active_sample(image_row)
        window._load_sample_data_context()
        QApplication.processEvents()
        self.assertEqual(window.lbl_nucleus_section.text(), "Nucleus")


if __name__ == "__main__":
    unittest.main()
