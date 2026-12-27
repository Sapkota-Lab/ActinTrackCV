"""Delete Filament from the Trace Filaments context menu."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QLabel, QMenu, QMessageBox

from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.manual_filament_orientation_display import (
    load_manual_filament_orientation_display,
)
from actintrack_app.manual_measurement_persistence import load_manual_measurement_snapshot
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    ManualMeasurementSettings,
    save_manual_measurement_settings,
)
from actintrack_app.manual_trace_dialog import TraceFilamentsDialog
from actintrack_app.manual_track_persistence import load_manual_tracks
from actintrack_app.metadata import save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import (
    draft_manual_measurements_path,
    draft_structural_orientation_path,
    draft_video_structural_orientation_path,
)
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR


RAW_W, RAW_H = 64, 48
PATH_A = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))
PATH_B = ((12.0, 14.0), (30.0, 22.0), (42.0, 32.0))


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
        for value in (30, 90, 150, 210):
            writer.write(_frame(value))
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


class ManualFilamentDeleteTests(unittest.TestCase):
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
        sample_id = str(row["sample_id"])
        stored = root / str(row["stored_path"])
        crop = RectROI(8, 8, 48, 32)
        save_sample_crop_annotation(
            root / METADATA_DIR / CROP_METADATA_JSON,
            sample_id,
            build_sample_annotation(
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
            ),
        )
        save_manual_measurement_settings(
            root, sample_id, ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True)
        )
        return root, sample_id, stored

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
        self.addCleanup(window.close)
        return window

    def _open_dialog(
        self, window: MainWindow, root: Path, sample_id: str, stored: Path
    ) -> TraceFilamentsDialog:
        dialog = TraceFilamentsDialog(
            window,
            root=root,
            sample_id=sample_id,
            media_path=stored,
            orientation=window._orientation,
        )
        dialog.show()
        QApplication.processEvents()
        self.addCleanup(dialog.close)
        return dialog

    def _add_confirmed(
        self, dialog: TraceFilamentsDialog, name: str, path, *, extra_frame: bool
    ) -> str:
        track_id = dialog.session.add_named_track(name)
        dialog.session.begin_edit()
        for point in path:
            dialog.session.add_point(*point)
        dialog.session.confirm_edit()
        if extra_frame:
            dialog.session.set_frame(1)
            dialog.session.begin_edit()
            dialog.session.confirm_edit()
            dialog.session.set_frame(0)
        dialog._refresh()
        return track_id

    def _context_action(self, dialog: TraceFilamentsDialog, row: int, label: str):
        item = dialog.list_tracks.item(row)
        pos = dialog.list_tracks.visualItemRect(item).center()

        def _choose(menu, *_args, **_kwargs):
            for action in menu.actions():
                if action.text() == label:
                    return action
            return None

        with patch.object(QMenu, "exec", _choose):
            dialog._on_track_context_menu(pos)
        QApplication.processEvents()

    def _result_texts(self, window: MainWindow) -> str:
        window._update_sample_results_panel()
        QApplication.processEvents()
        return " ".join(
            label.text()
            for label in window._sample_results_rows_host.findChildren(QLabel)
            if label.text()
        )

    def test_delete_confirm_defaults_to_cancel_and_names_the_track(self) -> None:
        root, sample_id, stored = self._workspace("image")
        window = self._open_active(root, sample_id)
        dialog = self._open_dialog(window, root, sample_id, stored)
        self._add_confirmed(dialog, "Cable A", PATH_A, extra_frame=False)
        seen: dict[str, object] = {}

        def _inspect(box: QMessageBox) -> int:
            seen["text"] = box.text()
            seen["info"] = box.informativeText()
            seen["default"] = box.defaultButton().text() if box.defaultButton() else ""
            return 0

        with patch.object(QMessageBox, "exec", _inspect):
            self.assertFalse(dialog._confirm_delete_filament("Cable A"))
        self.assertIn("Cable A", str(seen["text"]))
        self.assertIn("entire track across all frames", str(seen["info"]))
        self.assertEqual(seen["default"], "Cancel")

    def _exercise_delete(self, kind: str) -> None:
        root, sample_id, stored = self._workspace(kind)
        window = self._open_active(root, sample_id)
        dialog = self._open_dialog(window, root, sample_id, stored)
        extra = kind == "video"
        first = self._add_confirmed(dialog, "Cable A", PATH_A, extra_frame=extra)
        second = self._add_confirmed(dialog, "Cable B", PATH_B, extra_frame=extra)
        window.btn_run_metrics.click()
        QApplication.processEvents()
        self.assertIsNotNone(load_manual_measurement_snapshot(root, sample_id))
        if kind == "image":
            automatic = draft_structural_orientation_path(root, sample_id)
        else:
            automatic = draft_video_structural_orientation_path(root, sample_id)
        self.assertTrue(automatic.is_file())
        automatic_bytes = automatic.read_bytes()

        with patch.object(dialog, "_confirm_delete_filament", return_value=False):
            self._context_action(dialog, 0, "Delete Filament…")
        loaded = load_manual_tracks(root, sample_id)
        assert loaded is not None
        self.assertEqual([track.track_id for track in loaded.tracks], [first, second])

        dialog.session.select_track(first)
        dialog.session.begin_edit()
        dialog.session.add_point(11.0, 13.0)
        dialog._refresh()
        draft = list(dialog.session.draft_points)
        with patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Ok):
            self._context_action(dialog, 1, "Delete Filament…")
        self.assertTrue(dialog.session.editing)
        self.assertEqual(dialog.session.draft_points, draft)
        loaded = load_manual_tracks(root, sample_id)
        assert loaded is not None
        self.assertEqual(len(loaded.tracks), 2)
        dialog.session.cancel_edit()
        dialog._refresh()

        with patch.object(dialog, "_confirm_delete_filament", return_value=True) as confirm:
            self._context_action(dialog, 0, "Delete Filament…")
        confirm.assert_called_once_with("Cable A")
        loaded = load_manual_tracks(root, sample_id)
        assert loaded is not None
        self.assertEqual([track.track_id for track in loaded.tracks], [second])
        self.assertEqual(loaded.tracks[0].name, "Cable B")
        if extra:
            self.assertIn(0, loaded.tracks[0].decisions)
            self.assertIn(1, loaded.tracks[0].decisions)
        self.assertEqual(dialog.session.selected_track_id, second)
        display = load_manual_filament_orientation_display(
            root, sample_id, media_path=stored
        )
        self.assertFalse(display.is_current)
        self.assertTrue(automatic.is_file())
        self.assertEqual(automatic.read_bytes(), automatic_bytes)
        texts = self._result_texts(window)
        self.assertNotIn("Manual Filament Orientation (pooled median)", texts)

        dialog.session.undo_last()
        dialog._refresh()
        loaded = load_manual_tracks(root, sample_id)
        assert loaded is not None
        self.assertEqual([track.track_id for track in loaded.tracks], [first, second])
        if extra:
            self.assertIn(1, loaded.tracks[0].decisions)
        display = load_manual_filament_orientation_display(
            root, sample_id, media_path=stored
        )
        self.assertTrue(display.is_current)

        with patch.object(dialog, "_confirm_delete_filament", return_value=True):
            self._context_action(dialog, 0, "Delete Filament…")
            self._context_action(dialog, 0, "Delete Filament…")
        loaded = load_manual_tracks(root, sample_id)
        assert loaded is not None
        self.assertEqual(loaded.tracks, [])
        self.assertIsNone(dialog.session.selected_track_id)
        display = load_manual_filament_orientation_display(
            root, sample_id, media_path=stored
        )
        self.assertFalse(display.is_current)
        self.assertIsNone(display.video_pooled_median_deg)
        self.assertTrue(draft_manual_measurements_path(root, sample_id).is_file())
        self.assertTrue(automatic.is_file())
        self.assertEqual(automatic.read_bytes(), automatic_bytes)
        texts = self._result_texts(window)
        self.assertNotIn("Manual Filament Orientation (pooled median)", texts)
        self.assertIn("Manual Filament Orientation", texts)

    def test_image_delete_filament_invalidates_manual_only(self) -> None:
        self._exercise_delete("image")

    def test_video_delete_filament_invalidates_manual_only(self) -> None:
        self._exercise_delete("video")


if __name__ == "__main__":
    unittest.main()
