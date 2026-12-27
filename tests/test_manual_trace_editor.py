"""VO-5 Trace Filaments editor: decode, mapping, Qt interactions, and failures."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QInputDialog,
    QMenu,
    QMessageBox,
)

from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.manual_measurement_persistence import load_manual_measurement_snapshot
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    ManualMeasurementSettings,
    save_manual_measurement_settings,
)
from actintrack_app.manual_trace_decode import ManualTraceDecodeError, VerifiedVideoFrames
from actintrack_app.manual_trace_dialog import TraceFilamentsDialog
from actintrack_app.metadata import save_sample_crop_annotation
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.manual_trace_session import ManualTraceSession
from actintrack_app.manual_trace_view import LetterboxView, oriented_to_raw_point, raw_to_oriented_points
from actintrack_app.manual_track_persistence import load_manual_tracks
from actintrack_app.manual_tracks import (
    STATUS_CONFIRMED,
    STATUS_FINISHED,
    STATUS_MISSING,
    STATUS_PENDING,
    get_track,
    stored_decision,
)
from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.orientation import (
    OrientationState,
    RectROI,
    apply_orientation,
    oriented_frame_size,
)
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data


def _solid_frame(value: int, shape: tuple[int, int] = (48, 64)) -> np.ndarray:
    frame = np.full((shape[0], shape[1], 3), int(value), dtype=np.uint8)
    frame[8:16, 8:16] = (255, value, 0)
    return frame


def _write_video(path: Path, frames: list[np.ndarray]) -> bool:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        return False
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


def _write_png(path: Path) -> None:
    cv2.imwrite(str(path), _solid_frame(40, (32, 32)))


class ManualTraceDecodeAndViewTests(unittest.TestCase):
    def test_sequential_decode_returns_the_requested_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.avi"
            frames = [_solid_frame(value) for value in (20, 80, 140, 200)]
            if not _write_video(path, frames):
                self.skipTest("MJPG encoder is unavailable")
            reader = VerifiedVideoFrames(path)
            try:
                self.assertEqual(reader.frame_count, 4)
                second = reader.frame(2)
                first = reader.frame(0)
                self.assertGreater(float(second.mean()), float(first.mean()) + 40.0)
                with self.assertRaises(ManualTraceDecodeError):
                    reader.frame(9)
            finally:
                reader.close()

    def test_letterbox_and_orientation_round_trip_pixel_centers(self) -> None:
        orientation = OrientationState(mirror_y_axis=True, flipped_180=True)
        raw_width, raw_height = 64, 48
        oriented_w, oriented_h = oriented_frame_size(raw_width, raw_height, orientation)
        view = LetterboxView.fit(
            image_width=oriented_w,
            image_height=oriented_h,
            widget_width=400,
            widget_height=200,
            zoom=1.0,
        )
        raw = (12.0, 18.0)
        oriented = raw_to_oriented_points(
            (raw,),
            raw_width=raw_width,
            raw_height=raw_height,
            orientation=orientation,
        )[0]
        wx, wy = view.oriented_to_widget(*oriented)
        mapped = view.widget_to_oriented(wx, wy)
        self.assertIsNotNone(mapped)
        assert mapped is not None
        back = oriented_to_raw_point(
            mapped[0],
            mapped[1],
            raw_width=raw_width,
            raw_height=raw_height,
            orientation=orientation,
        )
        self.assertAlmostEqual(back[0], raw[0], places=6)
        self.assertAlmostEqual(back[1], raw[1], places=6)
        self.assertIsNone(view.widget_to_oriented(1.0, 1.0))


class ManualTraceEditorGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace_with_video(self) -> tuple[Path, str, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / "clip.avi"
        frames = [_solid_frame(value) for value in (30, 90, 150, 210)]
        if not _write_video(source, frames):
            self.skipTest("MJPG encoder is unavailable")
        _batch, row = create_sample_from_data(root, breed, source)
        return root, str(row["sample_id"]), root / str(row["stored_path"])

    def _open_window(self, root: Path) -> MainWindow:
        with patch("actintrack_app.gui.default_workspace_root", return_value=root), patch(
            "actintrack_app.gui.DEFAULT_SOURCE_ROOT", root
        ):
            window = MainWindow()
        window._project_root = root
        return window

    def _open_dialog(
        self,
        root: Path,
        sample_id: str,
        video_path: Path,
        *,
        orientation: OrientationState | None = None,
    ) -> TraceFilamentsDialog:
        dialog = TraceFilamentsDialog(
            None,
            root=root,
            sample_id=sample_id,
            video_path=video_path,
            orientation=orientation or OrientationState(),
        )
        dialog.show()
        QApplication.processEvents()

        def _close_dialog() -> None:
            dialog.session.cancel_edit()
            dialog.close()

        self.addCleanup(_close_dialog)
        return dialog

    def test_workbench_action_stays_available_for_video_and_image_preview_loads(self) -> None:
        root, sample_id, _stored = self._workspace_with_video()
        window = self._open_window(root)
        window.show()
        QApplication.processEvents()
        try:
            row = window._sample_row_for_id(sample_id)
            window._set_active_sample(row)
            window._load_sample_data_context()
            QApplication.processEvents()
            self.assertFalse(window.btn_trace_filaments.isHidden())
            self.assertTrue(window._act_trace_filaments.isEnabled())
            png = root.parent / "cell.png"
            _write_png(png)
            _batch, image_row = create_sample_from_data(root, str(row["group"]), png)
            window._set_active_sample(image_row if isinstance(image_row, dict) else dict(image_row))
            window._load_sample_data_context()
            QApplication.processEvents()
            self.assertEqual(
                window._sample_media_type_for_id(str(image_row["sample_id"])),
                SampleMediaType.IMAGE,
            )
            self.assertFalse(window.btn_trace_filaments.isHidden())
            self.assertTrue(window._act_trace_filaments.isEnabled())
            self.assertIsNotNone(window._base_frame)
        finally:
            window.close()

    def test_trace_confirm_reopen_and_orientation_round_trip(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        orientation = OrientationState(mirror_y_axis=True)
        dialog = self._open_dialog(root, sample_id, stored, orientation=orientation)
        dialog.edit_name.setText("Cable 1")
        dialog._add_track()
        dialog.session.begin_edit()
        raw_points = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))
        view = dialog.canvas.view()
        assert view is not None
        for raw in raw_points:
            oriented = raw_to_oriented_points(
                (raw,),
                raw_width=dialog.session.raw_width,
                raw_height=dialog.session.raw_height,
                orientation=orientation,
            )[0]
            wx, wy = view.oriented_to_widget(*oriented)
            QTest.mouseClick(
                dialog.canvas,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
                QPoint(int(round(wx)), int(round(wy))),
            )
            QApplication.processEvents()
        QTest.keyClick(dialog, Qt.Key.Key_Return)
        QApplication.processEvents()
        loaded = load_manual_tracks(root, sample_id)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        track = get_track(loaded, dialog.session.selected_track_id)
        self.assertEqual(track.name, "Cable 1")
        decision = stored_decision(track, 0)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.status, STATUS_CONFIRMED)
        self.assertEqual(len(decision.points), 3)
        for actual, expected in zip(decision.points, raw_points):
            self.assertAlmostEqual(actual[0], expected[0], delta=1.0)
            self.assertAlmostEqual(actual[1], expected[1], delta=1.0)
        dialog.session.step_frame(1)
        dialog.session.finish_selected_tracking()
        self.assertEqual(dialog.session.selected_status(), STATUS_FINISHED)
        dialog.session.reopen_selected_tracking()
        dialog.session.set_frame(0)
        self.assertEqual(dialog.session.selected_status(), STATUS_CONFIRMED)

    def test_shortcuts_do_not_steal_text_edits_or_accept_twice(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        dialog.edit_name.setFocus()
        QTest.keyClicks(dialog.edit_name, "Alpha")
        QTest.keyClick(dialog.edit_name, Qt.Key.Key_Return)
        QApplication.processEvents()
        self.assertEqual(dialog.session.document.tracks, [])
        dialog._add_track()
        dialog.session.begin_edit()
        dialog.session.add_point(8.0, 8.0)
        dialog.session.add_point(20.0, 16.0)
        dialog.canvas.setFocus()
        QTest.keyClick(dialog, Qt.Key.Key_Return)
        QApplication.processEvents()
        self.assertFalse(dialog.session.editing)
        dialog.session.set_frame(1)
        self.assertEqual(dialog.session.selected_status(), STATUS_PENDING)
        dialog.canvas.setFocus()
        QTest.keyClick(dialog, Qt.Key.Key_Return)
        QApplication.processEvents()
        loaded = load_manual_tracks(root, sample_id)
        assert loaded is not None
        track = get_track(loaded, dialog.session.selected_track_id)
        first = stored_decision(track, 1)
        self.assertIsNotNone(first)
        dialog.session.undo_last()
        self.assertIsNone(stored_decision(get_track(dialog.session.document, track.track_id), 1))

    def test_unfinished_edit_blocks_frame_change_and_save_failure_keeps_previous(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        dialog.session.add_named_track("Keep")
        dialog.session.begin_edit()
        dialog.session.add_point(6.0, 6.0)
        dialog.session.add_point(18.0, 14.0)
        dialog.session.confirm_edit()
        before = load_manual_tracks(root, sample_id)
        dialog.session.begin_edit()
        dialog.session.add_point(7.0, 7.0)
        with patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Ok):
            dialog._step(1)
        self.assertEqual(dialog.session.frame_index, 0)
        self.assertTrue(dialog.session.unfinished)
        dialog.session.cancel_edit()
        dialog.session.begin_edit()
        dialog.session.draft_points = [(9.0, 9.0), (21.0, 15.0)]
        with patch(
            "actintrack_app.manual_trace_session.save_manual_tracks",
            side_effect=OSError("disk full"),
        ), patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Ok):
            dialog._run(dialog.session.confirm_edit)
        after = load_manual_tracks(root, sample_id)
        assert before is not None and after is not None
        before_pts = stored_decision(get_track(before, before.tracks[0].track_id), 0)
        after_pts = stored_decision(get_track(after, after.tracks[0].track_id), 0)
        assert before_pts is not None and after_pts is not None
        self.assertEqual(before_pts.points, after_pts.points)
        self.assertTrue(dialog.session.unfinished)

    def test_dialog_shows_requested_source_frame(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        first = dialog._reader.frame(0)
        dialog.session.set_frame(2)
        dialog._refresh()
        later = dialog._reader.frame(2)
        self.assertGreater(float(later.mean()), float(first.mean()) + 40.0)
        oriented = apply_orientation(later, OrientationState())
        self.assertEqual(dialog.canvas._oriented.shape, oriented.shape)
        np.testing.assert_array_equal(dialog.canvas._oriented, oriented)

    def test_reopen_rejects_mismatched_source_identity_or_dimensions(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        dialog.session.add_named_track("Cable")
        dialog.session.cancel_edit()
        dialog.close()
        with self.assertRaises(Exception) as raised:
            ManualTraceSession(
                root=root,
                sample_id=sample_id,
                source_path=str(stored),
                source_filename="other.avi",
                raw_width=64,
                raw_height=48,
                frame_count=4,
            )
        self.assertIn("source identity", str(raised.exception))
        with self.assertRaises(Exception) as raised:
            ManualTraceSession(
                root=root,
                sample_id=sample_id,
                source_path=str(stored),
                source_filename=stored.name,
                raw_width=32,
                raw_height=32,
                frame_count=4,
            )
        self.assertIn("raw size", str(raised.exception))

    def _widget_point(self, dialog: TraceFilamentsDialog, raw: tuple[float, float]) -> QPoint:
        view = dialog.canvas.view()
        assert view is not None
        oriented = raw_to_oriented_points(
            (raw,),
            raw_width=dialog.session.raw_width,
            raw_height=dialog.session.raw_height,
            orientation=dialog._orientation,
        )[0]
        wx, wy = view.oriented_to_widget(*oriented)
        return QPoint(int(round(wx)), int(round(wy)))

    def _click_raw(self, dialog: TraceFilamentsDialog, raw: tuple[float, float]) -> None:
        QTest.mouseClick(
            dialog.canvas,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            self._widget_point(dialog, raw),
        )
        QApplication.processEvents()

    def test_polished_pane_labels_swatches_and_disabled_states(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        side = dialog.list_tracks.parentWidget()
        assert side is not None
        self.assertEqual(side.width(), 255)
        self.assertIn("QListWidget", dialog.styleSheet())
        self.assertIn("QLineEdit", dialog.styleSheet())
        self.assertIn("QLabel", dialog.styleSheet())
        list_color = dialog.list_tracks.grab().toImage().pixelColor(12, 12)
        self.assertLess(list_color.lightness(), 80)
        self.assertIn("color:", dialog.styleSheet())
        self.assertIn("Frame 1 of 4", dialog.lbl_status.text())
        self.assertNotIn("source 0", dialog.lbl_status.text())
        self.assertEqual(dialog.spin_frame.value(), 1)
        self.assertEqual(
            dialog.spin_frame.buttonSymbols(),
            QAbstractSpinBox.ButtonSymbols.NoButtons,
        )
        self.assertEqual(dialog.btn_add.text(), "Add Filament")
        self.assertEqual(dialog.btn_confirm.text(), "Confirm Trace")
        self.assertFalse(hasattr(dialog, "btn_rename"))
        self.assertFalse(hasattr(dialog, "btn_edit"))
        self.assertFalse(hasattr(dialog, "btn_redraw"))
        self.assertEqual(dialog.lbl_spacing.text(), "Sample spacing")
        self.assertIn("5 px", dialog.lbl_spacing_help.text())
        self.assertEqual(dialog.edit_spacing.text(), "")
        self.assertEqual(dialog.chk_restrict_region.text(), "Limit to analysis region")
        self.assertEqual(dialog.btn_accept_next.text(), "Accept && Next")
        self.assertFalse(dialog.btn_accept_next.isEnabled())
        self.assertFalse(dialog.btn_undo.isEnabled())
        self.assertFalse(dialog.btn_confirm.isEnabled())
        self.assertFalse(dialog.btn_run_metrics.isEnabled())
        dialog.edit_name.setText("Cable 1")
        dialog._add_track()
        QApplication.processEvents()
        item = dialog.list_tracks.item(0)
        self.assertEqual(item.text(), "Cable 1")
        self.assertFalse(item.icon().isNull())
        self.assertNotIn("#", item.text())
        self.assertTrue(dialog.btn_undo.isEnabled())
        self.assertFalse(dialog.btn_reopen.isEnabled())
        dialog.session.begin_edit()
        dialog._refresh()
        self.assertTrue(dialog.btn_cancel.isEnabled())
        self.assertFalse(dialog.btn_add.isEnabled())
        self.assertFalse(dialog.btn_next.isEnabled())
        self.assertFalse(dialog.btn_finish_point.isVisible())
        self.assertFalse(dialog.btn_confirm.isEnabled())
        self.assertFalse(dialog.btn_run_metrics.isEnabled())

    def test_mouse_place_drag_insert_delete_translate_redraw_and_finish(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        dialog.session.add_named_track("Cable")
        dialog._refresh()
        dialog.session.begin_edit()
        dialog._refresh()
        points = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))
        for raw in points:
            self._click_raw(dialog, raw)
        self.assertEqual(len(dialog.session.draft_points), 3)
        self.assertTrue(dialog.btn_finish_point.isVisible())
        last = self._widget_point(dialog, dialog.session.draft_points[-1])
        finish_pos = dialog.btn_finish_point.pos()
        self.assertGreater(
            (finish_pos.x() - last.x()) ** 2 + (finish_pos.y() - last.y()) ** 2,
            16,
        )
        handle = self._widget_point(dialog, dialog.session.draft_points[1])
        QTest.mousePress(dialog.canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, handle)
        moved = self._widget_point(dialog, (30.0, 24.0))
        QTest.mouseMove(dialog.canvas, moved)
        QTest.mouseRelease(dialog.canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, moved)
        QApplication.processEvents()
        self.assertAlmostEqual(dialog.session.draft_points[1][0], 30.0, delta=1.5)
        mid_raw = (
            (dialog.session.draft_points[0][0] + dialog.session.draft_points[1][0]) / 2.0,
            (dialog.session.draft_points[0][1] + dialog.session.draft_points[1][1]) / 2.0,
        )
        self._click_raw(dialog, mid_raw)
        self.assertEqual(len(dialog.session.draft_points), 4)
        delete_at = self._widget_point(dialog, dialog.session.draft_points[1])
        QTest.mouseClick(
            dialog.canvas,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
            delete_at,
        )
        QApplication.processEvents()
        self.assertEqual(len(dialog.session.draft_points), 3)
        before = list(dialog.session.draft_points)
        start = self._widget_point(dialog, before[0])
        QTest.mousePress(
            dialog.canvas,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.ShiftModifier,
            start,
        )
        shifted = self._widget_point(dialog, (before[0][0] + 4.0, before[0][1] + 3.0))
        QTest.mouseMove(dialog.canvas, shifted)
        QTest.mouseRelease(
            dialog.canvas,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.ShiftModifier,
            shifted,
        )
        QApplication.processEvents()
        self.assertAlmostEqual(dialog.session.draft_points[0][0], before[0][0] + 4.0, delta=1.5)
        dialog.session.redraw()
        dialog._refresh()
        QApplication.processEvents()
        self.assertEqual(dialog.session.draft_points, [])
        self.assertFalse(dialog.btn_finish_point.isVisible())
        self._click_raw(dialog, (12.0, 12.0))
        self._click_raw(dialog, (26.0, 18.0))
        QTest.mouseClick(dialog.btn_finish_point, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        self.assertFalse(dialog.session.editing)
        self.assertFalse(dialog.btn_finish_point.isVisible())
        loaded = load_manual_tracks(root, sample_id)
        assert loaded is not None
        decision = stored_decision(get_track(loaded, dialog.session.selected_track_id), 0)
        assert decision is not None
        self.assertEqual(decision.status, STATUS_CONFIRMED)

    def test_zoom_pan_and_keyboard_focus(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        dialog.session.add_named_track("Cable")
        dialog._refresh()
        dialog.canvas.setFocus()
        QApplication.processEvents()
        self.assertTrue(dialog.canvas.hasFocus())
        center = dialog.canvas.rect().center()
        wheel = QWheelEvent(
            QPointF(center),
            QPointF(dialog.canvas.mapToGlobal(center)),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(dialog.canvas, wheel)
        QApplication.processEvents()
        self.assertGreater(dialog.canvas._zoom, 1.0)
        pan_start = QPoint(8, 8)
        QTest.mousePress(
            dialog.canvas,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
            pan_start,
        )
        QTest.mouseMove(dialog.canvas, QPoint(28, 18))
        QTest.mouseRelease(
            dialog.canvas,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
            QPoint(28, 18),
        )
        QApplication.processEvents()
        self.assertNotEqual((dialog.canvas._pan_x, dialog.canvas._pan_y), (0.0, 0.0))
        dialog.session.begin_edit()
        dialog._refresh()
        self._click_raw(dialog, (16.0, 14.0))
        self.assertEqual(len(dialog.session.draft_points), 1)
        self.assertAlmostEqual(dialog.session.draft_points[0][0], 16.0, delta=1.5)
        dialog.edit_name.setFocus()
        QTest.keyClick(dialog.edit_name, Qt.Key.Key_Right)
        QApplication.processEvents()
        self.assertEqual(dialog.session.frame_index, 0)
        dialog.canvas.setFocus()
        dialog.session.cancel_edit()
        dialog._refresh()
        QTest.keyClick(dialog, Qt.Key.Key_Right)
        QApplication.processEvents()
        self.assertEqual(dialog.session.frame_index, 1)
        self.assertIn("Frame 2 of 4", dialog.lbl_status.text())
        self.assertNotIn("source 1", dialog.lbl_status.text())

    def test_invalid_edit_and_decode_failure_do_not_keep_stale_frame(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        dialog.session.add_named_track("Cable")
        dialog.session.begin_edit()
        dialog.session.add_point(8.0, 8.0)
        dialog.session.add_point(20.0, 16.0)
        dialog.session.confirm_edit()
        dialog._refresh()
        confirmed = dialog.canvas._oriented.copy()
        dialog.session.begin_edit()
        dialog.session.redraw()
        dialog._refresh()
        with patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Ok):
            dialog._run(dialog.session.confirm_edit)
        self.assertTrue(dialog.session.editing)
        self.assertEqual(dialog.session.draft_points, [])
        self.assertEqual(dialog.canvas._overlays[0].points, ())
        with patch.object(
            dialog._reader,
            "frame",
            side_effect=ManualTraceDecodeError("decode failed"),
        ), patch.object(QMessageBox, "critical", return_value=QMessageBox.StandardButton.Ok):
            dialog._refresh()
        self.assertIsNone(dialog.canvas._oriented)
        self.assertIsNone(dialog.canvas._pixmap)
        self.assertFalse(np.array_equal(confirmed, np.zeros_like(confirmed)))

    def test_missing_redraw_after_reopen_keeps_missing_until_confirm(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        dialog.session.add_named_track("Cable")
        dialog.session.begin_edit()
        dialog.session.add_point(8.0, 8.0)
        dialog.session.add_point(20.0, 16.0)
        dialog.session.confirm_edit()
        dialog.session.set_frame(1)
        dialog.session.mark_selected_missing()
        dialog.session.set_frame(2)
        dialog.session.finish_selected_tracking()
        dialog.session.reopen_selected_tracking()
        dialog.session.set_frame(1)
        dialog._refresh()
        self.assertEqual(dialog.session.selected_status(), STATUS_MISSING)
        dialog.session.redraw()
        dialog._refresh()
        self.assertTrue(dialog.session.editing)
        self.assertEqual(dialog.session.selected_status(), STATUS_MISSING)
        dialog.session.cancel_edit()
        dialog._refresh()
        self.assertEqual(dialog.session.selected_status(), STATUS_MISSING)
        dialog.session.redraw()
        dialog.session.add_point(9.0, 9.0)
        dialog.session.add_point(18.0, 15.0)
        dialog.session.confirm_edit()
        self.assertEqual(dialog.session.selected_status(), STATUS_CONFIRMED)
        loaded = load_manual_tracks(root, sample_id)
        assert loaded is not None
        decision = stored_decision(get_track(loaded, dialog.session.selected_track_id), 1)
        assert decision is not None
        self.assertEqual(decision.status, STATUS_CONFIRMED)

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

    def test_context_actions_target_clicked_row_and_keep_unfinished_edits(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        dialog.session.add_named_track("Cable A")
        dialog.session.add_named_track("Cable B")
        dialog._refresh()
        with patch.object(QInputDialog, "getText", return_value=("Renamed B", True)):
            self._context_action(dialog, 1, "Rename…")
        loaded = load_manual_tracks(root, sample_id)
        assert loaded is not None
        self.assertEqual(loaded.tracks[1].name, "Renamed B")
        self.assertEqual(dialog.session.selected_track_id, loaded.tracks[1].track_id)
        self._context_action(dialog, 0, "Edit Trace")
        self.assertTrue(dialog.session.editing)
        dialog.session.add_point(8.0, 8.0)
        dialog.session.add_point(20.0, 16.0)
        dialog._refresh()
        draft = list(dialog.session.draft_points)
        with patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Ok):
            self._context_action(dialog, 1, "Redraw Entire Trace")
        self.assertTrue(dialog.session.editing)
        self.assertEqual(dialog.session.draft_points, draft)
        self.assertEqual(dialog.session.selected_track_id, loaded.tracks[0].track_id)
        self._context_action(dialog, 0, "Redraw Entire Trace")
        self.assertEqual(dialog.session.draft_points, [])
        self.assertTrue(dialog.session.editing)

    def test_frame_entry_and_previous_next_navigation(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        dialog = self._open_dialog(root, sample_id, stored)
        QTest.mouseClick(dialog.btn_next, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        self.assertEqual(dialog.session.frame_index, 1)
        dialog.spin_frame.setValue(4)
        QApplication.processEvents()
        self.assertEqual(dialog.session.frame_index, 3)
        QTest.mouseClick(dialog.btn_prev, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        self.assertEqual(dialog.session.frame_index, 2)
        self.assertIn("Frame 3 of 4", dialog.lbl_status.text())

    def _annotate_for_manual_metrics(self, root: Path, sample_id: str, stored: Path) -> None:
        row_group = "WT"
        crop = RectROI(8, 8, 48, 32)
        ann = build_sample_annotation(
            sample_id=sample_id,
            group=row_group,
            batch_name=stored.stem,
            batch_id="",
            original_file=stored.name,
            stored_raw_path=str(stored.relative_to(root)),
            reference_frame_index=0,
            orientation=OrientationState(),
            roi=crop,
            original_dimensions={"width": 64, "height": 48},
            oriented_dimensions={"width": 64, "height": 48},
            review_status="approved",
            nucleus_reference=NucleusReference(x=20.0, y=36.0),
            cutoff_boundary=CutoffBoundary(y=36.0),
            cell_region=CellRegion.from_rect(crop),
        )
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, ann)

    def test_confirm_does_not_run_metrics_then_explicit_run_reports_analysis_path(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        self._annotate_for_manual_metrics(root, sample_id, stored)
        window = self._open_window(root)
        window.show()
        QApplication.processEvents()
        try:
            row = window._sample_row_for_id(sample_id)
            window._set_active_sample(row)
            window._load_sample_data_context()
            QApplication.processEvents()
            dialog = TraceFilamentsDialog(
                window,
                root=root,
                sample_id=sample_id,
                video_path=stored,
                orientation=OrientationState(),
            )
            dialog.show()
            QApplication.processEvents()
            dialog.session.add_named_track("Cable")
            dialog.session.begin_edit()
            dialog.session.add_point(10.0, 12.0)
            dialog.session.add_point(28.0, 20.0)
            dialog._refresh()
            self.assertTrue(dialog.btn_confirm.isEnabled())
            dialog.canvas.setFocus()
            QTest.keyClick(dialog, Qt.Key.Key_Return)
            QApplication.processEvents()
            self.assertFalse(dialog.session.editing)
            self.assertIsNone(load_manual_measurement_snapshot(root, sample_id))
            self.assertFalse(dialog.btn_run_metrics.isEnabled())
            self.assertIn("spacing", dialog.lbl_measurement.text().lower())
            dialog.edit_spacing.setText("5")
            dialog._save_measurement_settings()
            save_manual_measurement_settings(
                root,
                sample_id,
                ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
            )
            dialog._refresh()
            self.assertTrue(dialog.btn_run_metrics.isEnabled())
            with patch.object(
                QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok
            ) as info:
                QTest.mouseClick(dialog.btn_run_metrics, Qt.MouseButton.LeftButton)
                QApplication.processEvents()
            snapshot = load_manual_measurement_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            self.assertIn(
                "Analysis → Manual Filament Orientation",
                dialog.lbl_run_outcome.text(),
            )
            self.assertRegex(dialog.lbl_measurement.text(), r"^Pooled median \d+\.\d{3}°$")
            self.assertNotEqual(dialog.lbl_measurement.text(), dialog.lbl_run_outcome.text())
            self.assertTrue(info.called)
            dialog.session.cancel_edit()
            dialog.close()
        finally:
            window.close()

    def _assert_label_fits(self, dialog: TraceFilamentsDialog, label) -> None:
        if label.isHidden():
            self.assertEqual(label.text(), "")
            return
        top = label.mapTo(dialog, label.rect().topLeft())
        bottom = label.mapTo(dialog, label.rect().bottomRight())
        self.assertTrue(dialog.rect().contains(top), label.text())
        self.assertTrue(dialog.rect().contains(bottom), label.text())
        if label.wordWrap() and label.width() > 0:
            needed = label.heightForWidth(label.width())
            if needed > 0:
                self.assertGreaterEqual(label.height() + 1, needed, label.text())

    def test_video_outcome_and_readiness_fit_at_default_and_minimum_height(self) -> None:
        root, sample_id, stored = self._workspace_with_video()
        self._annotate_for_manual_metrics(root, sample_id, stored)
        window = self._open_window(root)
        try:
            dialog = TraceFilamentsDialog(
                window,
                root=root,
                sample_id=sample_id,
                media_path=stored,
                orientation=OrientationState(),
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
            with patch.object(
                QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok
            ):
                dialog._run_metrics_from_editor()
            self.assertEqual(dialog.btn_accept_next.text(), "Accept && Next")
            self.assertRegex(dialog.lbl_measurement.text(), r"^Pooled median \d+\.\d{3}°$")
            self.assertIn(
                "Analysis → Manual Filament Orientation",
                dialog.lbl_run_outcome.text(),
            )
            self.assertNotEqual(dialog.lbl_measurement.text(), dialog.lbl_run_outcome.text())
            self.assertNotIn(dialog.lbl_measurement.text(), dialog.lbl_run_outcome.text())
            default = dialog.size()
            for width, height in (
                (default.width(), default.height()),
                (dialog.minimumWidth(), dialog.minimumHeight()),
            ):
                dialog.resize(width, height)
                QApplication.processEvents()
                for label in (
                    dialog.lbl_status,
                    dialog.lbl_measurement,
                    dialog.lbl_run_outcome,
                ):
                    self._assert_label_fits(dialog, label)
            dialog.session.cancel_edit()
            dialog.close()
        finally:
            window.close()
