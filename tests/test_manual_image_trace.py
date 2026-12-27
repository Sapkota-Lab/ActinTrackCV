"""Still-image manual filament tracing: editor, Run Metrics, and results."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.manual_filament_orientation_display import (
    load_manual_filament_orientation_display,
    manual_filament_orientation_csv,
)
from actintrack_app.manual_filament_orientation_window import (
    ManualFilamentOrientationWindow,
)
from actintrack_app.manual_measurement_freshness import (
    FRESHNESS_CURRENT,
    FRESHNESS_STALE,
    evaluate_manual_measurement_freshness,
)
from actintrack_app.manual_measurement_persistence import load_manual_measurement_snapshot
from actintrack_app.manual_measurement_run import (
    build_manual_measurement_freshness_inputs,
    cheap_source_geometry,
)
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    ManualMeasurementSettings,
    save_manual_measurement_settings,
)
from actintrack_app.manual_trace_decode import StillImageFrame, open_trace_source
from actintrack_app.manual_trace_dialog import TraceFilamentsDialog
from actintrack_app.manual_track_persistence import load_manual_tracks
from actintrack_app.manual_tracks import STATUS_CONFIRMED, get_track, stored_decision
from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.metadata import save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import (
    draft_structural_orientation_path,
    draft_video_structural_orientation_path,
)
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.video_processing import load_image


RAW_W, RAW_H = 64, 48
PATH = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))


def _solid_frame(value: int = 40) -> np.ndarray:
    frame = np.full((RAW_H, RAW_W, 3), int(value), dtype=np.uint8)
    frame[8:16, 8:16] = (255, value, 0)
    cv2.line(frame, (10, 12), (40, 30), (220, 220, 220), 2)
    return frame


def _write_image(path: Path) -> None:
    frame = _solid_frame()
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        try:
            import tifffile

            tifffile.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            return
        except ImportError:
            cv2.imwrite(str(path), frame)
            return
    cv2.imwrite(str(path), frame)


class StillImageLoaderTests(unittest.TestCase):
    def test_supported_image_formats_load_as_source_index_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("cell.png", "cell.jpg", "cell.jpeg", "cell.tif", "cell.tiff"):
                path = root / name
                _write_image(path)
                self.assertTrue(path.is_file(), name)
                reader = open_trace_source(path)
                try:
                    self.assertIsInstance(reader, StillImageFrame)
                    self.assertEqual(reader.frame_count, 1)
                    frame = reader.frame(0)
                    loaded = load_image(path)
                    self.assertEqual(frame.shape[:2], loaded.shape[:2])
                    with self.assertRaises(Exception):
                        reader.frame(1)
                finally:
                    reader.close()
                geometry = cheap_source_geometry(path)
                self.assertIsNotNone(geometry)
                assert geometry is not None
                self.assertEqual(geometry[2], 1)


class ManualImageTraceFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace(self, *, with_annotation: bool = True) -> tuple[Path, str, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / "cell.png"
        _write_image(source)
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        stored = root / str(row["stored_path"])
        if with_annotation:
            crop = RectROI(8, 8, 48, 32)
            ann = build_sample_annotation(
                sample_id=sample_id,
                group=breed,
                batch_name=str(row.get("batch_name", "cell")),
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
        return root, sample_id, stored

    def _open(self, root: Path) -> MainWindow:
        with patch("actintrack_app.gui.default_workspace_root", return_value=root), patch(
            "actintrack_app.gui.DEFAULT_SOURCE_ROOT", root
        ):
            window = MainWindow()
        window._project_root = root
        return window

    def test_image_editor_hides_video_controls_and_confirms_source_zero(self) -> None:
        root, sample_id, stored = self._workspace()
        dialog = TraceFilamentsDialog(
            None,
            root=root,
            sample_id=sample_id,
            media_path=stored,
            orientation=OrientationState(),
        )
        dialog.show()
        QApplication.processEvents()
        try:
            self.assertTrue(dialog._is_still_image)
            self.assertEqual(dialog.session.frame_count, 1)
            self.assertTrue(dialog.btn_missing.isHidden())
            self.assertTrue(dialog.btn_finish_track.isHidden())
            self.assertTrue(dialog.btn_accept_next.isHidden())
            self.assertTrue(dialog.spin_frame.isHidden())
            self.assertTrue(dialog.btn_prev.isHidden())
            self.assertTrue(dialog.btn_next.isHidden())
            self.assertFalse(dialog.btn_confirm.isHidden())
            self.assertNotIn("Frame", dialog.lbl_status.text())
            self.assertNotIn("source", dialog.lbl_status.text().lower())
            dialog.session.add_named_track("Cable")
            dialog.session.begin_edit()
            for point in PATH:
                dialog.session.add_point(*point)
            dialog._refresh()
            self.assertTrue(dialog.btn_confirm.isEnabled())
            dialog._confirm_trace()
            loaded = load_manual_tracks(root, sample_id)
            assert loaded is not None
            decision = stored_decision(get_track(loaded, loaded.tracks[0].track_id), 0)
            assert decision is not None
            self.assertEqual(decision.status, STATUS_CONFIRMED)
            self.assertEqual(len(decision.points), 3)
        finally:
            dialog.session.cancel_edit()
            dialog.close()

    def test_image_run_metrics_keeps_structural_and_manual_independent(self) -> None:
        root, sample_id, stored = self._workspace()
        window = self._open(root)
        try:
            status = window.run_metrics_for_sample_id(sample_id)
            self.assertIn(status, {"analyzed", "error"})
            self.assertTrue(draft_structural_orientation_path(root, sample_id).is_file())
            self.assertFalse(
                draft_video_structural_orientation_path(root, sample_id).is_file()
            )
            self.assertIsNone(load_manual_measurement_snapshot(root, sample_id))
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
            for point in PATH:
                dialog.session.add_point(*point)
            dialog._confirm_trace()
            dialog.edit_spacing.setText("5")
            dialog._save_measurement_settings()
            dialog._refresh()
            self.assertTrue(dialog.btn_run_metrics.isEnabled())
            with patch.object(
                QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok
            ):
                dialog._run_metrics_from_editor()
            snapshot = load_manual_measurement_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            self.assertEqual(snapshot.run_inputs.source_frame_count, 1)
            self.assertRegex(dialog.lbl_measurement.text(), r"^Pooled median \d+\.\d{3}°$")
            self.assertEqual(
                dialog.lbl_run_outcome.text(),
                "Analysis → Manual Filament Orientation",
            )
            self.assertTrue(draft_structural_orientation_path(root, sample_id).is_file())
            self.assertFalse(
                draft_video_structural_orientation_path(root, sample_id).is_file()
            )
            inputs = build_manual_measurement_freshness_inputs(
                root, sample_id, source_path=stored
            )
            freshness = evaluate_manual_measurement_freshness(root, sample_id, inputs)
            self.assertEqual(freshness.freshness, FRESHNESS_CURRENT)
            display = load_manual_filament_orientation_display(
                root, sample_id, media_path=stored
            )
            self.assertTrue(display.is_current)
            self.assertEqual(display.tracks[0].track_name, "Cable")
            self.assertIsNotNone(display.video_pooled_median_deg)
            self.assertIsNotNone(display.equal_filaments_median_deg)
            view = ManualFilamentOrientationWindow(
                root, sample_id, media_path=stored, sample_label="cell"
            )
            try:
                self.assertTrue(view._is_still_image)
                self.assertTrue(view.spin_start.isHidden())
                self.assertTrue(view.spin_end.isHidden())
                self.assertTrue(view.lbl_equal_frames.isHidden())
                self.assertNotIn("0-based", view.lbl_header.text())
                self.assertGreaterEqual(view.tbl_tracks.rowCount(), 1)
                self.assertEqual(view.tbl_tracks.item(0, 0).text(), "Cable")
                csv_path = root / "manual.csv"
                with patch.object(
                    QFileDialog,
                    "getSaveFileName",
                    return_value=(str(csv_path), "CSV (*.csv)"),
                ):
                    view.export_csv()
                csv_text = csv_path.read_text(encoding="utf-8")
                exported = manual_filament_orientation_csv(view._display)
                self.assertIn("video_pooled_median_deg", exported)
                self.assertIn("equal_filaments_median_deg", exported)
                self.assertTrue(csv_path.is_file())
                self.assertIn("trk_", csv_text)
                self.assertEqual(view.tbl_tracks.item(0, 0).text(), "Cable")
            finally:
                view.close()
            dialog.session.begin_edit()
            dialog.session.draft_points = [(11.0, 12.0), (29.0, 21.0), (41.0, 30.0)]
            dialog.session.confirm_edit()
            stale_inputs = build_manual_measurement_freshness_inputs(
                root, sample_id, source_path=stored
            )
            stale = evaluate_manual_measurement_freshness(root, sample_id, stale_inputs)
            self.assertEqual(stale.freshness, FRESHNESS_STALE)
            dialog.session.cancel_edit()
            dialog.close()
            reopened = TraceFilamentsDialog(
                window,
                root=root,
                sample_id=sample_id,
                media_path=stored,
                orientation=OrientationState(),
            )
            try:
                loaded = load_manual_tracks(root, sample_id)
                assert loaded is not None
                self.assertEqual(loaded.tracks[0].name, "Cable")
                decision = stored_decision(loaded.tracks[0], 0)
                assert decision is not None
                self.assertEqual(decision.points[0], (11.0, 12.0))
            finally:
                reopened.close()
            window._current_sample_id = sample_id
            window._current_sample = {"sample_id": sample_id, "batch_name": "cell"}
            window._sync_trace_filaments_action(True)
            self.assertTrue(window._act_manual_filament_orientation.isEnabled())
            self.assertEqual(
                window._sample_media_type_for_id(sample_id), SampleMediaType.IMAGE
            )
        finally:
            window.close()

    def test_image_without_traces_still_runs_structural_metrics(self) -> None:
        root, sample_id, _stored = self._workspace()
        window = self._open(root)
        try:
            status = window.run_metrics_for_sample_id(sample_id)
            self.assertIn(status, {"analyzed", "error"})
            self.assertTrue(draft_structural_orientation_path(root, sample_id).is_file())
            self.assertIsNone(load_manual_measurement_snapshot(root, sample_id))
        finally:
            window.close()

    def test_freshness_for_images_does_not_open_a_video_decoder(self) -> None:
        root, sample_id, stored = self._workspace()
        dialog = TraceFilamentsDialog(
            None,
            root=root,
            sample_id=sample_id,
            media_path=stored,
            orientation=OrientationState(),
        )
        try:
            dialog.session.add_named_track("Cable")
            dialog.session.begin_edit()
            for point in PATH:
                dialog.session.add_point(*point)
            dialog.session.confirm_edit()
        finally:
            dialog.close()
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
        )
        with patch(
            "actintrack_app.manual_trace_decode.VerifiedVideoFrames",
            side_effect=AssertionError("image freshness opened a video decoder"),
        ), patch(
            "actintrack_app.manual_measurement_run.cheap_video_geometry",
            side_effect=AssertionError("image freshness used video geometry"),
        ):
            inputs = build_manual_measurement_freshness_inputs(
                root, sample_id, source_path=stored
            )
        self.assertIsNotNone(inputs)
        assert inputs is not None
        self.assertEqual(inputs.source_frame_count, 1)
        self.assertEqual(inputs.raw_width, RAW_W)
        self.assertEqual(inputs.raw_height, RAW_H)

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

    def _assert_outcome_fits(self, dialog: TraceFilamentsDialog) -> None:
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
            self.assertNotEqual(dialog.lbl_measurement.text(), dialog.lbl_run_outcome.text())
            if dialog.lbl_measurement.text() and dialog.lbl_run_outcome.text():
                self.assertNotIn(dialog.lbl_measurement.text(), dialog.lbl_run_outcome.text())

    def test_image_outcome_and_readiness_fit_after_run(self) -> None:
        root, sample_id, stored = self._workspace()
        window = self._open(root)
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
            for point in PATH:
                dialog.session.add_point(*point)
            dialog._confirm_trace()
            dialog.edit_spacing.setText("5")
            dialog.edit_spacing.editingFinished.emit()
            QApplication.processEvents()
            with patch.object(
                QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok
            ):
                dialog._run_metrics_from_editor()
            self.assertRegex(dialog.lbl_measurement.text(), r"^Pooled median \d+\.\d{3}°$")
            self.assertEqual(
                dialog.lbl_run_outcome.text(),
                "Analysis → Manual Filament Orientation",
            )
            self._assert_outcome_fits(dialog)
            dialog.close()
        finally:
            window.close()

    def test_blank_image_keeps_manual_result_and_marks_partial(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / "blank.png"
        cv2.imwrite(str(source), np.zeros((RAW_H, RAW_W, 3), dtype=np.uint8))
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        stored = root / str(row["stored_path"])
        crop = RectROI(8, 8, 48, 32)
        ann = build_sample_annotation(
            sample_id=sample_id,
            group=breed,
            batch_name=str(row.get("batch_name", "blank")),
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
        window = self._open(root)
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
            for point in PATH:
                dialog.session.add_point(*point)
            dialog._confirm_trace()
            dialog.edit_spacing.setText("5")
            dialog.edit_spacing.editingFinished.emit()
            QApplication.processEvents()
            with patch.object(
                QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok
            ):
                dialog._run_metrics_from_editor()
            snapshot = load_manual_measurement_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            self.assertIsNotNone(snapshot.result.video.pooled_median_deg)
            self.assertRegex(dialog.lbl_measurement.text(), r"^Pooled median \d+\.\d{3}°$")
            self.assertEqual(
                dialog.lbl_run_outcome.text(),
                "Partial result. Analysis → Manual Filament Orientation",
            )
            errors = window.__dict__.get("_metric_method_errors_by_sample", {}).get(
                sample_id, {}
            )
            self.assertIn("structural", errors)
            self.assertNotIn("manual", errors)
            self._assert_outcome_fits(dialog)
            dialog.close()
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
