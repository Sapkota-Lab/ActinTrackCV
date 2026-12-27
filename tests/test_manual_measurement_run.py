"""VO-6B: manual measurements on explicit Run Metrics."""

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
from actintrack_app.manual_measurement_freshness import (
    FRESHNESS_CURRENT,
    FRESHNESS_STALE,
    evaluate_manual_measurement_freshness,
)
from actintrack_app.manual_measurement_persistence import load_manual_measurement_snapshot
from actintrack_app.manual_measurement_run import (
    build_manual_measurement_freshness_inputs,
    build_manual_measurement_run_inputs,
    crop_mask_from_analysis_region,
    evaluate_manual_measurement_setup,
    sample_in_oriented_crop_mask,
)
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    SPACING_UNIT_UM,
    ManualMeasurementSettings,
    load_manual_measurement_settings,
    save_manual_measurement_settings,
)
from actintrack_app.manual_trace_dialog import TraceFilamentsDialog
from actintrack_app.manual_track_persistence import load_manual_tracks, save_manual_tracks
from actintrack_app.manual_tracks import (
    add_track,
    confirm_frame,
    new_manual_track_document,
    rename_track,
)
from actintrack_app.metadata import get_sample_annotation, save_sample_crop_annotation
from actintrack_app.orientation import (
    OrientationState,
    RectROI,
    oriented_point_to_raw,
    raw_point_to_oriented,
)
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import draft_video_structural_orientation_path
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.scientific_calibration import (
    SampleScientificCalibration,
    merge_calibration_into_annotation,
)
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.video_structural_orientation_persistence import (
    load_video_structural_orientation_snapshot,
)


RAW_W, RAW_H = 64, 48
PATH = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))
OUTSIDE_PATH = ((2.0, 2.0), (8.0, 6.0))


def _solid_frame(value: int) -> np.ndarray:
    frame = np.full((RAW_H, RAW_W, 3), int(value), dtype=np.uint8)
    frame[8:16, 8:16] = (255, value, 0)
    return frame


def _write_video(path: Path, frames: list[np.ndarray]) -> bool:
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
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


class ManualMeasurementRunMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace(
        self,
        *,
        orientation: OrientationState | None = None,
        nucleus: NucleusReference | None = None,
        crop: RectROI | None = None,
        calibration: SampleScientificCalibration | None = None,
        with_tracks: bool = True,
        path_points=PATH,
    ) -> tuple[Path, str, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / "clip.avi"
        frames = [_solid_frame(value) for value in (30, 90, 150)]
        if not _write_video(source, frames):
            self.skipTest("MJPG encoder is unavailable")
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        stored = root / str(row["stored_path"])
        orientation = orientation or OrientationState()
        crop = crop or RectROI(8, 8, 48, 32)
        nucleus = nucleus or NucleusReference(x=20.0, y=36.0)
        ann = build_sample_annotation(
            sample_id=sample_id,
            group=breed,
            batch_name=str(row.get("batch_name", "clip")),
            batch_id=str(row.get("batch_id", "")),
            original_file=str(row.get("original_filename", source.name)),
            stored_raw_path=str(row.get("stored_path", "")),
            reference_frame_index=0,
            orientation=orientation,
            roi=crop,
            original_dimensions={"width": RAW_W, "height": RAW_H},
            oriented_dimensions={"width": RAW_W, "height": RAW_H},
            review_status="approved",
            nucleus_reference=nucleus,
            cutoff_boundary=CutoffBoundary(y=36.0),
            cell_region=CellRegion.from_rect(crop),
        )
        if calibration is not None:
            ann = merge_calibration_into_annotation(ann, calibration)
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, ann)
        if with_tracks:
            document = new_manual_track_document(
                sample_id=sample_id,
                source_path=str(stored),
                source_filename=stored.name,
                raw_width=RAW_W,
                raw_height=RAW_H,
            )
            add_track(document, track_id="trk_a", name="Cable", color="#4fc3f7", start_frame=0)
            confirm_frame(document, "trk_a", 0, path_points)
            save_manual_tracks(root, document)
        return root, sample_id, stored

    def _open(self, root: Path) -> MainWindow:
        with patch("actintrack_app.gui.default_workspace_root", return_value=root), patch(
            "actintrack_app.gui.DEFAULT_SOURCE_ROOT", root
        ):
            window = MainWindow()
        window._project_root = root
        return window

    def test_old_project_without_settings_stays_loadable_and_has_no_spacing_default(self) -> None:
        root, sample_id, _stored = self._workspace()
        settings = load_manual_measurement_settings(root, sample_id)
        self.assertIsNone(settings.spacing_value)
        self.assertFalse(settings.has_explicit_spacing)
        setup = evaluate_manual_measurement_setup(root, sample_id)
        self.assertFalse(setup.eligible)
        self.assertIn("spacing", setup.reason.lower())
        self.assertIsNone(setup.settings.spacing_value)

    def test_settings_persist_with_annotations_and_survive_reopen(self) -> None:
        root, sample_id, _stored = self._workspace()
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(
                spacing_value=5.0,
                spacing_unit=SPACING_UNIT_PX,
                restrict_to_analysis_region=True,
            ),
        )
        loaded = load_manual_measurement_settings(root, sample_id)
        self.assertEqual(loaded.spacing_value, 5.0)
        self.assertEqual(loaded.spacing_unit, SPACING_UNIT_PX)
        self.assertTrue(loaded.restrict_to_analysis_region)
        annotation = get_sample_annotation(root, sample_id)
        assert annotation is not None
        self.assertIn("manual_measurement_settings", annotation)

    def test_invalid_region_does_not_silently_clear_restriction_or_units(self) -> None:
        root, sample_id, _stored = self._workspace()
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(
                spacing_value=1.325,
                spacing_unit=SPACING_UNIT_UM,
                restrict_to_analysis_region=True,
            ),
        )
        annotation = get_sample_annotation(root, sample_id)
        assert annotation is not None
        annotation.pop("cutoff_boundary", None)
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, annotation)
        settings = load_manual_measurement_settings(root, sample_id)
        self.assertEqual(settings.spacing_unit, SPACING_UNIT_UM)
        self.assertTrue(settings.restrict_to_analysis_region)
        setup = evaluate_manual_measurement_setup(root, sample_id)
        self.assertFalse(setup.eligible)
        self.assertTrue(setup.restrict_to_analysis_region)

    def test_oriented_nucleus_converts_to_raw_and_mask_uses_raw_locations(self) -> None:
        orientation = OrientationState(mirror_y_axis=True)
        nucleus = NucleusReference(x=20.0, y=36.0)
        root, sample_id, stored = self._workspace(orientation=orientation, nucleus=nucleus)
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
        )
        inputs = build_manual_measurement_run_inputs(
            root,
            sample_id,
            source_path=stored,
            source_frame_count=3,
            raw_width=RAW_W,
            raw_height=RAW_H,
        )
        expected_raw = oriented_point_to_raw(
            nucleus.x,
            nucleus.y,
            raw_width=RAW_W,
            raw_height=RAW_H,
            state=orientation,
        )
        self.assertEqual(inputs.nucleus_xy_raw, expected_raw)
        self.assertNotEqual(inputs.nucleus_xy_raw, (nucleus.x, nucleus.y))
        mask = inputs.valid_mask
        assert mask is not None
        self.assertEqual(mask.shape, (32, 48))
        raw_inside = oriented_point_to_raw(
            20.0, 20.0, raw_width=RAW_W, raw_height=RAW_H, state=orientation
        )
        raw_outside = oriented_point_to_raw(
            2.0, 2.0, raw_width=RAW_W, raw_height=RAW_H, state=orientation
        )
        crop = RectROI(8, 8, 48, 32)
        inside, _reason = sample_in_oriented_crop_mask(
            raw_inside[0],
            raw_inside[1],
            raw_width=RAW_W,
            raw_height=RAW_H,
            orientation=orientation,
            crop=crop,
            crop_mask=mask,
        )
        outside, _reason = sample_in_oriented_crop_mask(
            raw_outside[0],
            raw_outside[1],
            raw_width=RAW_W,
            raw_height=RAW_H,
            orientation=orientation,
            crop=crop,
            crop_mask=mask,
        )
        self.assertTrue(inside)
        self.assertFalse(outside)
        oriented_back = raw_point_to_oriented(
            raw_inside[0],
            raw_inside[1],
            raw_width=RAW_W,
            raw_height=RAW_H,
            state=orientation,
        )
        self.assertAlmostEqual(oriented_back[0], 20.0, places=5)

    def test_run_metrics_persists_snapshot_and_reopens(self) -> None:
        root, sample_id, stored = self._workspace()
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
        )
        window = self._open(root)
        window._current_sample_id = None
        try:
            status = window.run_metrics_for_sample_id(sample_id)
            self.assertIn(status, {"analyzed", "error"})
            snapshot = load_manual_measurement_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            self.assertTrue(snapshot.run_id)
            self.assertEqual(snapshot.result.sample_id, sample_id)
            self.assertGreater(len(snapshot.result.filament_frames), 0)
            self.assertGreater(len(snapshot.result.filament_frames[0].locals), 0)
            self.assertIsNotNone(snapshot.result.video.pooled_median_deg)
            self.assertNotEqual(snapshot.result.video.pooled_median_deg, 0.0)
            inputs = build_manual_measurement_run_inputs(
                root,
                sample_id,
                source_path=stored,
                source_frame_count=3,
                raw_width=RAW_W,
                raw_height=RAW_H,
            )
            freshness = evaluate_manual_measurement_freshness(root, sample_id, inputs)
            self.assertEqual(freshness.freshness, FRESHNESS_CURRENT)
            reopened = load_manual_measurement_snapshot(root, sample_id)
            assert reopened is not None
            self.assertEqual(
                reopened.result.filament_frames[0].locals[0].x_px,
                snapshot.result.filament_frames[0].locals[0].x_px,
            )
        finally:
            window.close()

    def test_um_spacing_uses_saved_calibration(self) -> None:
        calibration = SampleScientificCalibration(
            acquisition_interval_s=60.0,
            microns_per_pixel=0.5,
        )
        root, sample_id, stored = self._workspace(calibration=calibration)
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(2.5, SPACING_UNIT_UM, False),
        )
        inputs = build_manual_measurement_run_inputs(
            root,
            sample_id,
            source_path=stored,
            source_frame_count=3,
            raw_width=RAW_W,
            raw_height=RAW_H,
        )
        self.assertEqual(inputs.spacing_unit, SPACING_UNIT_UM)
        self.assertEqual(inputs.microns_per_pixel, 0.5)
        window = self._open(root)
        try:
            window.run_metrics_for_sample_id(sample_id)
            snapshot = load_manual_measurement_snapshot(root, sample_id)
            assert snapshot is not None
            self.assertAlmostEqual(snapshot.result.spacing_px, 5.0)
        finally:
            window.close()

    def test_unrestricted_trace_can_extend_beyond_crop(self) -> None:
        root, sample_id, stored = self._workspace(path_points=OUTSIDE_PATH)
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, False),
        )
        window = self._open(root)
        try:
            window.run_metrics_for_sample_id(sample_id)
            snapshot = load_manual_measurement_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            self.assertIsNone(snapshot.run_inputs.valid_mask)
            self.assertGreater(snapshot.result.video.accepted_local_count, 0)
        finally:
            window.close()

    def test_name_or_color_change_does_not_stale_scientific_values(self) -> None:
        root, sample_id, stored = self._workspace()
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
        )
        window = self._open(root)
        try:
            window.run_metrics_for_sample_id(sample_id)
            before = load_manual_measurement_snapshot(root, sample_id)
            assert before is not None
            document = load_manual_tracks(root, sample_id)
            assert document is not None
            rename_track(document, "trk_a", "Renamed")
            save_manual_tracks(root, document)
            inputs = build_manual_measurement_run_inputs(
                root,
                sample_id,
                source_path=stored,
                source_frame_count=3,
                raw_width=RAW_W,
                raw_height=RAW_H,
            )
            freshness = evaluate_manual_measurement_freshness(root, sample_id, inputs)
            self.assertEqual(freshness.freshness, FRESHNESS_CURRENT)
            self.assertEqual(
                freshness.video_median_deg,
                before.result.video.pooled_median_deg,
            )
            confirm_frame(document, "trk_a", 0, ((11.0, 12.0), (29.0, 21.0), (41.0, 30.0)))
            save_manual_tracks(root, document)
            stale_inputs = build_manual_measurement_run_inputs(
                root,
                sample_id,
                source_path=stored,
                source_frame_count=3,
                raw_width=RAW_W,
                raw_height=RAW_H,
            )
            stale = evaluate_manual_measurement_freshness(root, sample_id, stale_inputs)
            self.assertEqual(stale.freshness, FRESHNESS_STALE)
            self.assertIsNone(stale.video_median_deg)
        finally:
            window.close()

    def test_manual_failure_preserves_structural_snapshot(self) -> None:
        root, sample_id, _stored = self._workspace()
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
        )
        window = self._open(root)
        window._current_sample_id = None
        try:
            window.run_metrics_for_sample_id(sample_id)
            structural = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(structural)
            with patch(
                "actintrack_app.gui.compute_and_persist_manual_measurements",
                side_effect=RuntimeError("manual failed"),
            ):
                window.run_metrics_for_sample_id(sample_id)
            kept = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(kept)
            self.assertTrue(draft_video_structural_orientation_path(root, sample_id).is_file())
            errors = window.__dict__.get("_metric_method_errors_by_sample", {}).get(sample_id, {})
            self.assertIn("manual", errors)
        finally:
            window.close()

    def test_missing_setup_is_surfaced_without_zero_median(self) -> None:
        root, sample_id, stored = self._workspace()
        window = self._open(root)
        try:
            window.run_metrics_for_sample_id(sample_id)
            self.assertIsNone(load_manual_measurement_snapshot(root, sample_id))
            freshness = window._manual_measurement_freshness_for_sample(sample_id)
            assert freshness is not None
            self.assertIsNone(freshness.video_median_deg)
            self.assertIn("spacing", freshness.reason.lower())
        finally:
            window.close()
        _ = stored

    def test_mask_helper_matches_oriented_region(self) -> None:
        crop = RectROI(8, 8, 16, 16)
        annotation = {
            "cell_region": CellRegion.from_rect(crop).to_dict(),
            "cutoff_boundary": CutoffBoundary(y=20.0).to_dict(),
        }
        mask = crop_mask_from_analysis_region(crop=crop, annotation=annotation)
        self.assertEqual(mask.shape, (16, 16))
        inside, _reason = sample_in_oriented_crop_mask(
            12.0,
            12.0,
            raw_width=RAW_W,
            raw_height=RAW_H,
            orientation=OrientationState(),
            crop=crop,
            crop_mask=mask,
        )
        outside_crop, _reason = sample_in_oriented_crop_mask(
            2.0,
            2.0,
            raw_width=RAW_W,
            raw_height=RAW_H,
            orientation=OrientationState(),
            crop=crop,
            crop_mask=mask,
        )
        below_cutoff, _reason = sample_in_oriented_crop_mask(
            12.0,
            22.0,
            raw_width=RAW_W,
            raw_height=RAW_H,
            orientation=OrientationState(),
            crop=crop,
            crop_mask=mask,
        )
        self.assertTrue(inside)
        self.assertFalse(outside_crop)
        self.assertFalse(below_cutoff)

    def test_non_right_angle_uses_one_oriented_nearest_pixel_test(self) -> None:
        orientation = OrientationState(rotation_angle_degrees=45.0)
        crop = RectROI(0, 0, 79, 79)
        mask = np.zeros((79, 79), dtype=bool)
        mask[45, 3] = True
        allowed, _reason = sample_in_oriented_crop_mask(
            2.6,
            2.0,
            raw_width=RAW_W,
            raw_height=RAW_H,
            orientation=orientation,
            crop=crop,
            crop_mask=mask,
        )
        rejected, _reason = sample_in_oriented_crop_mask(
            2.6,
            2.0,
            raw_width=RAW_W,
            raw_height=RAW_H,
            orientation=orientation,
            crop=crop,
            crop_mask=np.zeros((79, 79), dtype=bool),
        )
        self.assertTrue(allowed)
        self.assertFalse(rejected)
        rounded_raw = sample_in_oriented_crop_mask(
            3.0,
            2.0,
            raw_width=RAW_W,
            raw_height=RAW_H,
            orientation=orientation,
            crop=crop,
            crop_mask=mask,
        )
        self.assertFalse(rounded_raw[0])

    def test_um_spacing_requires_explicit_finite_calibration(self) -> None:
        root, sample_id, _stored = self._workspace()
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(2.5, SPACING_UNIT_UM, False),
        )
        setup = evaluate_manual_measurement_setup(root, sample_id)
        self.assertFalse(setup.eligible)
        self.assertIn("calibration", setup.reason.lower())

    def test_malformed_annotation_does_not_crash_setup(self) -> None:
        root, sample_id, _stored = self._workspace()
        annotation = get_sample_annotation(root, sample_id)
        assert annotation is not None
        annotation["nucleus_reference"] = {"x": "bad"}
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, annotation)
        setup = evaluate_manual_measurement_setup(root, sample_id)
        self.assertFalse(setup.eligible)
        self.assertTrue(setup.reason)

    def test_unconfirmed_track_file_does_not_bypass_or_fail_other_metrics(self) -> None:
        root, sample_id, stored = self._workspace()
        document = load_manual_tracks(root, sample_id)
        assert document is not None
        document.tracks[0].decisions.clear()
        save_manual_tracks(root, document)
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
        )
        setup = evaluate_manual_measurement_setup(root, sample_id)
        self.assertFalse(setup.eligible)
        window = self._open(root)
        try:
            status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "analyzed")
            self.assertIsNone(load_manual_measurement_snapshot(root, sample_id))
            structural = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(structural)
        finally:
            window.close()
        _ = stored

    def test_freshness_refresh_does_not_decode_every_frame(self) -> None:
        root, sample_id, stored = self._workspace()
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
        )
        with patch(
            "actintrack_app.manual_trace_decode.VerifiedVideoFrames",
            side_effect=AssertionError("routine refresh decoded the video"),
        ):
            inputs = build_manual_measurement_freshness_inputs(
                root,
                sample_id,
                source_path=stored,
            )
        self.assertIsNotNone(inputs)
        assert inputs is not None
        self.assertEqual(inputs.source_frame_count, 3)
        self.assertIsNotNone(inputs.valid_mask)
        self.assertEqual(inputs.valid_mask.shape, (32, 48))

    def _open_trace_dialog(self, window: MainWindow, root: Path, sample_id: str, stored: Path):
        dialog = TraceFilamentsDialog(
            window,
            root=root,
            sample_id=sample_id,
            media_path=stored,
            orientation=OrientationState(),
        )
        dialog.show()
        QApplication.processEvents()
        self.addCleanup(dialog.close)
        return dialog

    def _assert_spacing_run_guard(self, root: Path, sample_id: str, stored: Path) -> None:
        window = self._open(root)
        self.addCleanup(window.close)
        dialog = self._open_trace_dialog(window, root, sample_id, stored)
        self.assertFalse(dialog.btn_run_metrics.isEnabled())
        dialog.edit_spacing.setText("5")
        dialog.edit_spacing.editingFinished.emit()
        QApplication.processEvents()
        self.assertEqual(load_manual_measurement_settings(root, sample_id).spacing_value, 5.0)
        self.assertTrue(dialog.btn_run_metrics.isEnabled())
        dialog.lbl_run_outcome.setText("Analysis → Manual Filament Orientation")
        dialog.lbl_run_outcome.show()
        dialog.edit_spacing.setText("bad")
        dialog.edit_spacing.editingFinished.emit()
        QApplication.processEvents()
        self.assertEqual(dialog.edit_spacing.text(), "bad")
        self.assertFalse(dialog.btn_run_metrics.isEnabled())
        self.assertEqual(dialog.lbl_run_outcome.text(), "")
        self.assertIn("positive", dialog.lbl_measurement.text().lower())
        dialog._refresh()
        QApplication.processEvents()
        self.assertEqual(dialog.edit_spacing.text(), "bad")
        self.assertFalse(dialog.btn_run_metrics.isEnabled())
        dispatched = {"count": 0}
        original = window.run_metrics_for_sample_id

        def _count(*args, **kwargs):
            dispatched["count"] += 1
            return original(*args, **kwargs)

        window.run_metrics_for_sample_id = _count
        with patch.object(QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok):
            dialog.btn_run_metrics.setEnabled(True)
            dialog._run_metrics_from_editor()
        self.assertEqual(dispatched["count"], 0)
        self.assertIsNone(load_manual_measurement_snapshot(root, sample_id))
        self.assertEqual(load_manual_measurement_settings(root, sample_id).spacing_value, 5.0)
        for invalid in ("", "0", "-1", "nan", "inf"):
            dialog.edit_spacing.setText("5")
            dialog.edit_spacing.editingFinished.emit()
            dialog.edit_spacing.setText(invalid)
            dialog.edit_spacing.editingFinished.emit()
            QApplication.processEvents()
            self.assertEqual(dialog.edit_spacing.text(), invalid)
            self.assertFalse(dialog.btn_run_metrics.isEnabled())
            with patch.object(
                QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok
            ):
                dialog._run_metrics_from_editor()
            self.assertEqual(dispatched["count"], 0)
            self.assertIsNone(load_manual_measurement_snapshot(root, sample_id))
        dialog.edit_spacing.setText("5")
        dialog.edit_spacing.editingFinished.emit()
        self.assertTrue(dialog.btn_run_metrics.isEnabled())
        with patch(
            "actintrack_app.manual_trace_dialog.save_manual_measurement_settings",
            side_effect=OSError("disk full"),
        ), patch.object(QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok):
            dialog.edit_spacing.setText("6")
            dialog.edit_spacing.editingFinished.emit()
            self.assertFalse(dialog.btn_run_metrics.isEnabled())
            dialog._refresh()
            self.assertEqual(dialog.edit_spacing.text(), "6")
            dialog._run_metrics_from_editor()
        self.assertEqual(dispatched["count"], 0)
        self.assertEqual(load_manual_measurement_settings(root, sample_id).spacing_value, 5.0)
        dialog.edit_spacing.setText("5")
        dialog.edit_spacing.editingFinished.emit()
        index = dialog.combo_spacing_unit.findData(SPACING_UNIT_UM)
        dialog.combo_spacing_unit.setCurrentIndex(index)
        QApplication.processEvents()
        self.assertFalse(dialog.btn_run_metrics.isEnabled())
        self.assertIn("calibration", dialog.lbl_measurement.text().lower())
        dialog.combo_spacing_unit.setCurrentIndex(dialog.combo_spacing_unit.findData(SPACING_UNIT_PX))
        dialog.edit_spacing.setText("5")
        dialog.edit_spacing.editingFinished.emit()
        with patch.object(QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok):
            dialog._run_metrics_from_editor()
        self.assertEqual(dispatched["count"], 1)
        self.assertIsNotNone(load_manual_measurement_snapshot(root, sample_id))
        self.assertIn("Analysis → Manual Filament Orientation", dialog.lbl_run_outcome.text())
        self.assertRegex(dialog.lbl_measurement.text(), r"^Pooled median \d+\.\d{3}°$")
        dialog.edit_spacing.setText("6")
        dialog.edit_spacing.editingFinished.emit()
        QApplication.processEvents()
        self.assertTrue(dialog.btn_run_metrics.isEnabled())
        self.assertEqual(dialog.lbl_run_outcome.text(), "")
        self.assertIn("stale", dialog.lbl_measurement.text().lower())

    def test_video_spacing_edit_updates_run_and_never_dispatches_stale_settings(self) -> None:
        root, sample_id, stored = self._workspace()
        self._assert_spacing_run_guard(root, sample_id, stored)

    def test_image_spacing_edit_updates_run_and_never_dispatches_stale_settings(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / "cell.png"
        cv2.imwrite(str(source), _solid_frame(40))
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        stored = root / str(row["stored_path"])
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
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, ann)
        document = new_manual_track_document(
            sample_id=sample_id,
            source_path=str(stored),
            source_filename=stored.name,
            raw_width=RAW_W,
            raw_height=RAW_H,
        )
        add_track(document, track_id="trk_a", name="Cable", color="#4fc3f7", start_frame=0)
        confirm_frame(document, "trk_a", 0, PATH)
        save_manual_tracks(root, document)
        self._assert_spacing_run_guard(root, sample_id, stored)
