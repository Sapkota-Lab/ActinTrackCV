"""VO-9: read-only Manual Filament Orientation in Metric Analysis VIEW."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication

from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.manual_measurement_run import (
    build_manual_measurement_run_inputs,
    compute_and_persist_manual_measurements,
)
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    ManualMeasurementSettings,
    save_manual_measurement_settings,
)
from actintrack_app.manual_metric_analysis import (
    ALL_FILAMENTS_ID,
    INSPECTION_MODE_MANUAL_ORIENTATION,
    decode_manual_inspection_frames,
    frame_view_for_selection,
    load_manual_metric_inspection_cache,
    map_raw_direction_to_inspection,
    map_raw_point_to_inspection,
)
from actintrack_app.manual_metric_analysis_render import render_manual_metric_overlay
from actintrack_app.manual_track_persistence import load_manual_tracks, save_manual_tracks
from actintrack_app.manual_tracks import (
    add_track,
    confirm_frame,
    mark_missing,
    new_manual_track_document,
)
from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.metadata import get_sample_annotation, save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI, raw_point_to_oriented
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import (
    draft_structural_orientation_path,
    draft_video_structural_orientation_path,
)
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.video_structural_orientation_display import (
    source_frame_index_for_preview_slot,
)


RAW_W, RAW_H = 64, 48
PATH = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))
PATH_B = ((12.0, 28.0), (24.0, 22.0), (36.0, 16.0))


def _frame(value: int = 40) -> np.ndarray:
    frame = np.full((RAW_H, RAW_W, 3), int(value), dtype=np.uint8)
    frame[8:16, 8:16] = (255, value, 0)
    cv2.line(frame, (10, 12), (40, 30), (220, 220, 220), 2)
    return frame


def _write_image(path: Path) -> None:
    cv2.imwrite(str(path), _frame())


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


class ManualMetricMappingTests(unittest.TestCase):
    def test_raw_points_and_directions_follow_saved_orientation_and_crop(self) -> None:
        from actintrack_app.manual_measurement_run import ManualMeasurementRunInputs

        orientation = OrientationState(rotation_angle_degrees=90.0, mirror_y_axis=True)
        crop = RectROI(4, 6, 20, 18)
        inputs = ManualMeasurementRunInputs(
            sample_id="s1",
            source_path="cell.png",
            source_filename="cell.png",
            source_frame_count=1,
            raw_width=RAW_W,
            raw_height=RAW_H,
            orientation=orientation,
            nucleus_xy_oriented=(20.0, 36.0),
            nucleus_xy_raw=(20.0, 36.0),
            spacing_value=5.0,
            spacing_unit=SPACING_UNIT_PX,
            microns_per_pixel=None,
            restrict_to_analysis_region=True,
            crop=crop,
            geometry_fingerprint=(),
            valid_mask=None,
        )
        mapped = map_raw_point_to_inspection(10.0, 12.0, inputs)
        oriented = raw_point_to_oriented(
            10.0,
            12.0,
            raw_width=RAW_W,
            raw_height=RAW_H,
            state=orientation,
        )
        self.assertAlmostEqual(mapped[0], oriented[0] - crop.x)
        self.assertAlmostEqual(mapped[1], oriented[1] - crop.y)
        direction = map_raw_direction_to_inspection(10.0, 12.0, (1.0, 0.0), inputs)
        self.assertIsNotNone(direction)
        assert direction is not None
        start = map_raw_point_to_inspection(10.0, 12.0, inputs)
        end = map_raw_point_to_inspection(11.0, 12.0, inputs)
        expected = np.array([end[0] - start[0], end[1] - start[1]], dtype=float)
        expected /= np.linalg.norm(expected)
        self.assertAlmostEqual(direction[0], float(expected[0]))
        self.assertAlmostEqual(direction[1], float(expected[1]))

    def test_renderer_draws_samples_without_connecting_gaps(self) -> None:
        from actintrack_app.manual_metric_analysis import MappedManualSample, ManualMetricFrameView

        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        view = ManualMetricFrameView(
            source_frame_index=0,
            decoded=True,
            empty_reason="",
            median_deg=12.0,
            accepted_count=2,
            scope_label="Image",
            samples=(
                MappedManualSample("a", 0, 8.0, 8.0, (1.0, 0.0), "#ff0000"),
                MappedManualSample("a", 1, 30.0, 30.0, (1.0, 0.0), "#ff0000"),
            ),
        )
        painted = render_manual_metric_overlay(frame, view)
        self.assertGreater(int(painted[8, 8, 2]), 0)
        self.assertGreater(int(painted[30, 30, 2]), 0)
        self.assertEqual(int(painted[19, 19].sum()), 0)

    def test_renderer_keeps_five_pixel_sample_gaps_visible_on_small_crops(self) -> None:
        from actintrack_app.manual_metric_analysis import MappedManualSample, ManualMetricFrameView
        from actintrack_app.manual_metric_analysis_render import mark_metrics_for_frame

        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        view = ManualMetricFrameView(
            source_frame_index=0,
            decoded=True,
            empty_reason="",
            median_deg=12.0,
            accepted_count=2,
            scope_label="Image",
            samples=(
                MappedManualSample("a", 0, 10.0, 16.0, (1.0, 0.0), "#ff0000"),
                MappedManualSample("a", 1, 15.0, 16.0, (1.0, 0.0), "#ff0000"),
            ),
        )
        radius, tick_half = mark_metrics_for_frame(32, 48)
        self.assertEqual(radius, 1)
        self.assertLessEqual(tick_half, 1.0)
        painted = render_manual_metric_overlay(frame, view)
        self.assertGreater(int(painted[16, 10, 2]), 200)
        self.assertGreater(int(painted[16, 15, 2]), 200)
        self.assertLess(int(painted[16, 12, 2]), 40)
        self.assertLess(int(painted[16, 13, 2]), 40)


class ManualMetricAnalysisGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._warning_calls: list[tuple[str, str]] = []

        def _record_warning(_parent, title, text) -> None:
            self._warning_calls.append((str(title), str(text)))

        self._warning_patch = patch(
            "actintrack_app.gui.gui_dialogs.warning",
            side_effect=_record_warning,
        )
        self._warning_patch.start()

    def tearDown(self) -> None:
        self._warning_patch.stop()

    def _workspace(
        self,
        *,
        video: bool,
        crop: RectROI | None = RectROI(8, 8, 48, 32),
        orientation: OrientationState | None = None,
        restrict: bool = True,
        two_tracks: bool = False,
        missing_second: bool = False,
    ) -> tuple[Path, str, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / ("clip.avi" if video else "cell.png")
        if video:
            if not _write_video(source):
                self.skipTest("MJPG encoder is unavailable")
        else:
            _write_image(source)
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        stored = root / str(row["stored_path"])
        orientation = orientation or OrientationState()
        region = None if crop is None else CellRegion.from_rect(crop)
        cutoff = None if crop is None else CutoffBoundary(y=36.0)
        ann = build_sample_annotation(
            sample_id=sample_id,
            group=breed,
            batch_name=str(row.get("batch_name", source.stem)),
            batch_id=str(row.get("batch_id", "")),
            original_file=str(row.get("original_filename", source.name)),
            stored_raw_path=str(row.get("stored_path", "")),
            reference_frame_index=0,
            orientation=orientation,
            roi=crop,
            original_dimensions={"width": RAW_W, "height": RAW_H},
            oriented_dimensions={"width": RAW_W, "height": RAW_H},
            review_status="approved",
            nucleus_reference=NucleusReference(x=20.0, y=36.0),
            cutoff_boundary=cutoff,
            cell_region=region,
        )
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, ann)
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, restrict),
        )
        document = new_manual_track_document(
            sample_id=sample_id,
            source_path=str(stored),
            source_filename=stored.name,
            raw_width=RAW_W,
            raw_height=RAW_H,
        )
        add_track(document, track_id="trk_a", name="Cable", color="#ff0000", start_frame=0)
        confirm_frame(document, "trk_a", 0, PATH)
        if video:
            confirm_frame(document, "trk_a", 1, PATH)
            if missing_second:
                mark_missing(document, "trk_a", 1)
            confirm_frame(document, "trk_a", 2, PATH)
        if two_tracks:
            add_track(document, track_id="trk_b", name="Brace", color="#00ff00", start_frame=0)
            confirm_frame(document, "trk_b", 0, PATH_B)
            if video:
                confirm_frame(document, "trk_b", 1, PATH_B)
                confirm_frame(document, "trk_b", 2, PATH_B)
        save_manual_tracks(root, document)
        return root, sample_id, stored

    def _open(self, root: Path) -> MainWindow:
        with patch("actintrack_app.gui.default_workspace_root", return_value=root), patch(
            "actintrack_app.gui.DEFAULT_SOURCE_ROOT", root
        ):
            window = MainWindow()
        window._project_root = root
        window.resize(1280, 800)
        window.show()
        QApplication.processEvents()
        return window

    def _activate(self, window: MainWindow, sample_id: str) -> None:
        row = window._sample_row_for_id(sample_id)
        window._set_active_sample(row)
        window._load_sample_data_context()
        QApplication.processEvents()

    def _run_manual(self, window: MainWindow, sample_id: str) -> None:
        status = window.run_metrics_for_sample_id(sample_id)
        self.assertIn(status, {"analyzed", "error"})

    def test_image_manual_only_inspects_saved_snapshot(self) -> None:
        root, sample_id, _stored = self._workspace(video=False)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            draft = draft_structural_orientation_path(root, sample_id)
            if draft.is_file():
                draft.unlink()
            self._activate(window, sample_id)
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            self.assertEqual(window._cropped_metric_mode, INSPECTION_MODE_MANUAL_ORIENTATION)
            self.assertTrue(window._sample_playback_host.isHidden())
            self.assertEqual(window.combo_manual_metric_filament.itemData(0), ALL_FILAMENTS_ID)
            self.assertEqual(window.combo_manual_metric_filament.itemData(1), "trk_a")
            self.assertIn("Image", window.lbl_manual_metric_scope.text())
            self.assertRegex(window.lbl_manual_metric_median.text(), r"Pooled median \d+\.\d{3}°")
            self.assertRegex(window.lbl_manual_metric_count.text(), r"Accepted samples? \d+")
            self.assertFalse(hasattr(window, "lbl_manual_metric_color"))
            self.assertTrue(window.combo_manual_metric_filament.itemIcon(0).isNull())
            self.assertFalse(window.combo_manual_metric_filament.itemIcon(1).isNull())
            for label in (
                window.lbl_manual_metric_scope,
                window.lbl_manual_metric_median,
                window.lbl_manual_metric_count,
                window.lbl_manual_metric_reason,
            ):
                self.assertIn("#9da5b4", label.styleSheet().lower())
            session = window._metric_analysis_session
            self.assertIsNotNone(session)
            assert session is not None
            self.assertIsNotNone(session.manual_metric_cache)
            self.assertEqual(session.nucleus_xy_crop, session.manual_metric_cache.nucleus_xy)
        finally:
            window.close()

    def test_video_manual_mode_uses_exact_source_indices(self) -> None:
        root, sample_id, _stored = self._workspace(video=True, missing_second=True)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            snapshot_path = draft_video_structural_orientation_path(root, sample_id)
            if snapshot_path.is_file():
                snapshot_path.unlink()
            self._activate(window, sample_id)
            window._cropped_metric_mode = INSPECTION_MODE_MANUAL_ORIENTATION
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            window._cropped_metric_mode = INSPECTION_MODE_MANUAL_ORIENTATION
            window._rebind_metric_preview_for_mode(sample_id)
            session = window._metric_analysis_session
            self.assertIsNotNone(session)
            assert session is not None
            self.assertEqual(session.preview_source_frame_indices, (0, 1, 2))
            window._show_cropped_preview_frame(1)
            source = source_frame_index_for_preview_slot(
                session.preview_source_frame_indices, 1
            )
            self.assertEqual(source, 1)
            self.assertEqual(window.lbl_manual_metric_scope.text(), "Frame 2 of 3")
            self.assertEqual(window.lbl_sample_frame.text(), "Frame 2 of 3")
            self.assertTrue(window.lbl_manual_metric_reason.text())
            self.assertEqual(window.lbl_manual_metric_median.text(), "Pooled median —")
        finally:
            window.close()

    def test_prefers_automatic_orientation_when_both_exist(self) -> None:
        root, sample_id, _stored = self._workspace(video=False)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            self.assertTrue(draft_structural_orientation_path(root, sample_id).is_file())
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            self.assertEqual(window._cropped_metric_mode, "orientation")
            window.combo_metric_mode.setCurrentIndex(
                window.combo_metric_mode.findData(INSPECTION_MODE_MANUAL_ORIENTATION)
            )
            QApplication.processEvents()
            self.assertEqual(window._cropped_metric_mode, INSPECTION_MODE_MANUAL_ORIENTATION)
            self.assertRegex(window.lbl_manual_metric_median.text(), r"Pooled median \d+\.\d{3}°")
            window.combo_metric_mode.setCurrentIndex(
                window.combo_metric_mode.findData("orientation")
            )
            QApplication.processEvents()
            self.assertEqual(window._cropped_metric_mode, "orientation")
            self.assertTrue(window._inspection_mode_has_result("orientation"))
        finally:
            window.close()

    def test_stale_manual_results_are_not_shown(self) -> None:
        root, sample_id, stored = self._workspace(video=False)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            document = load_manual_tracks(root, sample_id)
            assert document is not None
            confirm_frame(document, "trk_a", 0, ((11.0, 12.0), (29.0, 21.0), (41.0, 30.0)))
            save_manual_tracks(root, document)
            draft = draft_structural_orientation_path(root, sample_id)
            if draft.is_file():
                draft.unlink()
            self._activate(window, sample_id)
            entered = window.enter_metric_analysis_view_for_current_sample(quiet=True)
            if entered:
                window._cropped_metric_mode = INSPECTION_MODE_MANUAL_ORIENTATION
                window._rebind_metric_preview_for_mode(sample_id)
                self.assertFalse(window._inspection_mode_has_result(INSPECTION_MODE_MANUAL_ORIENTATION))
                self.assertNotRegex(window.lbl_manual_metric_median.text(), r"\d+\.\d{3}°")
            else:
                self.assertFalse(entered)
            cache = load_manual_metric_inspection_cache(
                root,
                sample_id,
                media_path=stored,
                media_type=SampleMediaType.IMAGE,
            )
            self.assertFalse(cache.is_current)
            view = frame_view_for_selection(cache, source_frame_index=0)
            self.assertIsNone(view.median_deg)
            self.assertEqual(view.samples, ())
        finally:
            window.close()

    def test_mode_switch_preserves_source_frame_when_possible(self) -> None:
        root, sample_id, _stored = self._workspace(video=True)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            self.assertTrue(
                any("starting point" in text for _title, text in self._warning_calls),
                self._warning_calls,
            )
            window.combo_metric_mode.setCurrentIndex(
                window.combo_metric_mode.findData("orientation")
            )
            QApplication.processEvents()
            self.assertIsNotNone(window._cropped_preview)
            assert window._cropped_preview is not None
            self.assertGreaterEqual(len(window._cropped_preview.frames), 2)
            window._show_cropped_preview_frame(1)
            session = window._metric_analysis_session
            assert session is not None
            source = source_frame_index_for_preview_slot(
                session.preview_source_frame_indices, 1
            )
            self.assertIsNotNone(source)
            window.combo_metric_mode.setCurrentIndex(
                window.combo_metric_mode.findData(INSPECTION_MODE_MANUAL_ORIENTATION)
            )
            QApplication.processEvents()
            switched = window._metric_analysis_session
            self.assertIsNotNone(switched)
            assert switched is not None
            self.assertIn(source, switched.preview_source_frame_indices or ())
            kept = source_frame_index_for_preview_slot(
                switched.preview_source_frame_indices,
                window._preview_frame_index,
            )
            self.assertEqual(kept, source)
        finally:
            window.close()

    def test_missing_decoded_frame_reports_explicit_reason(self) -> None:
        root, sample_id, stored = self._workspace(video=True)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            real_decode = decode_manual_inspection_frames

            def _drop_middle(media_path, run_inputs, *, media_type, source_indices):
                frames, failures = real_decode(
                    media_path,
                    run_inputs,
                    media_type=media_type,
                    source_indices=source_indices,
                )
                frames.pop(1, None)
                failures[1] = "Source frame 1 is missing from the decoded media."
                return frames, failures

            with patch(
                "actintrack_app.manual_metric_analysis.decode_manual_inspection_frames",
                side_effect=_drop_middle,
            ):
                cache = load_manual_metric_inspection_cache(
                    root,
                    sample_id,
                    media_path=stored,
                    media_type=SampleMediaType.VIDEO,
                )
            self.assertEqual(cache.source_frame_indices, (0, 1, 2))
            self.assertNotIn(1, cache.frames_by_source)
            view = frame_view_for_selection(cache, source_frame_index=1)
            self.assertFalse(view.decoded)
            self.assertIn("missing", view.empty_reason.lower())
            self.assertEqual(view.samples, ())
        finally:
            window.close()

    def test_unrestricted_full_frame_without_crop(self) -> None:
        root, sample_id, stored = self._workspace(
            video=False, crop=None, restrict=False
        )
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            window._on_clear_roi()
            annotation = get_sample_annotation(root, sample_id)
            if annotation:
                annotation["review_status"] = "approved"
                annotation["requires_review"] = False
                annotation["cutoff_boundary"] = {"y": 36.0}
                save_sample_crop_annotation(
                    root / METADATA_DIR / CROP_METADATA_JSON, sample_id, annotation
                )
            run_inputs = build_manual_measurement_run_inputs(
                root,
                sample_id,
                source_path=stored,
                source_frame_count=1,
                raw_width=RAW_W,
                raw_height=RAW_H,
            )
            compute_and_persist_manual_measurements(
                root=root,
                sample_id=sample_id,
                run_id="manual-unrestricted",
                run_inputs=run_inputs,
            )
            self._activate(window, sample_id)
            window._on_clear_roi()
            annotation = get_sample_annotation(root, sample_id)
            if annotation:
                annotation["review_status"] = "approved"
                annotation["requires_review"] = False
                annotation["cutoff_boundary"] = {"y": 36.0}
                save_sample_crop_annotation(
                    root / METADATA_DIR / CROP_METADATA_JSON, sample_id, annotation
                )
            cache = load_manual_metric_inspection_cache(
                root,
                sample_id,
                media_path=stored,
                media_type=SampleMediaType.IMAGE,
            )
            self.assertTrue(cache.is_current)
            assert cache.run_inputs is not None
            self.assertIsNone(cache.run_inputs.crop)
            frame = cache.frames_by_source[0]
            self.assertEqual(frame.shape[1], RAW_W)
            self.assertEqual(frame.shape[0], RAW_H)
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            self.assertEqual(window._cropped_metric_mode, INSPECTION_MODE_MANUAL_ORIENTATION)
            session = window._metric_analysis_session
            self.assertIsNotNone(session)
            assert session is not None
            self.assertEqual(session.analysis.frames[0].shape[1], RAW_W)
        finally:
            window.close()

    def test_inspection_does_not_reload_snapshot_per_frame(self) -> None:
        root, sample_id, _stored = self._workspace(video=True)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            window._cropped_metric_mode = INSPECTION_MODE_MANUAL_ORIENTATION
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            window._cropped_metric_mode = INSPECTION_MODE_MANUAL_ORIENTATION
            window._rebind_metric_preview_for_mode(sample_id)
            with patch(
                "actintrack_app.manual_metric_analysis.load_manual_filament_orientation_display"
            ) as load_display, patch(
                "actintrack_app.manual_measurement_persistence.load_manual_measurement_snapshot"
            ) as load_snapshot:
                window._show_cropped_preview_frame(0)
                window._show_cropped_preview_frame(1)
            load_display.assert_not_called()
            load_snapshot.assert_not_called()
        finally:
            window.close()

    def test_named_selector_is_keyed_by_track_id(self) -> None:
        root, sample_id, _stored = self._workspace(video=False, two_tracks=True)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            draft = draft_structural_orientation_path(root, sample_id)
            if draft.is_file():
                draft.unlink()
            self._activate(window, sample_id)
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            combo = window.combo_manual_metric_filament
            self.assertEqual(combo.itemData(1), "trk_a")
            self.assertEqual(combo.itemData(2), "trk_b")
            self.assertTrue(combo.itemIcon(0).isNull())
            self.assertFalse(combo.itemIcon(1).isNull())
            self.assertFalse(combo.itemIcon(2).isNull())
            combo.setCurrentIndex(0)
            QApplication.processEvents()
            self.assertRegex(window.lbl_manual_metric_median.text(), r"Pooled median \d+\.\d{3}°")
            combo.setCurrentIndex(2)
            QApplication.processEvents()
            self.assertRegex(window.lbl_manual_metric_median.text(), r"^Median \d+\.\d{3}°$")
            self.assertRegex(window.lbl_manual_metric_count.text(), r"Accepted samples? \d+")
            session = window._metric_analysis_session
            assert session is not None
            view = frame_view_for_selection(
                session.manual_metric_cache,
                source_frame_index=0,
                track_id="trk_b",
            )
            self.assertTrue(view.samples)
            self.assertTrue(all(sample.track_id == "trk_b" for sample in view.samples))
        finally:
            window.close()

    def _assert_readouts_visible_and_unclipped(self, window: MainWindow) -> None:
        page = window._manual_orientation_settings_page
        widgets = (
            window.combo_metric_mode,
            window.combo_manual_metric_filament,
            window.lbl_manual_metric_scope,
            window.lbl_manual_metric_median,
            window.lbl_manual_metric_count,
        )
        for widget in widgets:
            self.assertTrue(widget.isVisible(), widget.objectName() or widget.__class__.__name__)
            host = page if widget is not window.combo_metric_mode else window._metric_settings_host
            top_left = widget.mapTo(host, widget.rect().topLeft())
            bottom_right = widget.mapTo(host, widget.rect().bottomRight())
            self.assertGreaterEqual(top_left.x(), 0)
            self.assertGreaterEqual(top_left.y(), 0)
            self.assertLessEqual(bottom_right.x(), host.width())
            self.assertLessEqual(bottom_right.y(), host.height() + 1)
            if hasattr(widget, "text") and widget.text() and widget.width() > 0:
                needed = widget.heightForWidth(widget.width()) if widget.wordWrap() else 0
                if needed > 0:
                    self.assertGreaterEqual(widget.height() + 1, needed, widget.text())

    def test_shown_image_window_keeps_mode_selector_and_readouts_visible(self) -> None:
        root, sample_id, _stored = self._workspace(video=False, two_tracks=True)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            self.assertTrue(window.isVisible())
            self.assertTrue(window.combo_metric_mode.isVisible())
            self.assertTrue(window.combo_metric_mode.isEnabled())
            self.assertGreaterEqual(window.combo_metric_mode.count(), 2)
            window.combo_metric_mode.setCurrentIndex(
                window.combo_metric_mode.findData(INSPECTION_MODE_MANUAL_ORIENTATION)
            )
            QApplication.processEvents()
            self.assertEqual(window._cropped_metric_mode, INSPECTION_MODE_MANUAL_ORIENTATION)
            self.assertTrue(window._metric_settings_stack.isVisible())
            self._assert_readouts_visible_and_unclipped(window)
            window.combo_metric_mode.setCurrentIndex(
                window.combo_metric_mode.findData("orientation")
            )
            QApplication.processEvents()
            self.assertEqual(window._cropped_metric_mode, "orientation")
            self.assertTrue(window.combo_metric_mode.isVisible())
        finally:
            window.close()

    def test_shown_video_window_keeps_manual_readouts_visible(self) -> None:
        root, sample_id, _stored = self._workspace(video=True, two_tracks=True)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            window.combo_metric_mode.setCurrentIndex(
                window.combo_metric_mode.findData(INSPECTION_MODE_MANUAL_ORIENTATION)
            )
            QApplication.processEvents()
            self.assertTrue(window.isVisible())
            self.assertEqual(window.lbl_manual_metric_scope.text(), "Frame 1 of 3")
            self._assert_readouts_visible_and_unclipped(window)
        finally:
            window.close()

    def test_manual_mode_does_not_borrow_automatic_nucleus_or_overlay(self) -> None:
        root, sample_id, _stored = self._workspace(video=False)
        window = self._open(root)
        try:
            self._activate(window, sample_id)
            self._run_manual(window, sample_id)
            self.assertTrue(draft_structural_orientation_path(root, sample_id).is_file())
            self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
            window.combo_metric_mode.setCurrentIndex(
                window.combo_metric_mode.findData(INSPECTION_MODE_MANUAL_ORIENTATION)
            )
            QApplication.processEvents()
            session = window._metric_analysis_session
            self.assertIsNotNone(session)
            assert session is not None
            cache = session.manual_metric_cache
            self.assertIsNotNone(cache)
            assert cache is not None
            cache.is_current = False
            cache.nucleus_xy = None
            session.manual_metric_cache = cache
            session.nucleus_xy_crop = (3.0, 4.0)
            window._metric_analysis_orientation = type(
                "Auto",
                (),
                {"has_valid_result": True, "nucleus_reference_xy_px": (3.0, 4.0)},
            )()
            window._show_cropped_preview_frame(0)
            rebound = window._bind_metric_analysis_inspection(window._cropped_preview)
            self.assertIsNone(rebound.nucleus_xy_crop)
            self.assertIsNone(rebound.cutoff_y_crop)
        finally:
            window.close()
