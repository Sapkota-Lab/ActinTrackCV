"""VO-10: transition-scoped read reuse and coalesced refreshes."""

from __future__ import annotations

import faulthandler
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
from actintrack_app.manual_measurement_persistence import (
    load_manual_measurement_snapshot,
)
from actintrack_app.manual_measurement_run import (
    build_manual_measurement_run_inputs,
    compute_and_persist_manual_measurements,
)
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    ManualMeasurementSettings,
    save_manual_measurement_settings,
)
from actintrack_app.manual_metric_analysis import INSPECTION_MODE_MANUAL_ORIENTATION
from actintrack_app.manual_track_persistence import load_manual_tracks, save_manual_tracks
from actintrack_app.manual_tracks import add_track, confirm_frame, new_manual_track_document
from actintrack_app.metadata import save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.preview_workflow import (
    DECODE_STATUS_TRUNCATED,
    IndexedDecodedCrop,
    SequentialIndexedCropDecodeResult,
    read_indexed_cropped_frames_from_video,
)
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_load_reads import (
    current_sample_load_read_scope,
    sample_load_read_scope,
)
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import draft_manual_measurements_path
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.video_structural_orientation_persistence import (
    load_video_structural_orientation_snapshot,
)


RAW_W, RAW_H = 64, 48
PATH = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))


def _frame(value: int = 40) -> np.ndarray:
    frame = np.full((RAW_H, RAW_W, 3), int(value), dtype=np.uint8)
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
        for index in range(3):
            writer.write(_frame(40 + index))
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


class TransitionReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        faulthandler.dump_traceback_later(75, exit=True)
        self._warning_patch = patch("actintrack_app.gui.gui_dialogs.warning")
        self._warning_patch.start()

    def tearDown(self) -> None:
        self._warning_patch.stop()
        faulthandler.cancel_dump_traceback_later()

    def _workspace(self, *, video: bool) -> tuple[Path, str, Path]:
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
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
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
            confirm_frame(document, "trk_a", 2, PATH)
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
        self.addCleanup(window.close)
        return window

    def _load_tree(self, window: MainWindow, sample_id: str) -> None:
        item = window._find_sample_tree_item(sample_id)
        self.assertIsNotNone(item)
        window._load_sample_from_tree_item(item)
        QApplication.processEvents()

    def _persist_manual(self, root: Path, sample_id: str, stored: Path, *, video: bool) -> None:
        inputs = build_manual_measurement_run_inputs(
            root,
            sample_id,
            source_path=stored,
            source_frame_count=3 if video else 1,
            raw_width=RAW_W,
            raw_height=RAW_H,
        )
        compute_and_persist_manual_measurements(
            root=root,
            sample_id=sample_id,
            run_id="vo10",
            run_inputs=inputs,
        )

    def test_nested_scope_reuses_outer_reads(self) -> None:
        root, sample_id, stored = self._workspace(video=False)
        self._persist_manual(root, sample_id, stored, video=False)
        with sample_load_read_scope():
            first = load_manual_measurement_snapshot(root, sample_id)
            with sample_load_read_scope():
                second = load_manual_measurement_snapshot(root, sample_id)
            self.assertIs(first, second)
            self.assertIsNotNone(current_sample_load_read_scope())
        self.assertIsNone(current_sample_load_read_scope())

    def test_image_switch_reuses_manual_snapshot_and_freshness_inputs(self) -> None:
        root, sample_id, stored = self._workspace(video=False)
        window = self._open(root)
        self._load_tree(window, sample_id)
        self._persist_manual(root, sample_id, stored, video=False)
        self._load_tree(window, sample_id)

        counts = {"manual_parse": 0, "freshness": 0, "geometry": 0, "results": 0}
        orig_parse = __import__(
            "actintrack_app.manual_measurement_persistence",
            fromlist=["_snapshot_from_dict"],
        )._snapshot_from_dict
        orig_fresh = __import__(
            "actintrack_app.manual_measurement_run",
            fromlist=["_build_manual_measurement_freshness_inputs_uncached"],
        )._build_manual_measurement_freshness_inputs_uncached
        orig_geom = __import__(
            "actintrack_app.manual_measurement_run",
            fromlist=["_cheap_source_geometry_uncached"],
        )._cheap_source_geometry_uncached
        orig_results = MainWindow._update_sample_results_panel

        def count_parse(*args, **kwargs):
            counts["manual_parse"] += 1
            return orig_parse(*args, **kwargs)

        def count_fresh(*args, **kwargs):
            counts["freshness"] += 1
            return orig_fresh(*args, **kwargs)

        def count_geom(*args, **kwargs):
            counts["geometry"] += 1
            return orig_geom(*args, **kwargs)

        def count_results(self):
            if int(self.__dict__.get("_metric_transition_depth") or 0) <= 0:
                counts["results"] += 1
            return orig_results(self)

        with patch(
            "actintrack_app.manual_measurement_persistence._snapshot_from_dict",
            side_effect=count_parse,
        ), patch(
            "actintrack_app.manual_measurement_run._build_manual_measurement_freshness_inputs_uncached",
            side_effect=count_fresh,
        ), patch(
            "actintrack_app.manual_measurement_run._cheap_source_geometry_uncached",
            side_effect=count_geom,
        ), patch.object(MainWindow, "_update_sample_results_panel", count_results):
            self.assertTrue(
                window.enter_metric_analysis_view_for_current_sample(quiet=True)
            )
            QApplication.processEvents()
            window.combo_metric_mode.setCurrentIndex(
                window.combo_metric_mode.findData(INSPECTION_MODE_MANUAL_ORIENTATION)
            )
            QApplication.processEvents()
            window._exit_cropped_preview_mode()
            QApplication.processEvents()
            self._load_tree(window, sample_id)

        self.assertLess(counts["manual_parse"], 8)
        self.assertLessEqual(counts["freshness"], 6)
        self.assertLessEqual(counts["geometry"], 4)
        self.assertGreaterEqual(counts["results"], 1)
        self.assertLessEqual(counts["results"], 4)
        freshness = window._manual_measurement_freshness_for_sample(sample_id)
        self.assertTrue(freshness.is_current)
        self.assertIsNone(current_sample_load_read_scope())

    def test_video_enter_reuses_geometry_and_video_snapshot(self) -> None:
        root, sample_id, stored = self._workspace(video=True)
        window = self._open(root)
        self._load_tree(window, sample_id)
        self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
        self._load_tree(window, sample_id)

        counts = {"video_parse": 0, "geometry": 0, "freshness": 0}
        orig_parse = __import__(
            "actintrack_app.video_structural_orientation_persistence",
            fromlist=["_snapshot_from_dict"],
        )._snapshot_from_dict
        orig_geom = __import__(
            "actintrack_app.manual_measurement_run",
            fromlist=["cheap_video_geometry"],
        ).cheap_video_geometry
        orig_fresh = __import__(
            "actintrack_app.manual_measurement_run",
            fromlist=["_build_manual_measurement_freshness_inputs_uncached"],
        )._build_manual_measurement_freshness_inputs_uncached

        def count_parse(*args, **kwargs):
            counts["video_parse"] += 1
            return orig_parse(*args, **kwargs)

        def count_geom(*args, **kwargs):
            counts["geometry"] += 1
            return orig_geom(*args, **kwargs)

        def count_fresh(*args, **kwargs):
            counts["freshness"] += 1
            return orig_fresh(*args, **kwargs)

        with patch(
            "actintrack_app.video_structural_orientation_persistence._snapshot_from_dict",
            side_effect=count_parse,
        ), patch(
            "actintrack_app.video_structural_orientation_freshness.load_video_structural_orientation_snapshot",
            side_effect=load_video_structural_orientation_snapshot,
        ), patch(
            "actintrack_app.manual_measurement_run.cheap_video_geometry",
            side_effect=count_geom,
        ), patch(
            "actintrack_app.manual_measurement_run._build_manual_measurement_freshness_inputs_uncached",
            side_effect=count_fresh,
        ):
            self.assertTrue(
                window.enter_metric_analysis_view_for_current_sample(quiet=True)
            )
            QApplication.processEvents()

        self.assertLessEqual(counts["video_parse"], 2)
        self.assertLess(counts["geometry"], 8)
        self.assertLessEqual(counts["freshness"], 2)
        self.assertTrue(window._metric_analysis_view_active)
        self.assertIsNone(current_sample_load_read_scope())

    def test_edit_and_replacement_are_not_hidden_by_reuse(self) -> None:
        root, sample_id, stored = self._workspace(video=False)
        window = self._open(root)
        self._load_tree(window, sample_id)
        self._persist_manual(root, sample_id, stored, video=False)
        self._load_tree(window, sample_id)
        self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
        window._exit_cropped_preview_mode()

        document = __import__(
            "actintrack_app.manual_track_persistence", fromlist=["load_manual_tracks"]
        ).load_manual_tracks(root, sample_id)
        self.assertIsNotNone(document)
        assert document is not None
        confirm_frame(
            document,
            "trk_a",
            0,
            ((11.0, 13.0), (29.0, 21.0), (41.0, 31.0)),
        )
        save_manual_tracks(root, document)
        self._load_tree(window, sample_id)
        freshness = window._manual_measurement_freshness_for_sample(sample_id)
        self.assertFalse(freshness.is_current)

        snapshot_path = draft_manual_measurements_path(root, sample_id)
        snapshot_path.write_text("{not-json", encoding="utf-8")
        with self.assertRaises(Exception):
            load_manual_measurement_snapshot(root, sample_id)
        self._load_tree(window, sample_id)
        self.assertIsNone(current_sample_load_read_scope())

    def test_preview_reuse_releases_on_sample_switch(self) -> None:
        root, sample_id, stored = self._workspace(video=False)
        window = self._open(root)
        self._load_tree(window, sample_id)
        self._persist_manual(root, sample_id, stored, video=False)
        self._load_tree(window, sample_id)
        self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
        self.assertIsNotNone(window.__dict__.get("_metric_preview_reuse"))
        window._exit_cropped_preview_mode()
        window._set_active_sample(None)
        self.assertIsNone(window.__dict__.get("_metric_preview_reuse"))

    def test_sample_load_populates_results_once_inside_read_scope(self) -> None:
        root, sample_id, stored = self._workspace(video=False)
        window = self._open(root)
        self._load_tree(window, sample_id)
        self._persist_manual(root, sample_id, stored, video=False)
        counts = {"populate": 0, "scope": 0}
        orig = __import__(
            "actintrack_app.gui", fromlist=["populate_sample_results_rows"]
        ).populate_sample_results_rows

        def count_populate(*args, **kwargs):
            counts["populate"] += 1
            if current_sample_load_read_scope() is not None:
                counts["scope"] += 1
            return orig(*args, **kwargs)

        window._set_active_sample(None)
        window.reset_preview_state(clear_image=True)
        QApplication.processEvents()
        with patch("actintrack_app.gui.populate_sample_results_rows", side_effect=count_populate):
            self._load_tree(window, sample_id)

        self.assertEqual(counts["populate"], 1)
        self.assertEqual(counts["scope"], 1)
        self.assertIsNone(current_sample_load_read_scope())

    def test_same_geometry_rename_and_recolor_rebuild_bindings(self) -> None:
        root, sample_id, stored = self._workspace(video=False)
        window = self._open(root)
        self._load_tree(window, sample_id)
        self._persist_manual(root, sample_id, stored, video=False)
        self._load_tree(window, sample_id)
        self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
        self.assertEqual(window.combo_manual_metric_filament.itemText(1), "Cable")
        window._exit_cropped_preview_mode()

        document = load_manual_tracks(root, sample_id)
        self.assertIsNotNone(document)
        assert document is not None
        document.tracks[0].name = "Renamed cable"
        document.tracks[0].color = "#00ff00"
        save_manual_tracks(root, document)
        self._load_tree(window, sample_id)
        freshness = window._manual_measurement_freshness_for_sample(sample_id)
        self.assertTrue(freshness.is_current)
        self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
        self.assertEqual(window.combo_manual_metric_filament.itemText(1), "Renamed cable")
        cache = window._metric_analysis_session.manual_metric_cache
        self.assertEqual(cache.names_by_track["trk_a"], "Renamed cable")
        self.assertEqual(cache.colors_by_track["trk_a"], "#00ff00")
        reused = window.__dict__.get("_metric_preview_reuse") or {}
        manual = reused.get("manual")
        self.assertIsNotNone(manual)
        self.assertEqual(set(manual[1]), {"frames", "source_indices"})

    def test_preview_reuse_skips_oversized_frames_before_copy(self) -> None:
        root, sample_id, stored = self._workspace(video=False)
        window = self._open(root)
        window.__dict__["_metric_preview_reuse_max_bytes"] = 1
        self._load_tree(window, sample_id)
        self._persist_manual(root, sample_id, stored, video=False)
        self._load_tree(window, sample_id)
        self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
        reused = window.__dict__.get("_metric_preview_reuse")
        self.assertTrue(reused is None or "manual" not in reused)
        self.assertIsNotNone(window._cropped_preview)
        self.assertGreater(len(window._cropped_preview.frames), 0)

    def test_replaced_source_is_decoded_again(self) -> None:
        root, sample_id, stored = self._workspace(video=False)
        window = self._open(root)
        self._load_tree(window, sample_id)
        self._persist_manual(root, sample_id, stored, video=False)
        self._load_tree(window, sample_id)
        self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
        before = window._cropped_preview.frames[0].copy()
        window._exit_cropped_preview_mode()

        replacement = np.full((RAW_H, RAW_W, 3), 200, dtype=np.uint8)
        cv2.imwrite(str(stored), replacement)
        self._load_tree(window, sample_id)
        self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
        after = window._cropped_preview.frames[0]
        self.assertFalse(np.array_equal(before, after))
        self.assertGreater(int(after.mean()), int(before.mean()))

        other = root.parent / "other_ws"
        create_project_structure(other)
        window._load_project(other, "switched")
        self.assertIsNone(window.__dict__.get("_metric_preview_reuse"))

    def _select_mode(self, window: MainWindow, mode: str) -> None:
        index = window.combo_metric_mode.findData(mode)
        self.assertGreaterEqual(index, 0)
        window.combo_metric_mode.setCurrentIndex(index)
        QApplication.processEvents()

    def test_truncated_video_preview_is_shown_but_not_cached(self) -> None:
        root, sample_id, _stored = self._workspace(video=True)
        window = self._open(root)
        self._load_tree(window, sample_id)
        self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
        self._load_tree(window, sample_id)

        calls = {"decode": 0}
        orig = read_indexed_cropped_frames_from_video

        def truncated_then_complete(*args, **kwargs):
            calls["decode"] += 1
            decoded = orig(*args, **kwargs)
            if calls["decode"] == 1:
                prefix = decoded.frames[:1]
                return SequentialIndexedCropDecodeResult(
                    frames=tuple(
                        IndexedDecodedCrop(
                            frame_index=item.frame_index,
                            crop=item.crop,
                            decoded=item.decoded,
                            failure_reason=item.failure_reason,
                        )
                        for item in prefix
                    ),
                    reported_frame_count=decoded.reported_frame_count,
                    decoded_frame_count=len(prefix),
                    terminal_status=DECODE_STATUS_TRUNCATED,
                    terminal_reason="Decoded fewer frames than the reported frame count.",
                    crop_roi=decoded.crop_roi,
                )
            return decoded

        with patch(
            "actintrack_app.gui.read_indexed_cropped_frames_from_video",
            side_effect=truncated_then_complete,
        ):
            self.assertTrue(
                window.enter_metric_analysis_view_for_current_sample(quiet=True)
            )
            self._select_mode(window, "orientation")
            self.assertIsNotNone(window._cropped_preview)
            self.assertEqual(len(window._cropped_preview.frames), 1)
            reused = window.__dict__.get("_metric_preview_reuse") or {}
            self.assertNotIn("video_orientation", reused)

            window._exit_cropped_preview_mode()
            self.assertTrue(
                window.enter_metric_analysis_view_for_current_sample(quiet=True)
            )
            self._select_mode(window, "orientation")
            self.assertGreater(len(window._cropped_preview.frames), 1)
            reused = window.__dict__.get("_metric_preview_reuse") or {}
            self.assertIn("video_orientation", reused)

            window._exit_cropped_preview_mode()
            before = calls["decode"]
            self.assertTrue(
                window.enter_metric_analysis_view_for_current_sample(quiet=True)
            )
            self._select_mode(window, "orientation")
            self.assertEqual(calls["decode"], before)
            self.assertGreater(len(window._cropped_preview.frames), 1)

    def test_preview_reuse_combined_budget_evicts_other_kind(self) -> None:
        root, sample_id, stored = self._workspace(video=True)
        window = self._open(root)
        self._load_tree(window, sample_id)
        self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
        self._persist_manual(root, sample_id, stored, video=True)
        self._load_tree(window, sample_id)
        self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
        self._select_mode(window, "orientation")
        video_entry = (window.__dict__.get("_metric_preview_reuse") or {}).get(
            "video_orientation"
        )
        self.assertIsNotNone(video_entry)
        video_bytes = window._preview_reuse_nbytes(video_entry[1]["frames"])
        self._select_mode(window, INSPECTION_MODE_MANUAL_ORIENTATION)
        manual_entry = (window.__dict__.get("_metric_preview_reuse") or {}).get("manual")
        self.assertIsNotNone(manual_entry)
        manual_bytes = window._preview_reuse_nbytes(manual_entry[1]["frames"])
        window._exit_cropped_preview_mode()
        window._release_metric_preview_reuse()

        limit = max(video_bytes, manual_bytes)
        self.assertGreater(video_bytes + manual_bytes, limit)
        window.__dict__["_metric_preview_reuse_max_bytes"] = limit
        self.assertTrue(window.enter_metric_analysis_view_for_current_sample(quiet=True))
        self._select_mode(window, "orientation")
        self._select_mode(window, INSPECTION_MODE_MANUAL_ORIENTATION)
        reused = window.__dict__.get("_metric_preview_reuse") or {}
        retained = window._preview_reuse_retained_nbytes()
        self.assertLessEqual(retained, limit)
        self.assertIn("manual", reused)
        self.assertNotIn("video_orientation", reused)
        self.assertIsNotNone(window._cropped_preview)
        self.assertGreater(len(window._cropped_preview.frames), 0)
