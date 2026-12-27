"""Sample load reuses track/snapshot reads and keeps freshness after edits."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QLabel

from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    ManualMeasurementSettings,
    save_manual_measurement_settings,
)
from actintrack_app.manual_track_persistence import (
    load_manual_tracks,
    save_manual_tracks,
)
from actintrack_app.manual_tracks import (
    add_track,
    confirm_frame,
    new_manual_track_document,
)
from actintrack_app.metadata import save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_load_reads import (
    current_sample_load_read_scope,
    sample_load_read_scope,
)
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import (
    draft_video_structural_orientation_path,
    manual_tracks_path,
)
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.video_structural_orientation_persistence import (
    load_video_structural_orientation_snapshot,
)


RAW_W, RAW_H = 128, 128
FRAMES = 15
TRACKS = 4


def _frame(index: int) -> np.ndarray:
    frame = np.full((RAW_H, RAW_W, 3), 20 + index, dtype=np.uint8)
    cv2.line(frame, (20, 20), (90, 90), (220, 220, 220), 2)
    return frame


def _write_video(path: Path) -> bool:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (RAW_W, RAW_H)
    )
    if not writer.isOpened():
        writer.release()
        return False
    try:
        for index in range(FRAMES):
            writer.write(_frame(index))
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


class SampleLoadReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace(self) -> tuple[Path, str, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / "clip.avi"
        if not _write_video(source):
            self.skipTest("MJPG encoder is unavailable")
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        stored = root / str(row["stored_path"])
        crop = RectROI(8, 8, 112, 112)
        save_sample_crop_annotation(
            root / METADATA_DIR / CROP_METADATA_JSON,
            sample_id,
            build_sample_annotation(
                sample_id=sample_id,
                group=breed,
                batch_name=str(row.get("batch_name", "clip")),
                batch_id=str(row.get("batch_id", "")),
                original_file=str(row.get("original_filename", source.name)),
                stored_raw_path=str(row.get("stored_path", "")),
                reference_frame_index=0,
                orientation=OrientationState(),
                roi=crop,
                original_dimensions={"width": RAW_W, "height": RAW_H},
                oriented_dimensions={"width": RAW_W, "height": RAW_H},
                review_status="approved",
                nucleus_reference=NucleusReference(x=28.0, y=110.0),
                cutoff_boundary=CutoffBoundary(y=110.0),
                cell_region=CellRegion.from_rect(crop),
            ),
        )
        document = new_manual_track_document(
            sample_id=sample_id,
            source_path=str(stored),
            source_filename=stored.name,
            raw_width=RAW_W,
            raw_height=RAW_H,
        )
        for track_index in range(TRACKS):
            track_id = f"trk_{track_index}"
            add_track(
                document,
                track_id=track_id,
                name=f"Cable {track_index}",
                color="#4fc3f7",
                start_frame=0,
            )
            for frame_index in range(FRAMES):
                points = tuple(
                    (20.0 + track_index * 4 + point * 2.0, 20.0 + point * 2.0)
                    for point in range(22)
                )
                confirm_frame(document, track_id, frame_index, points)
        save_manual_tracks(root, document)
        save_manual_measurement_settings(
            root, sample_id, ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True)
        )
        return root, sample_id, stored

    def _open(self, root: Path) -> MainWindow:
        with patch("actintrack_app.gui.default_workspace_root", return_value=root), patch(
            "actintrack_app.gui.DEFAULT_SOURCE_ROOT", root
        ):
            window = MainWindow()
        window.show()
        QApplication.processEvents()
        self.addCleanup(window.close)
        return window

    def _result_texts(self, window: MainWindow) -> str:
        return " ".join(
            label.text()
            for label in window._sample_results_rows_host.findChildren(QLabel)
            if label.text()
        )

    def test_sample_load_batches_refreshes_and_reuses_reads(self) -> None:
        root, sample_id, _stored = self._workspace()
        window = self._open(root)
        status = window.run_metrics_for_sample_id(sample_id)
        self.assertEqual(status, "analyzed")
        row = window._sample_row_for_id(sample_id)
        window._set_active_sample(None)
        window.reset_preview_state(clear_image=True)
        QApplication.processEvents()

        counts = {"tracks": 0, "video": 0, "results": 0, "track_parse": 0, "video_parse": 0}
        orig_tracks = load_manual_tracks
        orig_video = load_video_structural_orientation_snapshot
        orig_results = MainWindow._update_sample_results_panel
        orig_track_parse = __import__(
            "actintrack_app.manual_track_persistence", fromlist=["_document_from_dict"]
        )._document_from_dict
        orig_video_parse = __import__(
            "actintrack_app.video_structural_orientation_persistence",
            fromlist=["_snapshot_from_dict"],
        )._snapshot_from_dict

        def count_tracks(*args, **kwargs):
            counts["tracks"] += 1
            return orig_tracks(*args, **kwargs)

        def count_video(*args, **kwargs):
            counts["video"] += 1
            return orig_video(*args, **kwargs)

        def count_results(self):
            if not self.__dict__.get("_sample_load_refresh_deferred"):
                counts["results"] += 1
            return orig_results(self)

        def count_track_parse(*args, **kwargs):
            counts["track_parse"] += 1
            return orig_track_parse(*args, **kwargs)

        def count_video_parse(*args, **kwargs):
            counts["video_parse"] += 1
            return orig_video_parse(*args, **kwargs)

        with patch(
            "actintrack_app.manual_track_persistence.load_manual_tracks",
            side_effect=count_tracks,
        ), patch(
            "actintrack_app.manual_measurement_run.load_manual_tracks",
            side_effect=count_tracks,
        ), patch(
            "actintrack_app.manual_filament_orientation_display.load_manual_tracks",
            side_effect=count_tracks,
        ), patch(
            "actintrack_app.video_structural_orientation_persistence.load_video_structural_orientation_snapshot",
            side_effect=count_video,
        ), patch(
            "actintrack_app.video_structural_orientation_freshness.load_video_structural_orientation_snapshot",
            side_effect=count_video,
        ), patch.object(
            MainWindow, "_update_sample_results_panel", count_results
        ), patch(
            "actintrack_app.manual_track_persistence._document_from_dict",
            side_effect=count_track_parse,
        ), patch(
            "actintrack_app.video_structural_orientation_persistence._snapshot_from_dict",
            side_effect=count_video_parse,
        ):
            window._set_active_sample(row)
            self.assertTrue(window._load_sample_data_context())
            QApplication.processEvents()

        self.assertEqual(counts["results"], 1)
        self.assertEqual(counts["track_parse"], 1)
        self.assertEqual(counts["video_parse"], 1)
        self.assertLess(counts["tracks"], 24)
        self.assertLess(counts["video"], 17)
        self.assertIsNone(current_sample_load_read_scope())
        texts = self._result_texts(window)
        self.assertIn("Manual Filament Orientation (pooled median)", texts)
        self.assertIn("Video F-actin Orientation (pooled median)", texts)

    def test_freshness_updates_after_track_edit_and_reload(self) -> None:
        root, sample_id, _stored = self._workspace()
        window = self._open(root)
        self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
        row = window._sample_row_for_id(sample_id)
        window._set_active_sample(row)
        self.assertTrue(window._load_sample_data_context())
        QApplication.processEvents()
        self.assertIn("Manual Filament Orientation (pooled median)", self._result_texts(window))

        document = load_manual_tracks(root, sample_id)
        self.assertIsNotNone(document)
        assert document is not None
        confirm_frame(
            document,
            "trk_0",
            0,
            tuple((22.0 + point * 2.0, 21.0 + point * 2.0) for point in range(22)),
        )
        save_manual_tracks(root, document)
        window._set_active_sample(row)
        self.assertTrue(window._load_sample_data_context())
        QApplication.processEvents()
        texts = self._result_texts(window)
        self.assertIn("Manual Filament Orientation", texts)
        self.assertNotIn("Manual Filament Orientation (pooled median)", texts)
        self.assertTrue(
            "outdated" in texts.lower() or "inputs changed" in texts.lower()
        )

    def test_scope_sees_replaced_files_and_clears_after_errors(self) -> None:
        root, sample_id, stored = self._workspace()
        window = self._open(root)
        self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
        snapshot_path = draft_video_structural_orientation_path(root, sample_id)
        self.assertTrue(snapshot_path.is_file())

        with sample_load_read_scope():
            first = load_manual_tracks(root, sample_id)
            self.assertIsNotNone(first)
            snapshot = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            document = load_manual_tracks(root, sample_id)
            assert document is not None
            document.tracks[0].name = "Renamed cable"
            save_manual_tracks(root, document)
            reloaded = load_manual_tracks(root, sample_id)
            self.assertIsNotNone(reloaded)
            assert reloaded is not None
            self.assertEqual(reloaded.tracks[0].name, "Renamed cable")
            snapshot_path.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(Exception):
                load_video_structural_orientation_snapshot(root, sample_id)

        self.assertIsNone(current_sample_load_read_scope())
        with self.assertRaises(Exception):
            load_video_structural_orientation_snapshot(root, sample_id)

        other = new_manual_track_document(
            sample_id=sample_id,
            source_path=str(stored),
            source_filename=stored.name,
            raw_width=RAW_W,
            raw_height=RAW_H,
        )
        add_track(other, track_id="trk_z", name="Other", color="#81c784", start_frame=0)
        confirm_frame(other, "trk_z", 0, ((20.0, 20.0), (40.0, 40.0), (60.0, 60.0)))
        save_manual_tracks(root, other)
        loaded = load_manual_tracks(root, sample_id)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual([track.track_id for track in loaded.tracks], ["trk_z"])

    def _atomic_replace_preserving_size_mtime(self, path: Path, new_bytes: bytes) -> None:
        before = path.stat()
        self.assertEqual(len(new_bytes), before.st_size)
        tmp = path.with_name(f".{path.name}.replace")
        tmp.write_bytes(new_bytes)
        os.utime(tmp, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(tmp, path)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = path.stat()
        self.assertEqual(after.st_size, before.st_size)
        self.assertEqual(after.st_mtime_ns, before.st_mtime_ns)

    def test_same_size_mtime_atomic_replacement_misses_cache(self) -> None:
        root, sample_id, _stored = self._workspace()
        track_path = manual_tracks_path(root, sample_id)
        original = track_path.read_bytes()
        self.assertIn(b"Cable 0", original)
        replacement = original.replace(b"Cable 0", b"Cable X", 1)
        with sample_load_read_scope():
            first = load_manual_tracks(root, sample_id)
            self.assertIsNotNone(first)
            assert first is not None
            self.assertEqual(first.tracks[0].name, "Cable 0")
            cached = load_manual_tracks(root, sample_id)
            self.assertIsNotNone(cached)
            assert cached is not None
            self.assertEqual(cached.tracks[0].name, "Cable 0")
            self._atomic_replace_preserving_size_mtime(track_path, replacement)
            reloaded = load_manual_tracks(root, sample_id)
            self.assertIsNotNone(reloaded)
            assert reloaded is not None
            self.assertEqual(reloaded.tracks[0].name, "Cable X")

    def test_change_during_read_does_not_cache_old_content(self) -> None:
        root, sample_id, _stored = self._workspace()
        track_path = manual_tracks_path(root, sample_id)
        original = track_path.read_bytes()
        replacement = original.replace(b"Cable 0", b"Cable X", 1)
        real_read = Path.read_text
        replaced = {"done": False}

        def racing_read(path_obj: Path, *args, **kwargs):
            text = real_read(path_obj, *args, **kwargs)
            if Path(path_obj).resolve() == track_path.resolve() and not replaced["done"]:
                replaced["done"] = True
                self._atomic_replace_preserving_size_mtime(track_path, replacement)
            return text

        with sample_load_read_scope(), patch.object(Path, "read_text", racing_read):
            first = load_manual_tracks(root, sample_id)
            self.assertIsNotNone(first)
            assert first is not None
            self.assertEqual(first.tracks[0].name, "Cable 0")
            second = load_manual_tracks(root, sample_id)
            self.assertIsNotNone(second)
            assert second is not None
            self.assertEqual(second.tracks[0].name, "Cable X")


if __name__ == "__main__":
    unittest.main()
