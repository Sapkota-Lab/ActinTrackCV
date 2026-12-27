"""VO-6C: compact manual Filament Orientation results from a saved snapshot."""

from __future__ import annotations

import csv
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel

from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.manual_filament_orientation_display import (
    SOURCE_FRAME_INDEX_BASIS,
    current_manual_track_names,
    load_manual_filament_orientation_display,
    manual_filament_orientation_csv,
    summarize_saved_manual_snapshot,
)
from actintrack_app.manual_filament_orientation_window import (
    ManualFilamentOrientationWindow,
)
from actintrack_app.manual_measurement_persistence import (
    ManualMeasurementSnapshot,
    load_manual_measurement_snapshot,
)
from actintrack_app.manual_measurement_run import ManualMeasurementRunInputs
from actintrack_app.manual_measurement_settings import (
    SPACING_UNIT_PX,
    ManualMeasurementSettings,
    save_manual_measurement_settings,
)
from actintrack_app.manual_measurements import (
    ManualCoverageRow,
    ManualFilamentFrameResult,
    ManualLocalMeasurement,
    ManualVideoMeasurementResult,
    ManualVideoSummary,
)
from actintrack_app.manual_track_persistence import (
    archive_manual_tracks,
    load_manual_tracks,
    save_manual_tracks,
)
from actintrack_app.manual_tracks import (
    STATUS_CONFIRMED,
    STATUS_MISSING,
    add_track,
    confirm_frame,
    mark_missing,
    new_manual_track_document,
    rename_track,
)
from actintrack_app.metadata import save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import (
    draft_video_structural_orientation_path,
    manual_tracks_archive_dir,
)
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR


RAW_W, RAW_H = 64, 48
PATH = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))
PATH_B = ((12.0, 30.0), (24.0, 18.0), (36.0, 14.0))
SIX_TRACKS = (
    ("trk_a", "Cable", "#4fc3f7", PATH),
    ("trk_b", "Bundle", "#81c784", PATH_B),
    ("trk_c", "Strand", "#ffb74d", ((14.0, 14.0), (26.0, 22.0), (38.0, 28.0))),
    ("trk_d", "Fiber", "#e57373", ((16.0, 28.0), (28.0, 20.0), (40.0, 16.0))),
    ("trk_e", "Cord", "#ba68c8", ((18.0, 12.0), (30.0, 18.0), (42.0, 26.0))),
    ("trk_f", "Filament", "#4db6ac", ((20.0, 32.0), (32.0, 24.0), (44.0, 18.0))),
)


def _summary_label_texts(window: ManualFilamentOrientationWindow) -> list[str]:
    prefixes = ("All locations:", "Equal frames:", "Equal filaments:")
    found = [
        label.text()
        for label in window.findChildren(QLabel)
        if label.text().startswith(prefixes)
    ]
    ordered: list[str] = []
    for prefix in prefixes:
        ordered.extend(text for text in found if text.startswith(prefix))
    return ordered


def _assert_table_columns_fill(test: unittest.TestCase, table) -> None:
    header = table.horizontalHeader()
    total = sum(header.sectionSize(column) for column in range(table.columnCount()))
    test.assertGreaterEqual(total, table.viewport().width() - 2)
    for column in range(table.columnCount()):
        label = table.horizontalHeaderItem(column).text()
        test.assertGreaterEqual(
            header.sectionSize(column),
            header.fontMetrics().horizontalAdvance(label),
        )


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


def _filament_frame(track_id: str, frame_index: int, angles: tuple[float, ...]):
    accepted = tuple(float(angle) for angle in angles)
    locals_ = tuple(
        ManualLocalMeasurement(
            track_id=track_id,
            frame_index=frame_index,
            sample_index=index,
            s_px=float(index),
            x_px=0.0,
            y_px=0.0,
            tangent_xy=None,
            local_orientation_deg=None,
            angle_relative_nucleus_deg=angle,
            included=True,
            exclusion_reason="",
        )
        for index, angle in enumerate(accepted)
    )
    median = float(np.median(accepted)) if accepted else None
    return ManualFilamentFrameResult(
        track_id=track_id,
        track_name=track_id,
        frame_index=frame_index,
        status=STATUS_CONFIRMED,
        measured=True,
        locals=locals_,
        accepted_angles_deg=accepted,
        median_angle_relative_nucleus_deg=median,
        exclusion_reason="",
        confirmation_method=None,
        source_frame=frame_index,
    )


def _fixture_snapshot() -> ManualMeasurementSnapshot:
    frames = (
        _filament_frame("A", 0, (10, 10, 10, 10, 10)),
        _filament_frame("B", 0, (80,)),
        _filament_frame("A", 1, (30,)),
        ManualFilamentFrameResult(
            track_id="B",
            track_name="B",
            frame_index=1,
            status=STATUS_MISSING,
            measured=False,
            locals=(),
            accepted_angles_deg=(),
            median_angle_relative_nucleus_deg=None,
            exclusion_reason="Filament is marked missing on this frame.",
            confirmation_method=None,
            source_frame=1,
        ),
    )
    coverage = (
        ManualCoverageRow("A", 0, STATUS_CONFIRMED, ""),
        ManualCoverageRow("B", 0, STATUS_CONFIRMED, ""),
        ManualCoverageRow("A", 1, STATUS_CONFIRMED, ""),
        ManualCoverageRow("B", 1, STATUS_MISSING, "Filament is marked missing on this frame."),
    )
    result = ManualVideoMeasurementResult(
        sample_id="sample_1",
        source_frame_count=2,
        spacing_px=5.0,
        nucleus_xy_raw=(0.0, 5.0),
        filament_frames=frames,
        coverage=coverage,
        frames=(),
        tracks=(),
        video=ManualVideoSummary(None, None, None, (), (), 0),
        selected_track_ids=("A", "B"),
        frame_start=0,
        frame_end=1,
    )
    inputs = ManualMeasurementRunInputs(
        sample_id="sample_1",
        source_path="/lab/raw/cell.avi",
        source_filename="cell.avi",
        source_frame_count=2,
        raw_width=32,
        raw_height=32,
        orientation=OrientationState(),
        nucleus_xy_oriented=(0.0, 5.0),
        nucleus_xy_raw=(0.0, 5.0),
        spacing_value=5.0,
        spacing_unit=SPACING_UNIT_PX,
        microns_per_pixel=None,
        restrict_to_analysis_region=False,
        crop=None,
        geometry_fingerprint=(),
        valid_mask=None,
    )
    return ManualMeasurementSnapshot(1, "sample_1", "run-fixture", inputs, result)


class ManualFilamentOrientationDisplayTests(unittest.TestCase):
    def test_fixture_labels_match_equal_frame_and_equal_filament_hierarchies(self) -> None:
        display = summarize_saved_manual_snapshot(_fixture_snapshot())
        self.assertEqual(display.video_pooled_median_deg, 10.0)
        self.assertEqual(display.equal_frames_median_deg, 37.5)
        self.assertEqual(display.equal_filaments_median_deg, 50.0)
        frame0 = next(item for item in display.frames if item.source_frame_index == 0)
        self.assertEqual(frame0.pooled_median_deg, 10.0)
        self.assertEqual(frame0.equal_filament_median_deg, 45.0)
        track_a = next(item for item in display.tracks if item.track_id == "A")
        self.assertEqual(track_a.equal_frame_median_deg, 20.0)
        missing = next(row for row in display.coverage if row.track_id == "B" and row.frame_index == 1)
        self.assertEqual(missing.status, STATUS_MISSING)

    def test_filter_runs_before_summaries(self) -> None:
        display = summarize_saved_manual_snapshot(
            _fixture_snapshot(),
            track_ids=("A",),
            source_frame_start=0,
            source_frame_end=0,
        )
        self.assertEqual(display.video_pooled_median_deg, 10.0)
        self.assertEqual(display.equal_frames_median_deg, 10.0)
        self.assertEqual(display.equal_filaments_median_deg, 10.0)
        self.assertEqual(tuple(item.track_id for item in display.tracks), ("A",))
        self.assertEqual(tuple(item.source_frame_index for item in display.frames), (0,))

    def test_csv_keeps_full_precision_identities_and_index_basis(self) -> None:
        display = summarize_saved_manual_snapshot(_fixture_snapshot())
        text = manual_filament_orientation_csv(display)
        rows = list(csv.DictReader(io.StringIO(text)))
        video = next(row for row in rows if row["value_name"] == "equal_frames_median_deg")
        self.assertEqual(video["value"], repr(37.5))
        self.assertEqual(video["sample_id"], "sample_1")
        self.assertEqual(video["run_id"], "run-fixture")
        self.assertEqual(video["source_frame_index_basis"], SOURCE_FRAME_INDEX_BASIS)
        self.assertEqual(video["spacing_value"], repr(5.0))
        self.assertEqual(video["spacing_unit"], "px")
        local = next(row for row in rows if row["record_type"] == "local")
        self.assertEqual(local["track_id"], "A")
        self.assertEqual(local["source_frame_index"], "0")
        coverage = next(
            row
            for row in rows
            if row["record_type"] == "coverage" and row["track_id"] == "B" and row["source_frame_index"] == "1"
        )
        self.assertEqual(coverage["value_name"], STATUS_MISSING)
        excluded = next(
            row
            for row in rows
            if row["record_type"] == "track_frame" and row["track_id"] == "B" and row["source_frame_index"] == "1"
        )
        self.assertEqual(excluded["value"], "")
        self.assertIn("missing", excluded["exclusion_or_coverage_reason"].lower())

    def test_stale_csv_is_rejected(self) -> None:
        display = summarize_saved_manual_snapshot(_fixture_snapshot())
        stale = display.__class__(**{**display.__dict__, "is_current": False, "missing_reason": "outdated"})
        with self.assertRaises(ValueError):
            manual_filament_orientation_csv(stale)


class ManualFilamentOrientationFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace(
        self,
        *,
        second_track: bool = False,
        six_tracks: bool = False,
        frame_count: int = 3,
    ) -> tuple[Path, str, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / "clip.avi"
        frames = [_solid_frame(30 + (index * 8) % 180) for index in range(frame_count)]
        if not _write_video(source, frames):
            self.skipTest("MJPG encoder is unavailable")
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        stored = root / str(row["stored_path"])
        crop = RectROI(8, 8, 48, 32)
        ann = build_sample_annotation(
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
        if six_tracks:
            last = frame_count - 1
            for track_id, name, color, path in SIX_TRACKS:
                add_track(document, track_id=track_id, name=name, color=color, start_frame=0)
                for frame_index in range(min(10, frame_count)):
                    confirm_frame(document, track_id, frame_index, path)
                if last >= 10:
                    mark_missing(document, track_id, 10)
        else:
            add_track(document, track_id="trk_a", name="Cable", color="#4fc3f7", start_frame=0)
            confirm_frame(document, "trk_a", 0, PATH)
            confirm_frame(document, "trk_a", 1, PATH)
            if second_track:
                add_track(document, track_id="trk_b", name="Other", color="#81c784", start_frame=0)
                confirm_frame(document, "trk_b", 0, PATH_B)
                mark_missing(document, "trk_b", 1)
        save_manual_tracks(root, document)
        save_manual_measurement_settings(
            root,
            sample_id,
            ManualMeasurementSettings(5.0, SPACING_UNIT_PX, True),
        )
        return root, sample_id, stored

    def _open(self, root: Path) -> MainWindow:
        with patch("actintrack_app.gui.default_workspace_root", return_value=root), patch(
            "actintrack_app.gui.DEFAULT_SOURCE_ROOT", root
        ):
            window = MainWindow()
        window._project_root = root
        return window

    def test_missing_snapshot_shows_action_instead_of_zero(self) -> None:
        root, sample_id, stored = self._workspace()
        display = load_manual_filament_orientation_display(
            root, sample_id, media_path=stored
        )
        self.assertFalse(display.is_current)
        self.assertIsNone(display.video_pooled_median_deg)
        self.assertNotEqual(display.video_pooled_median_deg, 0.0)
        self.assertTrue(display.action)
        window = ManualFilamentOrientationWindow(
            root, sample_id, media_path=stored, sample_label="clip"
        )
        try:
            self.assertFalse(hasattr(window, "lbl_summaries"))
            self.assertIn("—", window.lbl_all_locations.text())
            self.assertIn("—", window.lbl_equal_frames.text())
            self.assertIn("—", window.lbl_equal_filaments.text())
            self.assertNotIn("0.0", window.lbl_all_locations.text())
            self.assertEqual(_summary_label_texts(window), [
                "All locations: —",
                "Equal frames: —",
                "Equal filaments: —",
            ])
            self.assertFalse(window.btn_copy.isEnabled())
            self.assertFalse(window.btn_csv.isEnabled())
            self.assertTrue(window.lbl_status.text())
        finally:
            window.close()

    def test_full_flow_reopen_filter_keyboard_and_csv(self) -> None:
        root, sample_id, stored = self._workspace(second_track=True)
        main = self._open(root)
        try:
            status = main.run_metrics_for_sample_id(sample_id)
            self.assertIn(status, {"analyzed", "error"})
            snapshot = load_manual_measurement_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            main._current_sample_id = sample_id
            main._current_sample = {"sample_id": sample_id, "batch_name": "clip"}
            main._on_manual_filament_orientation()
            inspectors = list(main._measurement_inspectors)
            self.assertEqual(len(inspectors), 1)
            view = inspectors[0]
            self.assertIsInstance(view, ManualFilamentOrientationWindow)
            self.assertTrue(view._display is not None and view._display.is_current)
            self.assertFalse(hasattr(view, "lbl_summaries"))
            self.assertEqual(len(_summary_label_texts(view)), 3)
            self.assertTrue(view.lbl_all_locations.text().startswith("All locations:"))
            self.assertTrue(view.lbl_equal_frames.text().startswith("Equal frames:"))
            self.assertTrue(view.lbl_equal_filaments.text().startswith("Equal filaments:"))
            self.assertIn("per-frame equal-filament summaries", view.lbl_equal_frames.toolTip())
            self.assertIn("per-track equal-frame summaries", view.lbl_equal_filaments.toolTip())
            self.assertIn("accepted local samples", view.lbl_all_locations.toolTip())
            self.assertNotIn("median of per-frame", view.lbl_all_locations.text())
            self.assertGreater(view.tbl_track_frames.rowCount(), 0)
            self.assertGreater(view.tbl_coverage.rowCount(), 0)
            self.assertEqual(view.list_tracks.item(0).text(), "Cable")
            self.assertEqual(view.list_tracks.item(0).toolTip(), "trk_a")
            self.assertEqual(view.tbl_track_frames.item(0, 0).text(), "Cable")
            self.assertEqual(view.tbl_track_frames.item(0, 0).toolTip(), "trk_a")
            self.assertRegex(view.lbl_all_locations.text(), r"All locations: -?\d+\.\d{3}°$")
            self.assertRegex(view.tbl_track_frames.item(0, 3).text(), r"^-?\d+\.\d{3}°$")
            self.assertNotRegex(view.tbl_track_frames.item(0, 3).text(), r"\d+\.\d{4,}")
            pooled = view._display.video_pooled_median_deg
            self.assertIsNotNone(pooled)
            view.copy_summaries()
            copied = QApplication.clipboard().text()
            self.assertIn(repr(float(pooled)), copied)
            self.assertIn(SOURCE_FRAME_INDEX_BASIS, copied)
            csv_path = root / "manual.csv"
            csv_path.write_text(manual_filament_orientation_csv(view._display), encoding="utf-8")
            exported = csv_path.read_text(encoding="utf-8")
            self.assertIn(repr(float(pooled)), exported)
            self.assertIn("0-based original source frame index", exported)
            view.list_tracks.item(1).setSelected(False)
            view.spin_end.setFocus()
            QTest.keyClick(view.spin_end, Qt.Key.Key_Down)
            view.btn_apply.click()
            self.assertEqual(view._display.selected_track_ids, ("trk_a",))
            self.assertEqual(view._display.source_frame_end, 1)
            self.assertTrue(all(item.track_id == "trk_a" for item in view._display.track_frames))
            view.list_tracks.clearSelection()
            view.refresh()
            self.assertIsNone(view._display.video_pooled_median_deg)
            self.assertIn("—", view.lbl_all_locations.text())
            self.assertEqual(_summary_label_texts(view), [
                "All locations: —",
                "Equal frames: —",
                "Equal filaments: —",
            ])
            view.close()
            reopened = ManualFilamentOrientationWindow(
                root, sample_id, media_path=stored, sample_label="clip"
            )
            try:
                self.assertTrue(reopened._display is not None and reopened._display.is_current)
                self.assertEqual(
                    reopened._display.video_pooled_median_deg,
                    snapshot.result.video.pooled_median_deg,
                )
            finally:
                reopened.close()
        finally:
            main.close()

    def test_stale_results_are_not_shown_or_exported(self) -> None:
        root, sample_id, stored = self._workspace()
        main = self._open(root)
        try:
            main.run_metrics_for_sample_id(sample_id)
            document = load_manual_tracks(root, sample_id)
            assert document is not None
            confirm_frame(document, "trk_a", 2, PATH)
            save_manual_tracks(root, document)
            display = load_manual_filament_orientation_display(
                root, sample_id, media_path=stored
            )
            self.assertFalse(display.is_current)
            self.assertIsNone(display.video_pooled_median_deg)
            window = ManualFilamentOrientationWindow(
                root, sample_id, media_path=stored
            )
            try:
                self.assertIn("outdated", window.lbl_status.text().lower())
                self.assertFalse(window.btn_csv.isEnabled())
                self.assertEqual(window.tbl_track_frames.rowCount(), 0)
            finally:
                window.close()
        finally:
            main.close()

    def test_same_second_archives_do_not_overwrite(self) -> None:
        root, sample_id, _stored = self._workspace()
        first = archive_manual_tracks(root, sample_id)
        self.assertIsNotNone(first)
        document = new_manual_track_document(
            sample_id=sample_id,
            source_path="clip.avi",
            source_filename="clip.avi",
            raw_width=RAW_W,
            raw_height=RAW_H,
        )
        add_track(document, track_id="trk_a", name="Cable", color="#4fc3f7", start_frame=0)
        confirm_frame(document, "trk_a", 0, PATH)
        save_manual_tracks(root, document)
        second = archive_manual_tracks(root, sample_id)
        self.assertIsNotNone(second)
        assert first is not None and second is not None
        self.assertNotEqual(first, second)
        self.assertTrue(first.is_file())
        self.assertTrue(second.is_file())
        archives = list(manual_tracks_archive_dir(root).glob(f"{sample_id}.*.json"))
        self.assertEqual(len(archives), 2)

    def test_six_track_filters_names_precision_and_applied_export(self) -> None:
        root, sample_id, stored = self._workspace(six_tracks=True, frame_count=15)
        main = self._open(root)
        try:
            status = main.run_metrics_for_sample_id(sample_id)
            self.assertIn(status, {"analyzed", "error"})
            snapshot = load_manual_measurement_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            view = ManualFilamentOrientationWindow(
                root, sample_id, media_path=stored, sample_label="clip"
            )
            try:
                view.show()
                QApplication.processEvents()
                self.assertTrue(view._display is not None and view._display.is_current)
                self.assertEqual(view.list_tracks.count(), 6)
                self.assertEqual(
                    [view.list_tracks.item(index).text() for index in range(6)],
                    [name for _track_id, name, _color, _path in SIX_TRACKS],
                )
                self.assertEqual(view.list_tracks.item(5).toolTip(), "trk_f")
                self.assertEqual(view.tabs.count(), 4)
                self.assertIs(view.tabs.widget(0), view.tbl_track_frames)
                self.assertGreaterEqual(view.tbl_track_frames.rowCount(), 6)
                self.assertGreaterEqual(view.list_tracks.viewport().height(), 80)
                header = view.tbl_track_frames.horizontalHeader()
                for column in range(view.tbl_track_frames.columnCount()):
                    label = view.tbl_track_frames.horizontalHeaderItem(column).text()
                    self.assertGreaterEqual(
                        header.sectionSize(column),
                        header.fontMetrics().horizontalAdvance(label),
                    )
                view.resize(1100, 760)
                QApplication.processEvents()
                self.assertGreater(view.tbl_track_frames.width(), 400)
                self.assertFalse(hasattr(view, "lbl_summaries"))
                self.assertEqual(len(_summary_label_texts(view)), 3)
                self.assertTrue(view.lbl_all_locations.isVisible())
                self.assertTrue(view.lbl_equal_frames.isVisible())
                self.assertTrue(view.lbl_equal_filaments.isVisible())
                _assert_table_columns_fill(self, view.tbl_track_frames)
                view.tabs.setCurrentWidget(view.tbl_frames)
                QApplication.processEvents()
                _assert_table_columns_fill(self, view.tbl_frames)
                view.tabs.setCurrentWidget(view.tbl_track_frames)
                pooled = view._display.video_pooled_median_deg
                self.assertIsNotNone(pooled)
                self.assertEqual(
                    view.lbl_all_locations.text(),
                    f"All locations: {float(pooled):.3f}°",
                )
                self.assertRegex(view.lbl_equal_frames.text(), r"Equal frames: -?\d+\.\d{3}°$")
                self.assertRegex(view.lbl_equal_filaments.text(), r"Equal filaments: -?\d+\.\d{3}°$")
                self.assertIn(snapshot.run_id, view.lbl_status.toolTip())
                self.assertNotIn(snapshot.run_id, view.lbl_status.text())
                csv_text = manual_filament_orientation_csv(view._display)
                csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
                pooled_row = next(
                    row for row in csv_rows if row["value_name"] == "video_pooled_median_deg"
                )
                self.assertIn("trk_a", csv_text)
                self.assertEqual(pooled_row["value"], repr(float(pooled)))
                self.assertEqual(pooled_row["track_id"], "")
                for index in range(view.list_tracks.count()):
                    view.list_tracks.item(index).setSelected(index < 2)
                view.spin_start.setValue(2)
                view.spin_end.setValue(6)
                self.assertFalse(view.btn_copy.isEnabled())
                self.assertFalse(view.btn_csv.isEnabled())
                QApplication.clipboard().setText("unchanged")
                view.copy_summaries()
                self.assertEqual(QApplication.clipboard().text(), "unchanged")
                view.btn_apply.click()
                self.assertEqual(view._display.selected_track_ids, ("trk_a", "trk_b"))
                self.assertEqual(view._display.source_frame_start, 2)
                self.assertEqual(view._display.source_frame_end, 6)
                self.assertTrue(
                    all(item.track_id in {"trk_a", "trk_b"} for item in view._display.track_frames)
                )
                self.assertTrue(
                    all(2 <= item.source_frame_index <= 6 for item in view._display.track_frames)
                )
                self.assertTrue(view.btn_copy.isEnabled())
                view.copy_summaries()
                copied = QApplication.clipboard().text()
                self.assertIn(repr(float(view._display.video_pooled_median_deg)), copied)
                filtered_csv = manual_filament_orientation_csv(view._display)
                self.assertIn("trk_a", filtered_csv)
                self.assertNotIn("trk_c", filtered_csv)
            finally:
                view.close()
        finally:
            main.close()

    def test_open_window_edits_block_stale_export(self) -> None:
        root, sample_id, stored = self._workspace()
        main = self._open(root)
        try:
            main.run_metrics_for_sample_id(sample_id)
            view = ManualFilamentOrientationWindow(
                root, sample_id, media_path=stored, sample_label="clip"
            )
            try:
                self.assertTrue(view._display is not None and view._display.is_current)
                view.copy_summaries()
                current_copy = QApplication.clipboard().text()
                self.assertTrue(current_copy)
                document = load_manual_tracks(root, sample_id)
                assert document is not None
                confirm_frame(document, "trk_a", 2, PATH)
                save_manual_tracks(root, document)
                QApplication.clipboard().setText("stale-guard")
                view.copy_summaries()
                self.assertEqual(QApplication.clipboard().text(), "stale-guard")
                self.assertFalse(view.btn_csv.isEnabled())
                self.assertIn("outdated", view.lbl_status.text().lower())
                self.assertEqual(view.tbl_track_frames.rowCount(), 0)
                self.assertIn("—", view.lbl_all_locations.text())
            finally:
                view.close()
        finally:
            main.close()

    def test_current_track_names_do_not_stale_results(self) -> None:
        root, sample_id, stored = self._workspace()
        main = self._open(root)
        try:
            main.run_metrics_for_sample_id(sample_id)
            document = load_manual_tracks(root, sample_id)
            assert document is not None
            rename_track(document, "trk_a", "Renamed cable")
            save_manual_tracks(root, document)
            names = current_manual_track_names(root, sample_id)
            self.assertEqual(names["trk_a"], "Renamed cable")
            display = load_manual_filament_orientation_display(
                root, sample_id, media_path=stored
            )
            self.assertTrue(display.is_current)
            self.assertEqual(display.track_frames[0].track_name, "Renamed cable")
            self.assertEqual(display.tracks[0].track_name, "Renamed cable")
            view = ManualFilamentOrientationWindow(
                root, sample_id, media_path=stored, sample_label="clip"
            )
            try:
                self.assertEqual(view.list_tracks.item(0).text(), "Renamed cable")
                self.assertEqual(view.list_tracks.item(0).toolTip(), "trk_a")
                csv_text = manual_filament_orientation_csv(view._display)
                self.assertIn("trk_a", csv_text)
            finally:
                view.close()
        finally:
            main.close()

    def test_analysis_menu_opens_manual_only_video_without_structural_results(self) -> None:
        root, sample_id, stored = self._workspace()
        main = self._open(root)
        try:
            status = main.run_metrics_for_sample_id(sample_id)
            self.assertIn(status, {"analyzed", "error"})
            snapshot = load_manual_measurement_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            structural = draft_video_structural_orientation_path(root, sample_id)
            if structural.is_file():
                structural.unlink()
            self.assertFalse(structural.is_file())
            main._current_sample_id = sample_id
            main._current_sample = {"sample_id": sample_id, "batch_name": "clip"}
            main._sync_trace_filaments_action(True)
            self.assertTrue(main._act_manual_filament_orientation.isEnabled())
            main._on_manual_filament_orientation()
            inspectors = list(main._measurement_inspectors)
            self.assertEqual(len(inspectors), 1)
            view = inspectors[0]
            self.assertIsInstance(view, ManualFilamentOrientationWindow)
            self.assertTrue(view._display is not None and view._display.is_current)
            self.assertEqual(view._media_path, stored)
            view.close()
        finally:
            main.close()


if __name__ == "__main__":
    unittest.main()
