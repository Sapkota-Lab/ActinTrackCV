"""Sample Results show current manual values beside automatic orientation."""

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
from actintrack_app.manual_track_persistence import save_manual_tracks
from actintrack_app.manual_tracks import add_track, confirm_frame, new_manual_track_document
from actintrack_app.manual_filament_orientation_window import (
    ManualFilamentOrientationWindow,
)
from actintrack_app.manual_trace_dialog import TraceFilamentsDialog, open_trace_filaments_dialog
from actintrack_app.metadata import save_sample_crop_annotation
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import draft_video_structural_orientation_path
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, NucleusReference
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.workflow_state import build_manual_sample_result_rows


RAW_W, RAW_H = 64, 48
PATH = ((10.0, 12.0), (28.0, 20.0), (40.0, 30.0))
LONG_NAME = "Very long filament name that must wrap inside Sample Results"


def _frame() -> np.ndarray:
    frame = np.full((RAW_H, RAW_W, 3), 40, dtype=np.uint8)
    frame[8:16, 8:16] = (255, 40, 0)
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
            frame = _frame()
            frame[:] = (value, value, value)
            cv2.line(frame, (10, 12), (40, 30), (220, 220, 220), 2)
            writer.write(frame)
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


class ManualSampleResultRowTests(unittest.TestCase):
    def test_manual_states_stay_separate_and_hide_stale_numbers(self) -> None:
        missing = build_manual_sample_result_rows(
            presence="missing", freshness=None, is_current=False
        )
        self.assertEqual(missing[0].primary, "—")
        self.assertIn("have not been run", missing[0].note)
        stale = build_manual_sample_result_rows(
            presence="present",
            freshness="stale",
            is_current=False,
            pooled_median_deg=12.3456,
        )
        self.assertEqual(stale[0].primary, "—")
        self.assertIn("outdated", stale[0].note.lower())
        self.assertNotIn("12.346", stale[0].primary)
        failed = build_manual_sample_result_rows(
            presence="present",
            freshness="current",
            is_current=True,
            failed_reason="Manual measurements unavailable: no accepted local samples.",
            pooled_median_deg=12.3,
        )
        self.assertEqual(failed[0].primary, "—")
        self.assertIn("unavailable", failed[0].note)
        pending = build_manual_sample_result_rows(
            presence="missing",
            freshness=None,
            is_current=False,
            pending_reason="Set a positive sample spacing.",
        )
        self.assertIn("spacing", pending[0].note.lower())
        valid = build_manual_sample_result_rows(
            presence="present",
            freshness="current",
            is_current=True,
            pooled_median_deg=69.5577,
            equal_filaments_median_deg=69.5577,
        )
        self.assertEqual(len(valid), 2)
        self.assertEqual(valid[0].primary, "69.558°")
        self.assertEqual(valid[1].primary, "69.558°")
        self.assertEqual(
            [row.label for row in valid],
            [
                "Manual Filament Orientation (pooled median)",
                "Manual Filament Orientation (equal filaments)",
            ],
        )


class ActiveSampleResultsManualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace(self, kind: str, *, nucleus: bool = True) -> tuple[Path, str, Path]:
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
        kwargs = dict(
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
            cutoff_boundary=CutoffBoundary(y=36.0),
            cell_region=CellRegion.from_rect(crop),
        )
        if nucleus:
            kwargs["nucleus_reference"] = NucleusReference(x=20.0, y=36.0)
        save_sample_crop_annotation(
            root / METADATA_DIR / CROP_METADATA_JSON,
            sample_id,
            build_sample_annotation(**kwargs),
        )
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
            name=LONG_NAME,
            color="#4fc3f7",
            start_frame=0,
        )
        confirm_frame(document, "trk_a", 0, PATH)
        save_manual_tracks(root, document)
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

    def _result_texts(self, window: MainWindow) -> list[str]:
        return [
            label.text()
            for label in window._sample_results_rows_host.findChildren(QLabel)
            if label.text()
        ]

    def _assert_analysis_menu_manual_details(
        self, window: MainWindow, sample_id: str, *, image: bool
    ) -> None:
        window._current_sample_id = sample_id
        window._on_manual_filament_orientation()
        QApplication.processEvents()
        inspectors = [
            item
            for item in window._measurement_inspectors
            if isinstance(item, ManualFilamentOrientationWindow)
        ]
        self.assertEqual(len(inspectors), 1)
        view = inspectors[0]
        self.addCleanup(view.close)
        self.assertTrue(view._display is not None and view._display.is_current)
        self.assertRegex(view.lbl_all_locations.text(), r"All locations: -?\d+\.\d{3}°$")
        self.assertRegex(
            view.lbl_equal_filaments.text(), r"Equal filaments: -?\d+\.\d{3}°$"
        )
        self.assertGreater(view.tbl_tracks.rowCount(), 0)
        self.assertEqual(view.tbl_tracks.item(0, 0).text(), LONG_NAME)
        median_col = 1
        count_col = 2 if image else 3
        self.assertRegex(view.tbl_tracks.item(0, median_col).text(), r"^-?\d+\.\d{3}°$")
        self.assertRegex(view.tbl_tracks.item(0, count_col).text(), r"^\d+$")
        self.assertGreater(int(view.tbl_tracks.item(0, count_col).text()), 0)

    def test_image_sample_results_show_manual_below_orientation(self) -> None:
        root, sample_id, _stored = self._workspace("image")
        window = self._open_active(root, sample_id)
        window.btn_run_metrics.click()
        QApplication.processEvents()
        texts = self._result_texts(window)
        self.assertIn("F-actin Orientation (median)", texts)
        self.assertIn("Manual Filament Orientation (pooled median)", texts)
        self.assertIn("Manual Filament Orientation (equal filaments)", texts)
        self.assertNotIn(LONG_NAME, texts)
        self.assertFalse(any(text.endswith(" samples") for text in texts))
        self.assertLess(
            texts.index("F-actin Orientation (median)"),
            texts.index("Manual Filament Orientation (pooled median)"),
        )
        pooled = texts[texts.index("Manual Filament Orientation (pooled median)") + 1]
        self.assertRegex(pooled, r"^\d+\.\d{3}°$")
        self._assert_analysis_menu_manual_details(window, sample_id, image=True)

    def test_video_sample_results_show_manual_and_save_structural(self) -> None:
        root, sample_id, stored = self._workspace("video")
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
        dialog.close()
        window.btn_run_metrics.click()
        QApplication.processEvents()
        self.assertTrue(draft_video_structural_orientation_path(root, sample_id).is_file())
        texts = self._result_texts(window)
        self.assertIn("Video F-actin Orientation (pooled median)", texts)
        self.assertIn("Manual Filament Orientation (pooled median)", texts)
        self.assertNotIn("No saved video structural orientation result.", " ".join(texts))
        self.assertNotIn(LONG_NAME, texts)
        self.assertNotIn("Orientation coverage", texts)
        self.assertFalse(any(text.endswith(" samples") for text in texts))
        self._assert_analysis_menu_manual_details(window, sample_id, image=False)

    def test_missing_video_structural_after_manual_run_shows_actionable_reason(self) -> None:
        root, sample_id, _stored = self._workspace("video")
        window = self._open_active(root, sample_id)
        window.btn_run_metrics.click()
        QApplication.processEvents()
        snapshot = draft_video_structural_orientation_path(root, sample_id)
        self.assertTrue(snapshot.is_file())
        snapshot.unlink()
        window._update_sample_results_panel()
        QApplication.processEvents()
        texts = " ".join(self._result_texts(window))
        self.assertIn("No saved video structural orientation result. Run Metrics to compute it.", texts)
        self.assertIn("Manual Filament Orientation (pooled median)", texts)
        self.assertNotRegex(
            texts,
            r"Video F-actin Orientation \(pooled median\) \d+\.\d{3}°",
        )

    def test_video_without_nucleus_shows_structural_block_and_manual(self) -> None:
        root, sample_id, _stored = self._workspace("video", nucleus=False)
        window = self._open_active(root, sample_id)
        window.run_metrics_for_sample_id(sample_id)
        window._update_sample_results_panel()
        QApplication.processEvents()
        texts = " ".join(self._result_texts(window))
        self.assertIn("Set the nucleus to run F-actin Orientation", texts)
        self.assertIn("Manual Filament Orientation", texts)
        self.assertIn("Confirm a fixed nucleus before manual measurement.", texts)
        self.assertNotIn("Manual Filament Orientation (pooled median)", texts)
        self.assertFalse(draft_video_structural_orientation_path(root, sample_id).is_file())

    def test_return_from_editor_refreshes_sample_results(self) -> None:
        root, sample_id, stored = self._workspace("image")
        window = self._open_active(root, sample_id)
        window.btn_run_metrics.click()
        QApplication.processEvents()
        before = self._result_texts(window)
        self.assertIn("Manual Filament Orientation (pooled median)", before)
        dialog = TraceFilamentsDialog(
            window,
            root=root,
            sample_id=sample_id,
            media_path=stored,
            orientation=window._orientation,
        )
        dialog.session.begin_edit()
        dialog.session.draft_points = [(11.0, 12.0), (29.0, 21.0), (41.0, 30.0)]
        dialog.session.confirm_edit()
        dialog.close()
        with patch(
            "actintrack_app.manual_trace_dialog.TraceFilamentsDialog",
            return_value=dialog,
        ), patch.object(dialog, "exec", return_value=0):
            open_trace_filaments_dialog(window)
        QApplication.processEvents()
        texts = " ".join(self._result_texts(window))
        self.assertIn("F-actin Orientation (median)", texts)
        self.assertIn("Manual Filament Orientation", texts)
        self.assertIn("Manual measurement inputs changed.", texts)
        self.assertNotIn("Manual Filament Orientation (pooled median)", texts)
        self.assertNotRegex(
            texts,
            r"Manual Filament Orientation \(pooled median\).*?\d+\.\d{3}°",
        )

    def test_blank_image_shows_orientation_failure_and_manual_values(self) -> None:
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
        save_sample_crop_annotation(
            root / METADATA_DIR / CROP_METADATA_JSON,
            sample_id,
            build_sample_annotation(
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
            ),
        )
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
        window = self._open_active(root, sample_id)
        window.btn_run_metrics.click()
        QApplication.processEvents()
        texts = " ".join(self._result_texts(window))
        self.assertIn("F-actin Orientation (median)", texts)
        self.assertIn("valid local orientation measurement", texts)
        self.assertIn("Manual Filament Orientation (pooled median)", texts)
        self.assertRegex(texts, r"Manual Filament Orientation \(pooled median\) \d+\.\d{3}°")


if __name__ == "__main__":
    unittest.main()
