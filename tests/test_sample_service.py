"""Tests for sample create/replace/clear/delete workflow."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from actintrack_app.batch_manager import create_batch, get_batch_by_name
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.metadata import (
    get_sample_annotation,
    load_samples_csv,
    save_sample_crop_annotation,
)
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import (
    batch_has_auto_generated_name,
    clear_sample_derived_state,
    create_sample_from_data,
    create_samples_from_data_files,
    default_sample_name_from_path,
    delete_sample_and_artifacts,
    format_sample_import_summary,
    get_primary_data_row,
    replace_sample_data,
    sample_has_derived_state,
    validate_av_mp4_data_file,
)
from actintrack_app.manual_track_persistence import load_manual_tracks, save_manual_tracks
from actintrack_app.manual_tracks import add_track, confirm_frame, new_manual_track_document
from actintrack_app.schema_compat import (
    draft_optical_flow_path,
    draft_structural_orientation_path,
    draft_tracking_path,
    manual_tracks_archive_dir,
    manual_tracks_path,
)
from actintrack_app.utils import DATA_FILES_CSV, METADATA_DIR, SAMPLE_REGISTRY_JSON


def _write_test_video(path: Path, frames: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (32, 32),
    )
    for i in range(frames):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :] = (i * 40, 0, 0)
        writer.write(frame)
    writer.release()


class SampleServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        create_project_structure(self.root)
        record = create_condition_group(self.root, "Test Group")
        self.breed = record.id
        self.video_a = self.root / "source_a.mp4"
        self.video_b = self.root / "source_b.mp4"
        _write_test_video(self.video_a)
        _write_test_video(self.video_b)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_default_sample_name_from_path(self) -> None:
        self.assertEqual(
            default_sample_name_from_path(Path("/tmp/My Clip.avi")),
            "My Clip",
        )

    def test_validate_rejects_non_video(self) -> None:
        bad = self.root / "notes.txt"
        bad.write_text("x", encoding="utf-8")
        ok, msg = validate_av_mp4_data_file(bad)
        self.assertFalse(ok)
        self.assertTrue(msg)

    def test_validate_accepts_mp4(self) -> None:
        ok, msg = validate_av_mp4_data_file(self.video_a)
        self.assertTrue(ok)
        self.assertEqual(msg, "")

    def test_create_sample_from_data(self) -> None:
        batch, row = create_sample_from_data(self.root, self.breed, self.video_a)
        self.assertEqual(batch["batch_name"], "source_a")
        self.assertEqual(row["original_filename"], "source_a.mp4")
        self.assertTrue(batch_has_auto_generated_name(self.root, self.breed, "source_a"))
        df = load_samples_csv(self.root / METADATA_DIR / DATA_FILES_CSV)
        self.assertEqual(len(df), 1)
        registry = json.loads(
            (self.root / METADATA_DIR / SAMPLE_REGISTRY_JSON).read_text(encoding="utf-8")
        )
        entry = registry[self.breed][0]
        self.assertTrue(entry.get("auto_generated_name"))
        self.assertEqual(entry.get("source_filename"), "source_a.mp4")

    def test_replace_on_legacy_empty_sample(self) -> None:
        batch = create_batch(self.root, self.breed, "LegacyEmpty", batch_number=1)
        row = replace_sample_data(
            self.root, self.breed, batch["batch_name"], self.video_a
        )
        self.assertEqual(row["original_filename"], "source_a.mp4")
        self.assertIsNotNone(get_primary_data_row(self.root, self.breed, "LegacyEmpty"))

    def test_replace_clears_derived_state(self) -> None:
        batch, row = create_sample_from_data(self.root, self.breed, self.video_a)
        sid = str(row["sample_id"])
        crop_path = self.root / METADATA_DIR / "crop_metadata.json"
        save_sample_crop_annotation(
            crop_path,
            sid,
            {"sample_id": sid, "group": self.breed, "status": "roi_marked"},
        )
        self.assertTrue(sample_has_derived_state(self.root, sid))
        replace_sample_data(
            self.root, self.breed, batch["batch_name"], self.video_b
        )
        self.assertFalse(sample_has_derived_state(self.root, sid))
        updated = get_primary_data_row(self.root, self.breed, "source_b")
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated["original_filename"], "source_b.mp4")
        self.assertEqual(updated["processing_status"], "raw_imported")

    def test_clear_sample_derived_state(self) -> None:
        _batch, row = create_sample_from_data(self.root, self.breed, self.video_a)
        sid = str(row["sample_id"])
        crop_path = self.root / METADATA_DIR / "crop_metadata.json"
        save_sample_crop_annotation(
            crop_path,
            sid,
            {"sample_id": sid, "group": self.breed, "status": "roi_marked"},
        )
        orientation_draft = draft_structural_orientation_path(self.root, sid)
        orientation_draft.parent.mkdir(parents=True, exist_ok=True)
        orientation_draft.write_text(
            '{"has_valid_result": true}',
            encoding="utf-8",
        )
        clear_sample_derived_state(self.root, sid)
        self.assertIsNone(get_sample_annotation(self.root, sid))
        self.assertFalse(orientation_draft.exists())
        self.assertFalse(sample_has_derived_state(self.root, sid))

    def _save_tracks(self, sample_id: str, stored_path: str) -> None:
        document = new_manual_track_document(
            sample_id=sample_id,
            source_path=stored_path,
            source_filename=Path(stored_path).name,
            raw_width=32,
            raw_height=32,
        )
        add_track(
            document,
            track_id="trk_a",
            name="Filament A",
            color="#33aa55",
            start_frame=0,
        )
        confirm_frame(document, "trk_a", 0, ((4.0, 5.0), (12.0, 10.0), (20.0, 18.0)))
        save_manual_tracks(self.root, document)

    def test_clear_keeps_manual_tracks_and_replace_archives_them(self) -> None:
        batch, row = create_sample_from_data(self.root, self.breed, self.video_a)
        sid = str(row["sample_id"])
        self._save_tracks(sid, str(row["stored_path"]))
        clear_sample_derived_state(self.root, sid)
        self.assertTrue(manual_tracks_path(self.root, sid).is_file())
        self.assertIsNotNone(load_manual_tracks(self.root, sid))
        replace_sample_data(self.root, self.breed, batch["batch_name"], self.video_b)
        self.assertFalse(manual_tracks_path(self.root, sid).is_file())
        archives = list(manual_tracks_archive_dir(self.root).glob(f"{sid}.*.json"))
        self.assertEqual(len(archives), 1)
        self.assertIsNone(load_manual_tracks(self.root, sid))

    def test_replace_blocks_when_track_archive_fails(self) -> None:
        batch, row = create_sample_from_data(self.root, self.breed, self.video_a)
        sid = str(row["sample_id"])
        stored = str(row["stored_path"])
        self._save_tracks(sid, stored)
        with patch(
            "actintrack_app.manual_track_persistence.archive_manual_tracks",
            side_effect=OSError("archive failed"),
        ):
            with self.assertRaises(ValueError):
                replace_sample_data(
                    self.root, self.breed, batch["batch_name"], self.video_b
                )
        self.assertTrue(manual_tracks_path(self.root, sid).is_file())
        self.assertEqual(
            get_primary_data_row(self.root, self.breed, batch["batch_name"])[
                "original_filename"
            ],
            "source_a.mp4",
        )
        self.assertTrue((self.root / stored).is_file())

    def test_delete_sample_and_artifacts(self) -> None:
        batch, _row = create_sample_from_data(self.root, self.breed, self.video_a)
        stats = delete_sample_and_artifacts(self.root, self.breed, batch["batch_name"])
        self.assertGreaterEqual(stats.get("samples_removed", 0), 1)
        self.assertIsNone(get_batch_by_name(self.root, self.breed, batch["batch_name"]))
        df = load_samples_csv(self.root / METADATA_DIR / DATA_FILES_CSV)
        self.assertTrue(df.empty)

    def test_delete_removes_crop_metadata(self) -> None:
        batch, row = create_sample_from_data(self.root, self.breed, self.video_a)
        sid = str(row["sample_id"])
        crop_path = self.root / METADATA_DIR / "crop_metadata.json"
        save_sample_crop_annotation(
            crop_path,
            sid,
            {"sample_id": sid, "group": self.breed, "status": "roi_marked"},
        )
        self.assertIsNotNone(get_sample_annotation(self.root, sid))

        delete_sample_and_artifacts(self.root, self.breed, batch["batch_name"])

        self.assertIsNone(get_sample_annotation(self.root, sid))
        df = load_samples_csv(self.root / METADATA_DIR / DATA_FILES_CSV)
        self.assertTrue(df.empty)

    def test_delete_leaves_draft_metric_json_on_disk(self) -> None:
        """Current purge path removes CSV/crop rows but not draft metric files."""
        batch, row = create_sample_from_data(self.root, self.breed, self.video_a)
        sid = str(row["sample_id"])
        tracking_draft = draft_tracking_path(self.root, sid)
        optical_draft = draft_optical_flow_path(self.root, sid)
        tracking_draft.parent.mkdir(parents=True, exist_ok=True)
        optical_draft.parent.mkdir(parents=True, exist_ok=True)
        tracking_draft.write_text('{"num_tracks_with_valid_steps": 1}', encoding="utf-8")
        optical_draft.write_text('{"has_valid_result": true}', encoding="utf-8")

        delete_sample_and_artifacts(self.root, self.breed, batch["batch_name"])

        self.assertTrue(tracking_draft.is_file())
        self.assertTrue(optical_draft.is_file())

    def test_create_rolls_back_on_import_failure(self) -> None:
        with patch(
            "actintrack_app.sample_service.import_files",
            side_effect=OSError("copy failed"),
        ):
            with self.assertRaises(OSError):
                create_sample_from_data(self.root, self.breed, self.video_a)
        self.assertIsNone(get_batch_by_name(self.root, self.breed, "source_a"))

    def test_create_samples_from_data_files_empty_list(self) -> None:
        results = create_samples_from_data_files(self.root, self.breed, [])
        self.assertEqual(results, [])
        df = load_samples_csv(self.root / METADATA_DIR / DATA_FILES_CSV)
        self.assertTrue(df.empty)

    def test_create_samples_from_data_files_one_per_file(self) -> None:
        results = create_samples_from_data_files(
            self.root, self.breed, [self.video_a, self.video_b]
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r.succeeded for r in results))
        df = load_samples_csv(self.root / METADATA_DIR / DATA_FILES_CSV)
        self.assertEqual(len(df), 2)
        names = sorted(str(r.batch["batch_name"]) for r in results if r.batch)
        self.assertEqual(names, ["source_a", "source_b"])

    def test_create_samples_from_data_files_uses_condition_group_id(self) -> None:
        results = create_samples_from_data_files(
            self.root, self.breed, [self.video_a]
        )
        self.assertEqual(len(results), 1)
        row = results[0].row
        assert row is not None
        self.assertEqual(str(row["group"]), self.breed)
        self.assertEqual(str(row["condition_group_id"]), self.breed)

    def test_create_samples_from_data_files_partial_failure(self) -> None:
        bad = self.root / "notes.txt"
        bad.write_text("x", encoding="utf-8")
        results = create_samples_from_data_files(
            self.root, self.breed, [self.video_a, bad, self.video_b]
        )
        self.assertEqual(len(results), 3)
        self.assertTrue(results[0].succeeded)
        self.assertFalse(results[1].succeeded)
        self.assertTrue(results[2].succeeded)
        df = load_samples_csv(self.root / METADATA_DIR / DATA_FILES_CSV)
        self.assertEqual(len(df), 2)
        summary = format_sample_import_summary(results, total_selected=3)
        self.assertIn("Imported 2 of 3 files.", summary)
        self.assertIn("notes.txt", summary)

    def test_create_samples_from_data_files_duplicate_stems(self) -> None:
        other_dir = self.root / "other"
        other_dir.mkdir()
        duplicate = other_dir / "source_a.mp4"
        shutil.copy2(self.video_b, duplicate)
        results = create_samples_from_data_files(
            self.root, self.breed, [self.video_a, duplicate]
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r.succeeded for r in results))
        names = [str(r.batch["batch_name"]) for r in results if r.batch]
        self.assertEqual(names[0], "source_a")
        self.assertEqual(names[1], "source_a_2")

    def test_single_file_import_via_coordinator(self) -> None:
        results = create_samples_from_data_files(
            self.root, self.breed, [self.video_a]
        )
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].succeeded)
        batch, row = create_sample_from_data(self.root, self.breed, self.video_b)
        self.assertEqual(batch["batch_name"], "source_b")
        self.assertEqual(row["original_filename"], "source_b.mp4")


if __name__ == "__main__":
    unittest.main()
