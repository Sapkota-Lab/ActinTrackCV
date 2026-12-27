"""Tests for the pure manual track model and per-sample storage (VO-4)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.manual_track_persistence import (
    ManualTrackDraftCorruptError,
    ManualTrackPersistenceError,
    load_manual_tracks,
    save_manual_tracks,
)
from actintrack_app.manual_tracks import (
    CONFIRM_ACCEPT_UNCHANGED,
    CONFIRM_MANUAL,
    STATUS_CONFIRMED,
    STATUS_FINISHED,
    STATUS_MISSING,
    STATUS_NOT_STARTED,
    STATUS_PENDING,
    ManualTrackError,
    accept_and_next,
    accept_unchanged,
    add_track,
    confirm_frame,
    delete_track,
    finish_track,
    frame_status,
    get_track,
    guide_points,
    mark_missing,
    new_manual_track_document,
    reference_decision,
    reopen_track,
    set_draft,
    stored_decision,
    undo,
)
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_service import (
    clear_sample_derived_state,
    create_sample_from_data,
)
from actintrack_app.sample_transfer import move_sample_to_condition_group
from actintrack_app.schema_compat import (
    draft_video_structural_orientation_path,
    manual_tracks_path,
    resolve_manual_tracks_path,
)


POINTS_A = ((10.25, 20.5), (30.0, 40.75), (50.125, 60.0))
POINTS_B = ((11.0, 21.0), (31.5, 41.25), (51.0, 61.5))
POINTS_C = ((12.0, 22.0), (32.0, 42.0))


def _document(sample_id: str = "sample_1"):
    return new_manual_track_document(
        sample_id=sample_id,
        source_path="/lab/raw/cell.avi",
        source_filename="cell.avi",
        raw_width=512,
        raw_height=256,
    )


def _started_track(document, *, start_frame: int = 2, track_id: str = "trk_a"):
    add_track(
        document,
        track_id=track_id,
        name="Filament A",
        color="#33aa55",
        start_frame=start_frame,
    )
    return get_track(document, track_id)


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


class ManualTrackModelTests(unittest.TestCase):
    def test_document_keeps_source_identity_and_raw_dimensions(self) -> None:
        document = _document()
        self.assertEqual(document.sample_id, "sample_1")
        self.assertEqual(document.source_identity.path, "/lab/raw/cell.avi")
        self.assertEqual(document.source_identity.filename, "cell.avi")
        self.assertEqual(document.raw_width, 512)
        self.assertEqual(document.raw_height, 256)

    def test_tracks_have_stable_unique_ids_names_and_colors(self) -> None:
        document = _document()
        first = _started_track(document, start_frame=0, track_id="trk_a")
        second = add_track(
            document,
            track_id="trk_b",
            name="Filament B",
            color="#112233",
            start_frame=4,
        )
        self.assertEqual(first.track_id, "trk_a")
        self.assertEqual(first.name, "Filament A")
        self.assertEqual(first.color, "#33aa55")
        self.assertEqual(second.start_frame, 4)
        with self.assertRaises(ManualTrackError):
            add_track(
                document,
                track_id="trk_a",
                name="Duplicate",
                color="#000000",
                start_frame=0,
            )

    def test_start_any_frame_inclusive_start_exclusive_finish_and_reopen(self) -> None:
        document = _document()
        track = _started_track(document, start_frame=3)
        self.assertEqual(frame_status(track, 2), STATUS_NOT_STARTED)
        self.assertEqual(frame_status(track, 3), STATUS_PENDING)
        confirm_frame(document, "trk_a", 3, POINTS_A)
        confirm_frame(document, "trk_a", 5, POINTS_B)
        with self.assertRaises(ManualTrackError) as raised:
            finish_track(document, "trk_a", 5)
        self.assertIn("later decisions", str(raised.exception))
        track = get_track(document, "trk_a")
        self.assertIsNone(track.finish_frame)
        later = stored_decision(track, 5)
        self.assertIsNotNone(later)
        assert later is not None
        self.assertEqual(later.points, POINTS_B)
        finish_track(document, "trk_a", 6)
        track = get_track(document, "trk_a")
        self.assertEqual(frame_status(track, 3), STATUS_CONFIRMED)
        self.assertEqual(frame_status(track, 4), STATUS_PENDING)
        self.assertEqual(frame_status(track, 5), STATUS_CONFIRMED)
        self.assertEqual(frame_status(track, 6), STATUS_FINISHED)
        reopen_track(document, "trk_a")
        track = get_track(document, "trk_a")
        self.assertIsNone(track.finish_frame)
        self.assertEqual(frame_status(track, 5), STATUS_CONFIRMED)

    def test_statuses_and_reference_skip_gaps(self) -> None:
        document = _document()
        track = _started_track(document, start_frame=1)
        confirm_frame(document, "trk_a", 1, POINTS_A)
        mark_missing(document, "trk_a", 2)
        track = get_track(document, "trk_a")
        self.assertEqual(frame_status(track, 0), STATUS_NOT_STARTED)
        self.assertEqual(frame_status(track, 1), STATUS_CONFIRMED)
        self.assertEqual(frame_status(track, 2), STATUS_MISSING)
        self.assertEqual(frame_status(track, 3), STATUS_PENDING)
        reference = reference_decision(track, 3)
        self.assertIsNotNone(reference)
        assert reference is not None
        self.assertEqual(reference.frame_index, 1)
        self.assertEqual(reference.points, POINTS_A)
        finish_track(document, "trk_a", 4)
        track = get_track(document, "trk_a")
        self.assertEqual(frame_status(track, 4), STATUS_FINISHED)

    def test_draft_is_separate_from_confirmed_geometry(self) -> None:
        document = _document()
        _started_track(document, start_frame=0)
        confirm_frame(document, "trk_a", 0, POINTS_A)
        set_draft(document, "trk_a", 1, POINTS_B)
        track = get_track(document, "trk_a")
        self.assertEqual(frame_status(track, 1), STATUS_PENDING)
        self.assertIsNone(stored_decision(track, 1))
        self.assertEqual(document.drafts["trk_a"].points, POINTS_B)
        confirmed = stored_decision(track, 0)
        assert confirmed is not None
        self.assertEqual(confirmed.points, POINTS_A)
        confirm_frame(document, "trk_a", 1)
        self.assertNotIn("trk_a", document.drafts)
        track = get_track(document, "trk_a")
        decision = stored_decision(track, 1)
        assert decision is not None
        self.assertEqual(decision.points, POINTS_B)
        self.assertEqual(decision.confirmation_method, CONFIRM_MANUAL)

    def test_accept_unchanged_copies_independent_geometry(self) -> None:
        document = _document()
        _started_track(document, start_frame=0)
        source_points = [list(point) for point in POINTS_A]
        confirm_frame(document, "trk_a", 0, source_points)
        accepted = accept_unchanged(document, "trk_a", 1)
        self.assertEqual(accepted.status, STATUS_CONFIRMED)
        self.assertEqual(accepted.points, POINTS_A)
        self.assertEqual(accepted.source_frame, 0)
        self.assertEqual(accepted.confirmation_method, CONFIRM_ACCEPT_UNCHANGED)
        source_points[0][0] = 999.0
        confirm_frame(document, "trk_a", 0, POINTS_C)
        track = get_track(document, "trk_a")
        later = stored_decision(track, 1)
        earlier = stored_decision(track, 0)
        assert later is not None
        assert earlier is not None
        self.assertEqual(later.points, POINTS_A)
        self.assertEqual(earlier.points, POINTS_C)
        self.assertEqual(later.source_frame, 0)

    def test_accept_and_next_only_eligible_pending_and_undoes_as_unit(self) -> None:
        document = _document()
        _started_track(document, start_frame=0)
        confirm_frame(document, "trk_a", 0, POINTS_A)
        confirm_frame(document, "trk_a", 2, POINTS_B)
        mark_missing(document, "trk_a", 3)
        nxt = accept_and_next(document, 1)
        self.assertEqual(nxt, 2)
        track = get_track(document, "trk_a")
        accepted = stored_decision(track, 1)
        preserved = stored_decision(track, 2)
        missing = stored_decision(track, 3)
        assert accepted is not None
        assert preserved is not None
        assert missing is not None
        self.assertEqual(accepted.confirmation_method, CONFIRM_ACCEPT_UNCHANGED)
        self.assertEqual(preserved.points, POINTS_B)
        self.assertEqual(missing.status, STATUS_MISSING)
        with self.assertRaises(ManualTrackError):
            accept_and_next(document, 2)
        with self.assertRaises(ManualTrackError):
            accept_and_next(document, 3)
        self.assertEqual(frame_status(track, 4), STATUS_PENDING)
        finish_track(document, "trk_a", 5)
        with self.assertRaises(ManualTrackError):
            accept_and_next(document, 5)
        undo(document)  # finish
        undo(document)  # accept_and_next
        track = get_track(document, "trk_a")
        self.assertIsNone(stored_decision(track, 1))
        self.assertEqual(frame_status(track, 1), STATUS_PENDING)
        self.assertEqual(stored_decision(track, 2).points, POINTS_B)

    def test_accept_and_next_rejects_unfinished_edits_and_no_guide(self) -> None:
        document = _document()
        _started_track(document, start_frame=0)
        with self.assertRaises(ManualTrackError):
            accept_and_next(document, 0)
        confirm_frame(document, "trk_a", 0, POINTS_A)
        set_draft(document, "trk_a", 1, POINTS_B)
        with self.assertRaises(ManualTrackError):
            accept_and_next(document, 1)
        track = get_track(document, "trk_a")
        self.assertIsNone(stored_decision(track, 1))
        self.assertEqual(document.drafts["trk_a"].points, POINTS_B)

    def test_editing_earlier_does_not_change_later_confirmed_geometry(self) -> None:
        document = _document()
        _started_track(document, start_frame=0)
        confirm_frame(document, "trk_a", 0, POINTS_A)
        accept_unchanged(document, "trk_a", 2)
        confirm_frame(document, "trk_a", 0, POINTS_C)
        track = get_track(document, "trk_a")
        later = stored_decision(track, 2)
        assert later is not None
        self.assertEqual(later.points, POINTS_A)
        self.assertEqual(guide_points(track, 3), POINTS_A)
        self.assertEqual(reference_decision(track, 3).frame_index, 2)

    def test_unsafe_ids_are_rejected(self) -> None:
        with self.assertRaises(ManualTrackError):
            _document("../escape")
        document = _document()
        with self.assertRaises(ManualTrackError):
            add_track(
                document,
                track_id="a/b",
                name="Bad",
                color="#ffffff",
                start_frame=0,
            )


class ManualTrackPersistenceTests(unittest.TestCase):
    def test_path_is_sample_scoped_and_independent_of_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = manual_tracks_path(root, "sample_1")
            self.assertEqual(
                path,
                root.resolve() / "metadata" / "manual_tracks" / "sample_1.json",
            )
            self.assertNotEqual(
                path,
                draft_video_structural_orientation_path(root, "sample_1"),
            )
            self.assertIsNone(resolve_manual_tracks_path(root, "sample_1"))

    def test_roundtrip_preserves_points_drafts_and_later_decisions(self) -> None:
        document = _document()
        _started_track(document, start_frame=2)
        confirm_frame(document, "trk_a", 2, POINTS_A)
        confirm_frame(document, "trk_a", 4, POINTS_B)
        finish_track(document, "trk_a", 5)
        set_draft(document, "trk_a", 3, POINTS_C)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result_path = draft_video_structural_orientation_path(root, "sample_1")
            result_path.parent.mkdir(parents=True)
            result_path.write_text('{"kind": "video_structural_orientation"}', encoding="utf-8")
            save_manual_tracks(root, document)
            self.assertEqual(
                result_path.read_text(encoding="utf-8"),
                '{"kind": "video_structural_orientation"}',
            )
            loaded = load_manual_tracks(root, "sample_1")
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.source_identity.filename, "cell.avi")
        self.assertEqual(loaded.raw_width, 512)
        self.assertEqual(loaded.raw_height, 256)
        track = get_track(loaded, "trk_a")
        self.assertEqual(track.start_frame, 2)
        self.assertEqual(track.finish_frame, 5)
        later = stored_decision(track, 4)
        assert later is not None
        self.assertEqual(later.points, POINTS_B)
        self.assertEqual(later.points[0][0], 11.0)
        self.assertEqual(loaded.drafts["trk_a"].points, POINTS_C)
        self.assertEqual(frame_status(track, 4), STATUS_CONFIRMED)
        self.assertEqual(frame_status(track, 5), STATUS_FINISHED)

    def test_missing_file_is_distinct_from_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(load_manual_tracks(root, "sample_1"))
            path = manual_tracks_path(root, "sample_1")
            path.parent.mkdir(parents=True)
            path.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(ManualTrackDraftCorruptError):
                load_manual_tracks(root, "sample_1")

    def test_failed_replacement_preserves_previous_good_data(self) -> None:
        first = _document()
        _started_track(first, start_frame=0)
        confirm_frame(first, "trk_a", 0, POINTS_A)
        second = _document()
        _started_track(second, start_frame=0)
        confirm_frame(second, "trk_a", 0, POINTS_B)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_manual_tracks(root, first)
            original = path.read_text(encoding="utf-8")
            with mock.patch(
                "actintrack_app.manual_track_persistence.os.replace",
                side_effect=OSError("replace failed"),
            ):
                with self.assertRaises(OSError):
                    save_manual_tracks(root, second)
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            leftovers = [item for item in path.parent.iterdir() if item.name != path.name]
            self.assertEqual(leftovers, [])
            loaded = load_manual_tracks(root, "sample_1")
            assert loaded is not None
            decision = stored_decision(get_track(loaded, "trk_a"), 0)
            assert decision is not None
            self.assertEqual(decision.points, POINTS_A)

    def test_unsafe_sample_ids_are_rejected(self) -> None:
        document = _document()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_id in ("../escape", "foo/bar", "..", "a\\b"):
                with self.assertRaises(ManualTrackPersistenceError):
                    load_manual_tracks(root, bad_id)
                bad = _document()
                bad.sample_id = bad_id
                with self.assertRaises(ManualTrackPersistenceError):
                    save_manual_tracks(root, bad)
            save_manual_tracks(root, document)
            payload = json.loads(manual_tracks_path(root, "sample_1").read_text(encoding="utf-8"))
            payload["sample_id"] = "other"
            manual_tracks_path(root, "sample_1").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ManualTrackDraftCorruptError):
                load_manual_tracks(root, "sample_1")

    def test_same_sample_move_keeps_tracks_loadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_project_structure(root)
            group_a = create_condition_group(root, "Control")
            group_b = create_condition_group(root, "Treatment")
            video = root / "move_me.mp4"
            _write_test_video(video)
            _batch, row = create_sample_from_data(root, group_a.id, video)
            row = row if isinstance(row, dict) else dict(row)
            sample_id = str(row["sample_id"])
            document = new_manual_track_document(
                sample_id=sample_id,
                source_path=str(row.get("stored_path", video)),
                source_filename="move_me.mp4",
                raw_width=32,
                raw_height=32,
            )
            move_points = ((4.0, 5.0), (12.0, 10.0), (20.0, 18.0))
            _started_track(document, start_frame=0)
            confirm_frame(document, "trk_a", 0, move_points)
            save_manual_tracks(root, document)
            result = move_sample_to_condition_group(root, sample_id, group_b.id)
            self.assertTrue(result.moved)
            self.assertEqual(result.sample_id, sample_id)
            loaded = load_manual_tracks(root, sample_id)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            decision = stored_decision(get_track(loaded, "trk_a"), 0)
            assert decision is not None
            self.assertEqual(decision.points, move_points)
            clear_sample_derived_state(root, sample_id)
            kept = load_manual_tracks(root, sample_id)
            self.assertIsNotNone(kept)
            assert kept is not None
            kept_decision = stored_decision(get_track(kept, "trk_a"), 0)
            assert kept_decision is not None
            self.assertEqual(kept_decision.points, move_points)
            self.assertTrue(manual_tracks_path(root, sample_id).is_file())

    def test_finish_rejects_later_draft_without_discarding_it(self) -> None:
        document = _document()
        _started_track(document, start_frame=0)
        confirm_frame(document, "trk_a", 0, POINTS_A)
        set_draft(document, "trk_a", 2, POINTS_C)
        with self.assertRaises(ManualTrackError) as raised:
            finish_track(document, "trk_a", 2)
        self.assertIn("unfinished draft", str(raised.exception))
        self.assertEqual(document.drafts["trk_a"].points, POINTS_C)
        self.assertIsNone(get_track(document, "trk_a").finish_frame)

    def test_accept_and_next_accepts_all_eligible_tracks_as_one_undo(self) -> None:
        document = _document()
        _started_track(document, start_frame=0, track_id="trk_a")
        add_track(
            document,
            track_id="trk_b",
            name="Filament B",
            color="#112233",
            start_frame=0,
        )
        add_track(
            document,
            track_id="trk_c",
            name="Filament C",
            color="#445566",
            start_frame=0,
        )
        confirm_frame(document, "trk_a", 0, POINTS_A)
        confirm_frame(document, "trk_b", 0, POINTS_B)
        confirm_frame(document, "trk_c", 0, POINTS_C)
        mark_missing(document, "trk_c", 1)
        nxt = accept_and_next(document, 1)
        self.assertEqual(nxt, 2)
        self.assertEqual(stored_decision(get_track(document, "trk_a"), 1).points, POINTS_A)
        self.assertEqual(stored_decision(get_track(document, "trk_b"), 1).points, POINTS_B)
        self.assertEqual(stored_decision(get_track(document, "trk_c"), 1).status, STATUS_MISSING)
        undo(document)
        self.assertIsNone(stored_decision(get_track(document, "trk_a"), 1))
        self.assertIsNone(stored_decision(get_track(document, "trk_b"), 1))
        self.assertEqual(stored_decision(get_track(document, "trk_c"), 1).status, STATUS_MISSING)

    def test_pending_before_first_confirmation_still_requires_guide_to_accept(self) -> None:
        document = _document()
        track = _started_track(document, start_frame=0)
        self.assertEqual(frame_status(track, 0), STATUS_PENDING)
        with self.assertRaises(ManualTrackError):
            accept_and_next(document, 0)

    def test_confirm_and_load_reject_out_of_bounds_and_duplicate_geometry(self) -> None:
        document = _document()
        _started_track(document, start_frame=0)
        with self.assertRaises(ManualTrackError):
            confirm_frame(document, "trk_a", 0, ((1.0, 1.0), (1.0, 1.0)))
        with self.assertRaises(ManualTrackError):
            confirm_frame(document, "trk_a", 0, ((0.0, 0.0), (800.0, 0.0)))
        confirm_frame(document, "trk_a", 0, POINTS_A)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_manual_tracks(root, document)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["tracks"][0]["frames"][0]["points"] = [[1.0, 1.0], [1.0, 1.0]]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ManualTrackDraftCorruptError):
                load_manual_tracks(root, "sample_1")
            payload["tracks"][0]["frames"][0]["points"] = [[0.0, 0.0], [900.0, 0.0]]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ManualTrackDraftCorruptError):
                load_manual_tracks(root, "sample_1")

    def test_delete_track_removes_all_frames_as_one_undo(self) -> None:
        document = _document()
        _started_track(document, start_frame=0, track_id="trk_a")
        add_track(
            document,
            track_id="trk_b",
            name="Filament B",
            color="#112233",
            start_frame=0,
        )
        confirm_frame(document, "trk_a", 0, POINTS_A)
        confirm_frame(document, "trk_a", 1, POINTS_B)
        confirm_frame(document, "trk_b", 0, POINTS_C)
        deleted = delete_track(document, "trk_a")
        self.assertEqual(deleted.track_id, "trk_a")
        self.assertEqual([track.track_id for track in document.tracks], ["trk_b"])
        self.assertEqual(stored_decision(get_track(document, "trk_b"), 0).points, POINTS_C)
        undo(document)
        restored = get_track(document, "trk_a")
        self.assertEqual(stored_decision(restored, 0).points, POINTS_A)
        self.assertEqual(stored_decision(restored, 1).points, POINTS_B)
        self.assertEqual([track.track_id for track in document.tracks], ["trk_a", "trk_b"])
        set_draft(document, "trk_b", 1, POINTS_C)
        with self.assertRaises(ManualTrackError):
            delete_track(document, "trk_b")
        self.assertEqual(len(document.tracks), 2)
