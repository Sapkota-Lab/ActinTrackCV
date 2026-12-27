"""VO-6A: pure manual measurements and aggregation."""

from __future__ import annotations

import math
import unittest

import numpy as np

from actintrack_app.manual_filament_geometry import measure_manual_filament_orientation
from actintrack_app.manual_measurements import (
    REASON_FINISHED,
    REASON_MISSING,
    REASON_NO_VALID_SAMPLES,
    REASON_NOT_STARTED,
    REASON_PENDING,
    ManualFilamentFrameResult,
    ManualLocalMeasurement,
    measure_manual_video,
    summarize_manual_measurements,
)
from actintrack_app.manual_tracks import (
    STATUS_CONFIRMED,
    STATUS_FINISHED,
    STATUS_MISSING,
    STATUS_NOT_STARTED,
    STATUS_PENDING,
    add_track,
    confirm_frame,
    finish_track,
    mark_missing,
    new_manual_track_document,
    set_draft,
)


NUCLEUS = (0.0, 5.0)
PATH_A = ((0.0, 0.0), (13.0, 0.0))
PATH_B = ((20.0, 0.0), (20.0, 13.0))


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


def _document():
    document = new_manual_track_document(
        sample_id="sample_1",
        source_path="/lab/raw/cell.avi",
        source_filename="cell.avi",
        raw_width=32,
        raw_height=32,
    )
    add_track(document, track_id="A", name="A", color="#4fc3f7", start_frame=0)
    add_track(document, track_id="B", name="B", color="#81c784", start_frame=0)
    return document


class ManualMeasurementAggregationTests(unittest.TestCase):
    def test_reference_hierarchy_is_10_37_5_50(self) -> None:
        frames = (
            _filament_frame("A", 0, (10, 10, 10, 10, 10)),
            _filament_frame("B", 0, (80,)),
            _filament_frame("A", 1, (30,)),
        )
        frame_summaries, track_summaries, video = summarize_manual_measurements(
            frames,
            track_ids=("A", "B"),
            frame_indices=(0, 1),
        )
        self.assertEqual(frame_summaries[0].pooled_median_deg, 10.0)
        self.assertEqual(frame_summaries[0].equal_filament_median_deg, 45.0)
        self.assertEqual(frame_summaries[0].contributing_track_ids, ("A", "B"))
        self.assertEqual(frame_summaries[1].pooled_median_deg, 30.0)
        self.assertEqual(frame_summaries[1].equal_filament_median_deg, 30.0)
        self.assertEqual(frame_summaries[1].contributing_track_ids, ("A",))
        self.assertEqual(track_summaries[0].equal_frame_median_deg, 20.0)
        self.assertEqual(track_summaries[1].equal_frame_median_deg, 80.0)
        self.assertEqual(video.pooled_median_deg, 10.0)
        self.assertEqual(video.equal_filament_hierarchy_median_deg, 37.5)
        self.assertEqual(video.equal_frame_hierarchy_median_deg, 50.0)
        self.assertEqual(video.accepted_local_count, 7)

    def test_filter_runs_before_medians_and_empty_is_none(self) -> None:
        frames = (
            _filament_frame("A", 0, (10, 10, 10, 10, 10)),
            _filament_frame("B", 0, (80,)),
            _filament_frame("A", 1, (30,)),
        )
        _frames, _tracks, filtered = summarize_manual_measurements(
            frames,
            track_ids=("A",),
            frame_indices=(0,),
        )
        self.assertEqual(filtered.pooled_median_deg, 10.0)
        self.assertEqual(filtered.equal_filament_hierarchy_median_deg, 10.0)
        self.assertEqual(filtered.equal_frame_hierarchy_median_deg, 10.0)
        _frames, _tracks, empty = summarize_manual_measurements(
            (),
            track_ids=("A", "B"),
            frame_indices=(0, 1),
        )
        self.assertIsNone(empty.pooled_median_deg)
        self.assertIsNone(empty.equal_filament_hierarchy_median_deg)
        self.assertIsNone(empty.equal_frame_hierarchy_median_deg)
        self.assertNotEqual(empty.pooled_median_deg, 0.0)

    def test_one_sample_and_zero_are_kept(self) -> None:
        frames = (_filament_frame("A", 0, (0.0,)),)
        _frames, _tracks, video = summarize_manual_measurements(
            frames,
            track_ids=("A",),
            frame_indices=(0,),
        )
        self.assertEqual(video.pooled_median_deg, 0.0)
        self.assertEqual(video.accepted_local_count, 1)

    def test_duplicate_track_ids_do_not_double_count(self) -> None:
        frames = (
            _filament_frame("A", 0, (10, 10, 10, 10, 10)),
            _filament_frame("B", 0, (80,)),
        )
        _frames, _tracks, video = summarize_manual_measurements(
            frames,
            track_ids=("A", "A", "B"),
            frame_indices=(0,),
        )
        self.assertEqual(video.accepted_local_count, 6)
        self.assertEqual(video.pooled_median_deg, 10.0)

    def test_duplicate_track_frame_records_are_rejected(self) -> None:
        frames = (
            _filament_frame("A", 0, (10,)),
            _filament_frame("A", 0, (80,)),
        )
        with self.assertRaises(ValueError):
            summarize_manual_measurements(
                frames,
                track_ids=("A",),
                frame_indices=(0,),
            )

    def test_repeated_frame_indices_are_rejected(self) -> None:
        frames = (_filament_frame("A", 0, (10,)),)
        with self.assertRaises(ValueError):
            summarize_manual_measurements(
                frames,
                track_ids=("A",),
                frame_indices=(0, 0),
            )


class ManualMeasurementIntegrationTests(unittest.TestCase):
    def test_confirmed_geometry_matches_vo3_and_keeps_locals(self) -> None:
        document = _document()
        confirm_frame(document, "A", 0, PATH_A)
        expected = measure_manual_filament_orientation(
            PATH_A,
            image_shape=(32, 32),
            nucleus_xy_px=NUCLEUS,
            spacing_px=5.0,
        )
        result = measure_manual_video(
            document,
            source_frame_count=2,
            nucleus_xy_raw=NUCLEUS,
            spacing_px=5.0,
        )
        measured = [item for item in result.filament_frames if item.track_id == "A"]
        self.assertEqual(len(measured), 1)
        self.assertEqual(len(measured[0].locals), expected.sample_count)
        self.assertEqual(
            [sample.angle_relative_nucleus_deg for sample in measured[0].locals],
            [sample.angle_relative_nucleus_deg for sample in expected.samples],
        )
        self.assertEqual(
            measured[0].median_angle_relative_nucleus_deg,
            expected.median_angle_relative_nucleus_deg,
        )
        pending = [
            row
            for row in result.coverage
            if row.track_id == "A" and row.frame_index == 1
        ]
        self.assertEqual(pending[0].status, STATUS_PENDING)
        self.assertEqual(pending[0].reason, REASON_PENDING)

    def test_draft_replacement_is_not_measured(self) -> None:
        document = _document()
        confirm_frame(document, "A", 0, PATH_A)
        set_draft(document, "A", 0, PATH_B)
        result = measure_manual_video(
            document,
            source_frame_count=1,
            nucleus_xy_raw=NUCLEUS,
            spacing_px=5.0,
            track_ids=("A",),
        )
        expected = measure_manual_filament_orientation(
            PATH_A,
            image_shape=(32, 32),
            nucleus_xy_px=NUCLEUS,
            spacing_px=5.0,
        )
        self.assertEqual(
            result.filament_frames[0].median_angle_relative_nucleus_deg,
            expected.median_angle_relative_nucleus_deg,
        )

    def test_mask_missing_pending_and_spacing_um(self) -> None:
        document = _document()
        confirm_frame(document, "A", 0, PATH_A)
        confirm_frame(document, "B", 0, PATH_B)
        mark_missing(document, "B", 1)
        mask = np.zeros((32, 32), dtype=bool)
        masked = measure_manual_video(
            document,
            source_frame_count=2,
            nucleus_xy_raw=NUCLEUS,
            spacing_um=1.325,
            microns_per_pixel=0.265,
            valid_mask=mask,
            track_ids=("A", "B"),
            frame_start=0,
            frame_end=1,
        )
        self.assertTrue(masked.filament_frames)
        self.assertTrue(
            all(not sample.included for item in masked.filament_frames for sample in item.locals)
        )
        self.assertIsNone(masked.video.pooled_median_deg)
        self.assertEqual(masked.filament_frames[0].exclusion_reason, REASON_NO_VALID_SAMPLES)
        missing = [
            row
            for row in masked.coverage
            if row.track_id == "B" and row.frame_index == 1
        ]
        self.assertEqual(missing[0].status, STATUS_MISSING)
        self.assertEqual(missing[0].reason, REASON_MISSING)
        self.assertAlmostEqual(masked.spacing_px, 5.0)

    def test_measure_filter_changes_video_summaries(self) -> None:
        document = _document()
        confirm_frame(document, "A", 0, PATH_A)
        confirm_frame(document, "B", 0, PATH_B)
        confirm_frame(document, "A", 1, PATH_A)
        mark_missing(document, "B", 1)
        full = measure_manual_video(
            document,
            source_frame_count=2,
            nucleus_xy_raw=NUCLEUS,
            spacing_px=5.0,
        )
        filtered = measure_manual_video(
            document,
            source_frame_count=2,
            nucleus_xy_raw=NUCLEUS,
            spacing_px=5.0,
            track_ids=("A",),
            frame_start=1,
            frame_end=1,
        )
        expected_a = measure_manual_filament_orientation(
            PATH_A,
            image_shape=(32, 32),
            nucleus_xy_px=NUCLEUS,
            spacing_px=5.0,
        )
        self.assertNotEqual(
            full.video.pooled_median_deg,
            filtered.video.pooled_median_deg,
        )
        self.assertEqual(
            filtered.video.pooled_median_deg,
            expected_a.median_angle_relative_nucleus_deg,
        )
        self.assertEqual(filtered.selected_track_ids, ("A",))
        self.assertEqual(filtered.frame_start, 1)
        self.assertEqual(filtered.frame_end, 1)
        self.assertTrue(all(item.track_id == "A" for item in filtered.filament_frames))
        self.assertTrue(all(item.frame_index == 1 for item in filtered.filament_frames))
        self.assertEqual(len(filtered.filament_frames), 1)
        self.assertTrue(math.isfinite(filtered.video.pooled_median_deg or math.nan))

    def test_finished_and_not_started_are_coverage_only(self) -> None:
        document = _document()
        add_track(document, track_id="C", name="C", color="#ffb74d", start_frame=1)
        confirm_frame(document, "A", 0, PATH_A)
        finish_track(document, "A", 1)
        result = measure_manual_video(
            document,
            source_frame_count=2,
            nucleus_xy_raw=NUCLEUS,
            spacing_px=5.0,
            track_ids=("A", "C"),
        )
        finished = [
            row for row in result.coverage if row.track_id == "A" and row.frame_index == 1
        ]
        not_started = [
            row for row in result.coverage if row.track_id == "C" and row.frame_index == 0
        ]
        self.assertEqual(finished[0].status, STATUS_FINISHED)
        self.assertEqual(finished[0].reason, REASON_FINISHED)
        self.assertEqual(not_started[0].status, STATUS_NOT_STARTED)
        self.assertEqual(not_started[0].reason, REASON_NOT_STARTED)
        self.assertEqual(
            [(item.track_id, item.frame_index) for item in result.filament_frames],
            [("A", 0)],
        )
