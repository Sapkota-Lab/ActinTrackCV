"""Tests for local video structural orientation draft persistence (VO-2A)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.preview_workflow import (
    DECODE_STATUS_COMPLETE,
    DECODE_STATUS_TRUNCATED,
    DECODE_STATUS_UNKNOWN_COVERAGE,
)
from actintrack_app.schema_compat import (
    draft_structural_orientation_path,
    draft_video_structural_orientation_path,
    resolve_draft_video_structural_orientation_path,
)
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary
from actintrack_app.structural_orientation import (
    ALGORITHM_NAME,
    ALGORITHM_VERSION,
    StructuralOrientationSettings,
)
from actintrack_app.video_structural_orientation import (
    DECODE_STATUS_PROVIDED_FRAMES,
    IndexedCroppedFrame,
    compute_video_structural_orientation,
)
from actintrack_app.video_structural_orientation_persistence import (
    SNAPSHOT_KIND,
    SNAPSHOT_SCHEMA_VERSION,
    VideoStructuralOrientationDraftCorruptError,
    VideoStructuralOrientationPersistenceError,
    VideoStructuralOrientationRunInputs,
    VideoStructuralOrientationSourceIdentity,
    load_video_structural_orientation_snapshot,
    save_video_structural_orientation_snapshot,
)


def _cable_frame(
    angle_deg: float,
    *,
    shape: tuple[int, int] = (128, 128),
) -> np.ndarray:
    rng = np.random.default_rng(707 + int(angle_deg * 10) + shape[0] + shape[1])
    frame = rng.normal(10.0, 3.0, shape).clip(0, 255).astype(np.uint8)
    height, width = shape
    center = np.array([width * 0.69, height * 0.50], dtype=np.float64)
    direction = np.array(
        [np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))]
    )
    p0 = tuple(np.round(center - direction * 25).astype(int))
    p1 = tuple(np.round(center + direction * 25).astype(int))
    cv2.line(frame, p0, p1, 220, 3, cv2.LINE_AA)
    return cv2.GaussianBlur(frame, (3, 3), 0)


def _settings() -> StructuralOrientationSettings:
    return StructuralOrientationSettings(
        threshold_percentile=70.0,
        tensor_window_size_px=15,
        sample_spacing_px=4,
        minimum_coherence=0.2,
    )


def _run_inputs(
    *,
    crop: RectROI | None = None,
    nucleus: tuple[float, float] | None = (20.0, 64.0),
    valid_mask: np.ndarray | None = None,
    cell_region: CellRegion | None = None,
    cutoff: CutoffBoundary | None = None,
    settings: StructuralOrientationSettings | None = None,
    source_path: str = "/tmp/sample.avi",
) -> VideoStructuralOrientationRunInputs:
    crop = crop or RectROI(0, 0, 128, 128)
    return VideoStructuralOrientationRunInputs(
        source_identity=VideoStructuralOrientationSourceIdentity(
            path=source_path,
            filename=Path(source_path).name,
        ),
        orientation=OrientationState(mirror_y_axis=True),
        effective_oriented_crop=crop,
        nucleus_xy_px=nucleus,
        cell_region=cell_region,
        cutoff_boundary=cutoff,
        valid_mask=valid_mask,
        settings=settings or _settings(),
        algorithm=ALGORITHM_NAME,
        algorithm_version=ALGORITHM_VERSION,
    )


def _assert_result_equal(test: unittest.TestCase, actual, expected) -> None:
    test.assertEqual(actual.sample_id, expected.sample_id)
    test.assertEqual(actual.reported_frame_count, expected.reported_frame_count)
    test.assertEqual(actual.decoded_frame_count, expected.decoded_frame_count)
    test.assertEqual(
        actual.scientifically_valid_frame_count,
        expected.scientifically_valid_frame_count,
    )
    test.assertEqual(actual.terminal_decoding_status, expected.terminal_decoding_status)
    test.assertEqual(actual.terminal_decoding_reason, expected.terminal_decoding_reason)
    test.assertEqual(actual.failure_reason, expected.failure_reason)
    test.assertEqual(len(actual.frame_outcomes), len(expected.frame_outcomes))
    for left, right in zip(actual.frame_outcomes, expected.frame_outcomes):
        test.assertEqual(left.frame_index, right.frame_index)
        test.assertEqual(left.method_eligible, right.method_eligible)
        test.assertEqual(left.decoded, right.decoded)
        test.assertEqual(left.scientifically_valid, right.scientifically_valid)
        test.assertEqual(left.failure_reason, right.failure_reason)
        test.assertEqual(left.exclusion_reason, right.exclusion_reason)
        if left.result is None or right.result is None:
            test.assertIsNone(left.result)
            test.assertIsNone(right.result)
            continue
        test.assertEqual(left.result.has_valid_result, right.result.has_valid_result)
        test.assertEqual(left.result.failure_reason, right.result.failure_reason)
        test.assertEqual(left.result.sample_id, right.result.sample_id)
        test.assertEqual(
            left.result.reference_frame_index,
            right.result.reference_frame_index,
        )
        test.assertEqual(
            left.result.nucleus_reference_xy_px,
            right.result.nucleus_reference_xy_px,
        )
        test.assertEqual(left.result.settings, right.result.settings)
        test.assertEqual(len(left.result.measurements), len(right.result.measurements))
        for meas_left, meas_right in zip(
            left.result.measurements,
            right.result.measurements,
        ):
            test.assertEqual(meas_left.x_px, meas_right.x_px)
            test.assertEqual(meas_left.y_px, meas_right.y_px)
            test.assertEqual(
                meas_left.angle_relative_nucleus_deg,
                meas_right.angle_relative_nucleus_deg,
            )
            test.assertEqual(
                meas_left.local_orientation_deg,
                meas_right.local_orientation_deg,
            )
            test.assertEqual(meas_left.coherence, meas_right.coherence)
        test.assertEqual(
            left.result.mean_angle_relative_nucleus_deg,
            right.result.mean_angle_relative_nucleus_deg,
        )
        test.assertEqual(
            left.result.median_angle_relative_nucleus_deg,
            right.result.median_angle_relative_nucleus_deg,
        )
        test.assertEqual(
            left.result.std_angle_relative_nucleus_deg,
            right.result.std_angle_relative_nucleus_deg,
        )
        test.assertEqual(left.result.mean_coherence, right.result.mean_coherence)
        test.assertEqual(left.result.valid_pixel_count, right.result.valid_pixel_count)
        test.assertEqual(
            left.result.foreground_pixel_count,
            right.result.foreground_pixel_count,
        )
        test.assertEqual(
            left.result.analysis_timestamp_utc,
            right.result.analysis_timestamp_utc,
        )
        test.assertEqual(left.result.analysis_run_id, right.result.analysis_run_id)


class VideoStructuralOrientationPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings()
        self.nucleus = (20.0, 64.0)
        self.valid = _cable_frame(45.0)
        self.invalid = np.zeros((128, 128), dtype=np.uint8)

    def test_draft_path_is_video_only_and_sample_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = draft_video_structural_orientation_path(root, "sample_1")
            self.assertEqual(
                path,
                root.resolve()
                / "metadata"
                / "draft_video_structural_orientation"
                / "sample_1.json",
            )
            self.assertNotEqual(
                path,
                draft_structural_orientation_path(root, "sample_1"),
            )
            self.assertIsNone(
                resolve_draft_video_structural_orientation_path(root, "sample_1")
            )

    def test_missing_draft_is_distinct_from_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(
                load_video_structural_orientation_snapshot(root, "sample_1")
            )
            path = draft_video_structural_orientation_path(root, "sample_1")
            path.parent.mkdir(parents=True)
            path.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(VideoStructuralOrientationDraftCorruptError):
                load_video_structural_orientation_snapshot(root, "sample_1")

    def test_real_vo1_roundtrip_preserves_invalid_frames_and_precision(self) -> None:
        video = compute_video_structural_orientation(
            [(0, self.valid), (1, self.invalid), (2, self.valid)],
            sample_id="sample_1",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        self.assertTrue(video.frame_outcomes[0].scientifically_valid)
        self.assertFalse(video.frame_outcomes[1].scientifically_valid)
        self.assertGreater(len(video.frame_outcomes[0].result.measurements), 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                video,
                run_id="run-vo2a-1",
                run_inputs=_run_inputs(),
            )
            loaded = load_video_structural_orientation_snapshot(root, "sample_1")
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.schema_version, SNAPSHOT_SCHEMA_VERSION)
        self.assertEqual(loaded.sample_id, "sample_1")
        self.assertEqual(loaded.run_id, "run-vo2a-1")
        _assert_result_equal(self, loaded.result, video)
        payload_measurements = video.frame_outcomes[0].result.measurements
        loaded_measurements = loaded.result.frame_outcomes[0].result.measurements
        self.assertEqual(
            [item.coherence for item in loaded_measurements],
            [item.coherence for item in payload_measurements],
        )

    def test_sparse_indices_and_partial_unknown_decode_are_preserved(self) -> None:
        sparse = compute_video_structural_orientation(
            [
                IndexedCroppedFrame(frame_index=4, frame=self.invalid),
                IndexedCroppedFrame(frame_index=9, frame=self.valid),
            ],
            sample_id="gaps",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            reported_frame_count=None,
            decoded_frame_count=2,
            terminal_decoding_status=DECODE_STATUS_UNKNOWN_COVERAGE,
            terminal_decoding_reason=(
                "Reported frame count is unknown; coverage cannot be confirmed."
            ),
        )
        partial = compute_video_structural_orientation(
            [(0, self.valid)],
            sample_id="partial",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            reported_frame_count=4,
            decoded_frame_count=1,
            terminal_decoding_status=DECODE_STATUS_TRUNCATED,
            terminal_decoding_reason=(
                "Decoded fewer frames than the reported frame count."
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_video_structural_orientation_snapshot(
                root,
                "gaps",
                sparse,
                run_id="run-gaps",
                run_inputs=_run_inputs(),
            )
            save_video_structural_orientation_snapshot(
                root,
                "partial",
                partial,
                run_id="run-partial",
                run_inputs=_run_inputs(),
            )
            loaded_sparse = load_video_structural_orientation_snapshot(root, "gaps")
            loaded_partial = load_video_structural_orientation_snapshot(root, "partial")
        assert loaded_sparse is not None
        assert loaded_partial is not None
        self.assertEqual(
            [item.frame_index for item in loaded_sparse.result.frame_outcomes],
            [4, 9],
        )
        self.assertIsNone(loaded_sparse.result.reported_frame_count)
        self.assertEqual(
            loaded_sparse.result.terminal_decoding_status,
            DECODE_STATUS_UNKNOWN_COVERAGE,
        )
        _assert_result_equal(self, loaded_sparse.result, sparse)
        self.assertEqual(loaded_partial.result.reported_frame_count, 4)
        self.assertEqual(
            loaded_partial.result.terminal_decoding_status,
            DECODE_STATUS_TRUNCATED,
        )
        _assert_result_equal(self, loaded_partial.result, partial)

    def test_run_inputs_roundtrip_including_mask_region_and_cutoff(self) -> None:
        crop = RectROI(4, 6, 128, 128)
        region = CellRegion.from_rect(RectROI(4, 6, 128, 128), source="manual")
        cutoff = CutoffBoundary(y=80.0, source="manual")
        mask = np.ones((128, 128), dtype=bool)
        mask[75:, :] = False
        video = compute_video_structural_orientation(
            [(0, self.valid)],
            sample_id="sample_mask",
            nucleus_xy_px=self.nucleus,
            valid_mask=mask,
            settings=self.settings,
        )
        inputs = _run_inputs(
            crop=crop,
            valid_mask=mask,
            cell_region=region,
            cutoff=cutoff,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_video_structural_orientation_snapshot(
                root,
                "sample_mask",
                video,
                run_id="run-mask",
                run_inputs=inputs,
            )
            loaded = load_video_structural_orientation_snapshot(root, "sample_mask")
        assert loaded is not None
        self.assertEqual(loaded.run_inputs.source_identity.path, "/tmp/sample.avi")
        self.assertEqual(loaded.run_inputs.source_identity.filename, "sample.avi")
        self.assertTrue(loaded.run_inputs.orientation.mirror_y_axis)
        self.assertEqual(loaded.run_inputs.effective_oriented_crop, crop)
        self.assertEqual(loaded.run_inputs.nucleus_xy_px, self.nucleus)
        self.assertEqual(loaded.run_inputs.settings, self.settings)
        self.assertEqual(loaded.run_inputs.algorithm, ALGORITHM_NAME)
        self.assertEqual(loaded.run_inputs.algorithm_version, ALGORITHM_VERSION)
        self.assertEqual(loaded.run_inputs.cell_region, region)
        self.assertEqual(loaded.run_inputs.cutoff_boundary, cutoff)
        self.assertTrue(np.array_equal(loaded.run_inputs.valid_mask, mask))
        _assert_result_equal(self, loaded.result, video)

    def test_malformed_unsupported_and_nonfinite_drafts_are_rejected(self) -> None:
        video = compute_video_structural_orientation(
            [(0, self.valid)],
            sample_id="sample_1",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                video,
                run_id="run-ok",
                run_inputs=_run_inputs(),
            )
            payload = json.loads(path.read_text(encoding="utf-8"))

            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(VideoStructuralOrientationDraftCorruptError):
                load_video_structural_orientation_snapshot(root, "sample_1")

            payload["schema_version"] = 99
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(VideoStructuralOrientationDraftCorruptError):
                load_video_structural_orientation_snapshot(root, "sample_1")

            payload["schema_version"] = SNAPSHOT_SCHEMA_VERSION
            payload["kind"] = SNAPSHOT_KIND
            payload["result"]["frame_outcomes"][0]["result"]["measurements"][0][
                "coherence"
            ] = float("nan")
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(VideoStructuralOrientationDraftCorruptError):
                load_video_structural_orientation_snapshot(root, "sample_1")

    def test_inconsistent_identity_and_counts_are_rejected(self) -> None:
        video = compute_video_structural_orientation(
            [(0, self.valid), (1, self.valid)],
            sample_id="sample_1",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                video,
                run_id="run-ok",
                run_inputs=_run_inputs(),
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["sample_id"] = "other"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(VideoStructuralOrientationDraftCorruptError):
                load_video_structural_orientation_snapshot(root, "sample_1")

            payload["sample_id"] = "sample_1"
            payload["result"]["decoded_frame_count"] = 99
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(VideoStructuralOrientationDraftCorruptError):
                load_video_structural_orientation_snapshot(root, "sample_1")

            mismatched = compute_video_structural_orientation(
                [(0, self.valid)],
                sample_id="other",
                nucleus_xy_px=self.nucleus,
                settings=self.settings,
            )
            with self.assertRaises(VideoStructuralOrientationPersistenceError):
                save_video_structural_orientation_snapshot(
                    root,
                    "sample_1",
                    mismatched,
                    run_id="run-bad",
                    run_inputs=_run_inputs(),
                )

    def test_path_traversal_sample_ids_are_rejected(self) -> None:
        video = compute_video_structural_orientation(
            [(0, self.valid)],
            sample_id="sample_1",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_id in ("../escape", "foo/bar", "..", "a\\b"):
                with self.assertRaises(VideoStructuralOrientationPersistenceError):
                    save_video_structural_orientation_snapshot(
                        root,
                        bad_id,
                        video,
                        run_id="run-bad",
                        run_inputs=_run_inputs(),
                    )
                with self.assertRaises(VideoStructuralOrientationPersistenceError):
                    load_video_structural_orientation_snapshot(root, bad_id)

    def test_failed_replacement_preserves_previous_good_data(self) -> None:
        first = compute_video_structural_orientation(
            [(0, self.valid)],
            sample_id="sample_1",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        second = compute_video_structural_orientation(
            [(0, self.invalid)],
            sample_id="sample_1",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                first,
                run_id="run-first",
                run_inputs=_run_inputs(),
            )
            original = path.read_text(encoding="utf-8")
            with mock.patch(
                "actintrack_app.video_structural_orientation_persistence.os.replace",
                side_effect=OSError("replace failed"),
            ):
                with self.assertRaises(OSError):
                    save_video_structural_orientation_snapshot(
                        root,
                        "sample_1",
                        second,
                        run_id="run-second",
                        run_inputs=_run_inputs(),
                    )
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            leftovers = [
                item
                for item in path.parent.iterdir()
                if item.name != path.name
            ]
            self.assertEqual(leftovers, [])
            loaded = load_video_structural_orientation_snapshot(root, "sample_1")
            assert loaded is not None
            self.assertEqual(loaded.run_id, "run-first")
            _assert_result_equal(self, loaded.result, first)

    def test_image_drafts_are_isolated_and_samples_are_separated(self) -> None:
        first = compute_video_structural_orientation(
            [(0, self.valid)],
            sample_id="sample_a",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        second = compute_video_structural_orientation(
            [(0, self.invalid)],
            sample_id="sample_b",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = draft_structural_orientation_path(root, "sample_a")
            image_path.parent.mkdir(parents=True)
            image_path.write_text('{"has_valid_result": true}', encoding="utf-8")
            save_video_structural_orientation_snapshot(
                root,
                "sample_a",
                first,
                run_id="run-a",
                run_inputs=_run_inputs(source_path="/tmp/a.avi"),
            )
            save_video_structural_orientation_snapshot(
                root,
                "sample_b",
                second,
                run_id="run-b",
                run_inputs=_run_inputs(source_path="/tmp/b.avi"),
            )
            self.assertEqual(
                image_path.read_text(encoding="utf-8"),
                '{"has_valid_result": true}',
            )
            loaded_a = load_video_structural_orientation_snapshot(root, "sample_a")
            loaded_b = load_video_structural_orientation_snapshot(root, "sample_b")
            assert loaded_a is not None
            assert loaded_b is not None
            self.assertEqual(loaded_a.run_id, "run-a")
            self.assertEqual(loaded_b.run_id, "run-b")
            self.assertTrue(loaded_a.result.frame_outcomes[0].scientifically_valid)
            self.assertFalse(loaded_b.result.frame_outcomes[0].scientifically_valid)
            self.assertNotEqual(
                draft_video_structural_orientation_path(root, "sample_a"),
                draft_video_structural_orientation_path(root, "sample_b"),
            )

    def test_save_rejects_bogus_status_before_replacing_good_file(self) -> None:
        good = compute_video_structural_orientation(
            [(0, self.valid)],
            sample_id="sample_1",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        bogus = replace(good, terminal_decoding_status="bogus")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                good,
                run_id="run-good",
                run_inputs=_run_inputs(),
            )
            original = path.read_text(encoding="utf-8")
            with self.assertRaises(VideoStructuralOrientationPersistenceError):
                save_video_structural_orientation_snapshot(
                    root,
                    "sample_1",
                    bogus,
                    run_id="run-bogus",
                    run_inputs=_run_inputs(),
                )
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            loaded = load_video_structural_orientation_snapshot(root, "sample_1")
            assert loaded is not None
            self.assertEqual(loaded.run_id, "run-good")
            _assert_result_equal(self, loaded.result, good)

            payload = json.loads(original)
            payload["result"]["terminal_decoding_status"] = "bogus"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(VideoStructuralOrientationDraftCorruptError):
                load_video_structural_orientation_snapshot(root, "sample_1")

    def test_complete_status_requires_full_contiguous_decoded_coverage(self) -> None:
        sparse = compute_video_structural_orientation(
            [
                IndexedCroppedFrame(frame_index=4, frame=self.valid),
                IndexedCroppedFrame(frame_index=9, frame=self.valid),
            ],
            sample_id="sparse",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            reported_frame_count=10,
            decoded_frame_count=2,
            terminal_decoding_status=DECODE_STATUS_COMPLETE,
            terminal_decoding_reason="",
        )
        provided = compute_video_structural_orientation(
            [
                IndexedCroppedFrame(frame_index=4, frame=self.invalid),
                IndexedCroppedFrame(frame_index=9, frame=self.valid),
            ],
            sample_id="provided",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        complete = compute_video_structural_orientation(
            [(0, self.valid), (1, self.invalid)],
            sample_id="complete",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            reported_frame_count=2,
            decoded_frame_count=2,
            terminal_decoding_status=DECODE_STATUS_COMPLETE,
        )
        self.assertEqual(provided.terminal_decoding_status, DECODE_STATUS_PROVIDED_FRAMES)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(VideoStructuralOrientationPersistenceError):
                save_video_structural_orientation_snapshot(
                    root,
                    "sparse",
                    sparse,
                    run_id="run-sparse-complete",
                    run_inputs=_run_inputs(),
                )
            self.assertIsNone(
                load_video_structural_orientation_snapshot(root, "sparse")
            )
            save_video_structural_orientation_snapshot(
                root,
                "provided",
                provided,
                run_id="run-provided",
                run_inputs=_run_inputs(),
            )
            save_video_structural_orientation_snapshot(
                root,
                "complete",
                complete,
                run_id="run-complete",
                run_inputs=_run_inputs(),
            )
            loaded_provided = load_video_structural_orientation_snapshot(
                root, "provided"
            )
            loaded_complete = load_video_structural_orientation_snapshot(
                root, "complete"
            )
        assert loaded_provided is not None
        assert loaded_complete is not None
        self.assertEqual(
            [item.frame_index for item in loaded_provided.result.frame_outcomes],
            [4, 9],
        )
        self.assertFalse(loaded_provided.result.decoding_complete)
        _assert_result_equal(self, loaded_provided.result, provided)
        self.assertTrue(loaded_complete.result.decoding_complete)
        _assert_result_equal(self, loaded_complete.result, complete)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_video_structural_orientation_snapshot(
                root,
                "complete",
                complete,
                run_id="run-complete",
                run_inputs=_run_inputs(),
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["result"]["frame_outcomes"][0]["frame_index"] = 4
            payload["result"]["frame_outcomes"][0]["result"][
                "reference_frame_index"
            ] = 4
            payload["result"]["frame_outcomes"][1]["frame_index"] = 9
            payload["result"]["frame_outcomes"][1]["result"][
                "reference_frame_index"
            ] = 9
            payload["result"]["reported_frame_count"] = 10
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(VideoStructuralOrientationDraftCorruptError):
                load_video_structural_orientation_snapshot(root, "complete")

    def test_scientifically_valid_undecoded_or_ineligible_outcomes_are_rejected(
        self,
    ) -> None:
        video = compute_video_structural_orientation(
            [(0, self.valid)],
            sample_id="sample_1",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        undecoded = replace(
            video,
            frame_outcomes=(
                replace(video.frame_outcomes[0], decoded=False),
            ),
            decoded_frame_count=0,
        )
        ineligible = replace(
            video,
            frame_outcomes=(
                replace(video.frame_outcomes[0], method_eligible=False),
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(VideoStructuralOrientationPersistenceError):
                save_video_structural_orientation_snapshot(
                    root,
                    "sample_1",
                    undecoded,
                    run_id="run-undecoded",
                    run_inputs=_run_inputs(),
                )
            with self.assertRaises(VideoStructuralOrientationPersistenceError):
                save_video_structural_orientation_snapshot(
                    root,
                    "sample_1",
                    ineligible,
                    run_id="run-ineligible",
                    run_inputs=_run_inputs(),
                )

    def test_invalid_utf8_is_corrupt_and_failed_replace_does_not_double_close(
        self,
    ) -> None:
        video = compute_video_structural_orientation(
            [(0, self.valid)],
            sample_id="sample_1",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                video,
                run_id="run-ok",
                run_inputs=_run_inputs(),
            )
            path.write_bytes(b"\xff\xfe not utf-8")
            with self.assertRaises(VideoStructuralOrientationDraftCorruptError):
                load_video_structural_orientation_snapshot(root, "sample_1")

            path.write_text(
                json.dumps(
                    {
                        "schema_version": SNAPSHOT_SCHEMA_VERSION,
                    }
                ),
                encoding="utf-8",
            )
            save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                video,
                run_id="run-ok",
                run_inputs=_run_inputs(),
            )
            with mock.patch(
                "actintrack_app.video_structural_orientation_persistence.os.replace",
                side_effect=OSError("replace failed"),
            ), mock.patch(
                "actintrack_app.video_structural_orientation_persistence.os.close",
                wraps=os.close,
            ) as close_mock:
                with self.assertRaises(OSError):
                    save_video_structural_orientation_snapshot(
                        root,
                        "sample_1",
                        video,
                        run_id="run-second",
                        run_inputs=_run_inputs(),
                    )
            close_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
