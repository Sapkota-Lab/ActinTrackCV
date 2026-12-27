"""Tests for per-frame structural video orientation (Phase VO-1)."""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from actintrack_app.orientation import (
    OrientationState,
    RectROI,
    apply_orientation,
    crop_rect_roi,
)
from actintrack_app.preview_workflow import (
    DECODE_STATUS_COMPLETE,
    DECODE_STATUS_CROP_GEOMETRY_REJECTED,
    DECODE_STATUS_EMPTY,
    DECODE_STATUS_TRUNCATED,
    DECODE_STATUS_UNKNOWN_COVERAGE,
    CropGeometryError,
    load_cropped_frames_from_video,
    read_indexed_cropped_frames_from_video,
    reported_frame_count_from_capture,
    validate_effective_crop_geometry,
)
from actintrack_app.scientific_annotations import CellRegion, CutoffBoundary, valid_mask_crop_local
from actintrack_app.structural_orientation import (
    StructuralOrientationSettings,
    compute_structural_orientation,
)
from actintrack_app.video_structural_orientation import (
    REASON_DUPLICATE_FRAME_INDEX,
    REASON_INVALID_FRAME_INDEX,
    REASON_MALFORMED_FRAME,
    REASON_MASK_MISMATCH,
    REASON_NONFINITE_NUCLEUS,
    IndexedCroppedFrame,
    compute_video_structural_orientation,
    compute_video_structural_orientation_from_path,
)
from actintrack_app import preview_workflow
from actintrack_app import video_structural_orientation as video_orientation


def _cable_frame(
    angle_deg: float,
    *,
    shape: tuple[int, int] = (128, 128),
    origin: tuple[float, float] | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(707 + int(angle_deg * 10) + shape[0] + shape[1])
    frame = rng.normal(10.0, 3.0, shape).clip(0, 255).astype(np.uint8)
    height, width = shape
    center = np.array(
        origin if origin is not None else [width * 0.69, height * 0.50],
        dtype=np.float64,
    )
    direction = np.array(
        [np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))]
    )
    p0 = tuple(np.round(center - direction * 25).astype(int))
    p1 = tuple(np.round(center + direction * 25).astype(int))
    cv2.line(frame, p0, p1, 220, 3, cv2.LINE_AA)
    return cv2.GaussianBlur(frame, (3, 3), 0)


def _bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def _settings() -> StructuralOrientationSettings:
    return StructuralOrientationSettings(
        threshold_percentile=70.0,
        tensor_window_size_px=15,
        sample_spacing_px=4,
        minimum_coherence=0.2,
    )


def _assert_structural_parity(
    test: unittest.TestCase,
    actual,
    expected,
) -> None:
    test.assertEqual(actual.has_valid_result, expected.has_valid_result)
    test.assertEqual(actual.failure_reason, expected.failure_reason)
    test.assertEqual(actual.sample_id, expected.sample_id)
    test.assertEqual(actual.reference_frame_index, expected.reference_frame_index)
    test.assertEqual(actual.nucleus_reference_xy_px, expected.nucleus_reference_xy_px)
    test.assertEqual(actual.settings, expected.settings)
    test.assertEqual(len(actual.measurements), len(expected.measurements))
    for left, right in zip(actual.measurements, expected.measurements):
        test.assertEqual(left.x_px, right.x_px)
        test.assertEqual(left.y_px, right.y_px)
        test.assertEqual(left.local_orientation_deg, right.local_orientation_deg)
        test.assertEqual(
            left.angle_relative_nucleus_deg,
            right.angle_relative_nucleus_deg,
        )
        test.assertEqual(left.coherence, right.coherence)
    test.assertEqual(
        actual.mean_angle_relative_nucleus_deg,
        expected.mean_angle_relative_nucleus_deg,
    )
    test.assertEqual(
        actual.median_angle_relative_nucleus_deg,
        expected.median_angle_relative_nucleus_deg,
    )
    test.assertEqual(
        actual.std_angle_relative_nucleus_deg,
        expected.std_angle_relative_nucleus_deg,
    )
    test.assertEqual(actual.mean_coherence, expected.mean_coherence)
    test.assertEqual(actual.valid_pixel_count, expected.valid_pixel_count)
    test.assertEqual(actual.foreground_pixel_count, expected.foreground_pixel_count)


def _fake_cap(*, opened=True, count=0, read_results=None, read_error=None):
    cap = mock.MagicMock()
    cap.isOpened.return_value = opened

    def _get(prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return count
        raise AssertionError(f"Unexpected capture property query: {prop}")

    cap.get.side_effect = _get
    if read_error is not None:
        cap.read.side_effect = read_error
    elif read_results is not None:
        cap.read.side_effect = read_results
    else:
        cap.read.return_value = (False, None)
    return cap


def _write_video(path: Path, frames: list[np.ndarray]) -> bool:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        return False
    try:
        for frame in frames:
            writer.write(_bgr(frame))
    finally:
        writer.release()
    probe = cv2.VideoCapture(str(path))
    opened = probe.isOpened()
    probe.release()
    return opened


def _independently_decode_crops(
    path: Path,
    orientation: OrientationState,
    roi: RectROI,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    crops: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            oriented = apply_orientation(frame, orientation)
            crops.append(crop_rect_roi(oriented, roi))
    finally:
        cap.release()
    return crops


class VideoStructuralParityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.nucleus = (20.0, 64.0)
        self.settings = _settings()
        self.sample_id = "sample_vo1"

    def test_video_frames_match_direct_image_kernel(self) -> None:
        frames = [_cable_frame(angle) for angle in (0.0, 30.0, 90.0)]
        indexed = [(index, frame) for index, frame in enumerate(frames)]
        video = compute_video_structural_orientation(
            indexed,
            sample_id=self.sample_id,
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        self.assertEqual(len(video.frame_outcomes), 3)
        for index, frame in enumerate(frames):
            expected = compute_structural_orientation(
                frame,
                nucleus_xy_px=self.nucleus,
                settings=self.settings,
                sample_id=self.sample_id,
                reference_frame_index=index,
            )
            outcome = video.frame_outcomes[index]
            self.assertEqual(outcome.frame_index, index)
            self.assertIsNotNone(outcome.result)
            _assert_structural_parity(self, outcome.result, expected)
            self.assertTrue(outcome.scientifically_valid)

    def test_defaults_are_preserved(self) -> None:
        frame = _cable_frame(45.0)
        video = compute_video_structural_orientation(
            [(0, frame)],
            sample_id=self.sample_id,
            nucleus_xy_px=self.nucleus,
        )
        expected = compute_structural_orientation(
            frame,
            nucleus_xy_px=self.nucleus,
            sample_id=self.sample_id,
            reference_frame_index=0,
        )
        self.assertEqual(video.frame_outcomes[0].result.settings, expected.settings)
        _assert_structural_parity(self, video.frame_outcomes[0].result, expected)


class VideoStructuralGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings()
        self.nucleus = (8.0, 24.0)

    def test_asymmetric_crop_matches_kernel(self) -> None:
        raw = _bgr(_cable_frame(30.0, shape=(90, 140), origin=(96.0, 40.0)))
        roi = RectROI(18, 11, 97, 53)
        cropped = crop_rect_roi(raw, roi)
        self.assertEqual(cropped.shape[:2], (53, 97))
        video = compute_video_structural_orientation(
            [(0, cropped)],
            sample_id="asym",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        expected = compute_structural_orientation(
            cropped,
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            sample_id="asym",
            reference_frame_index=0,
        )
        _assert_structural_parity(self, video.frame_outcomes[0].result, expected)

    def test_orientation_transformations_use_existing_helpers(self) -> None:
        raw = _bgr(_cable_frame(45.0, shape=(80, 120), origin=(84.0, 38.0)))
        orientation = OrientationState(
            rotation_angle_degrees=0.0,
            mirror_y_axis=True,
            flipped_180=True,
        )
        roi = RectROI(7, 5, 90, 60)
        oriented = apply_orientation(raw, orientation)
        cropped = crop_rect_roi(oriented, roi)
        video = compute_video_structural_orientation(
            [(4, cropped)],
            sample_id="orient",
            nucleus_xy_px=(12.0, 30.0),
            settings=self.settings,
        )
        expected = compute_structural_orientation(
            cropped,
            nucleus_xy_px=(12.0, 30.0),
            settings=self.settings,
            sample_id="orient",
            reference_frame_index=4,
        )
        self.assertEqual(video.frame_outcomes[0].frame_index, 4)
        _assert_structural_parity(self, video.frame_outcomes[0].result, expected)

    def test_polygon_and_cutoff_mask_boundaries(self) -> None:
        crop = RectROI(10, 8, 100, 80)
        frame = _cable_frame(30.0, shape=(80, 100), origin=(70.0, 36.0))
        cell = CellRegion.from_polygon(
            [(20, 16), (96, 18), (90, 70), (24, 68)]
        )
        mask = valid_mask_crop_local(
            crop,
            cell_region=cell,
            cutoff=CutoffBoundary(y=60.0),
        )
        video = compute_video_structural_orientation(
            [(2, frame)],
            sample_id="mask",
            nucleus_xy_px=(14.0, 36.0),
            valid_mask=mask,
            settings=self.settings,
        )
        expected = compute_structural_orientation(
            frame,
            nucleus_xy_px=(14.0, 36.0),
            valid_mask=mask,
            settings=self.settings,
            sample_id="mask",
            reference_frame_index=2,
        )
        _assert_structural_parity(self, video.frame_outcomes[0].result, expected)
        if video.frame_outcomes[0].result is not None:
            for measurement in video.frame_outcomes[0].result.measurements:
                self.assertTrue(mask[int(measurement.y_px), int(measurement.x_px)])

    def test_crop_origin_clamp_without_dimension_change_is_rejected(self) -> None:
        roi = RectROI(-4, 6, 40, 30)
        clamped = roi.clamp(80, 80)
        self.assertEqual((clamped.width, clamped.height), (40, 30))
        self.assertNotEqual((clamped.x, clamped.y), (roi.x, roi.y))
        with self.assertRaises(CropGeometryError):
            validate_effective_crop_geometry(roi, frame_width=80, frame_height=80)

        frame = _bgr(np.zeros((80, 80), dtype=np.uint8))
        cap = _fake_cap(count=1, read_results=[(True, frame), (False, None)])
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("clip.avi"),
                OrientationState(),
                roi,
            )
        self.assertEqual(decode.terminal_status, DECODE_STATUS_CROP_GEOMETRY_REJECTED)
        self.assertEqual(decode.decoded_frame_count, 0)
        cap.release.assert_called()

    def test_finite_nucleus_outside_crop_is_valid(self) -> None:
        frame = _cable_frame(0.0)
        nucleus = (-12.5, 180.0)
        video = compute_video_structural_orientation(
            [(0, frame)],
            sample_id="outside",
            nucleus_xy_px=nucleus,
            settings=self.settings,
        )
        expected = compute_structural_orientation(
            frame,
            nucleus_xy_px=nucleus,
            settings=self.settings,
            sample_id="outside",
            reference_frame_index=0,
        )
        self.assertTrue(expected.has_valid_result, expected.failure_reason)
        _assert_structural_parity(self, video.frame_outcomes[0].result, expected)

    def test_mismatched_mask_shape_is_rejected_without_kernel(self) -> None:
        frame = _cable_frame(30.0)
        bad_mask = np.ones((64, 64), dtype=bool)
        video = compute_video_structural_orientation(
            [(0, frame), (1, frame)],
            sample_id="badmask",
            nucleus_xy_px=(20.0, 64.0),
            valid_mask=bad_mask,
            settings=self.settings,
        )
        self.assertEqual([item.frame_index for item in video.frame_outcomes], [0, 1])
        for outcome in video.frame_outcomes:
            self.assertFalse(outcome.method_eligible)
            self.assertFalse(outcome.scientifically_valid)
            self.assertIsNone(outcome.result)
            self.assertEqual(outcome.failure_reason, REASON_MASK_MISMATCH)


class VideoStructuralNumericalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings()
        self.frame = _cable_frame(30.0)
        self.nucleus = (20.0, 64.0)

    def test_missing_nucleus_makes_computation_unavailable(self) -> None:
        video = compute_video_structural_orientation(
            [(0, self.frame)],
            sample_id="none",
            nucleus_xy_px=None,
            settings=self.settings,
        )
        expected = compute_structural_orientation(
            self.frame,
            nucleus_xy_px=None,
            settings=self.settings,
            sample_id="none",
            reference_frame_index=0,
        )
        outcome = video.frame_outcomes[0]
        self.assertFalse(outcome.method_eligible)
        self.assertFalse(outcome.scientifically_valid)
        _assert_structural_parity(self, outcome.result, expected)
        self.assertEqual(video.scientifically_valid_frame_count, 0)

    def test_nan_nucleus_is_rejected_before_kernel(self) -> None:
        with mock.patch.object(
            video_orientation,
            "compute_structural_orientation",
            wraps=compute_structural_orientation,
        ) as mocked:
            video = compute_video_structural_orientation(
                [(0, self.frame)],
                sample_id="nan",
                nucleus_xy_px=(float("nan"), 64.0),
                settings=self.settings,
            )
        mocked.assert_not_called()
        outcome = video.frame_outcomes[0]
        self.assertFalse(outcome.method_eligible)
        self.assertIsNone(outcome.result)
        self.assertEqual(outcome.failure_reason, REASON_NONFINITE_NUCLEUS)

    def test_infinite_nucleus_is_rejected_before_kernel(self) -> None:
        with mock.patch.object(
            video_orientation,
            "compute_structural_orientation",
            wraps=compute_structural_orientation,
        ) as mocked:
            video = compute_video_structural_orientation(
                [(3, self.frame)],
                sample_id="inf",
                nucleus_xy_px=(20.0, float("inf")),
                settings=self.settings,
            )
        mocked.assert_not_called()
        self.assertEqual(video.frame_outcomes[0].frame_index, 3)
        self.assertEqual(
            video.frame_outcomes[0].failure_reason,
            REASON_NONFINITE_NUCLEUS,
        )

    def test_valid_zero_degree_measurement_is_preserved(self) -> None:
        frame = _cable_frame(0.0)
        video = compute_video_structural_orientation(
            [(0, frame)],
            sample_id="zero",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        expected = compute_structural_orientation(
            frame,
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            sample_id="zero",
            reference_frame_index=0,
        )
        self.assertTrue(expected.has_valid_result, expected.failure_reason)
        nearest = min(
            expected.measurements,
            key=lambda item: np.hypot(item.x_px - 88.0, item.y_px - 64.0),
        )
        self.assertLess(abs(nearest.angle_relative_nucleus_deg - 0.0), 8.0)
        _assert_structural_parity(self, video.frame_outcomes[0].result, expected)
        self.assertEqual(
            video.frame_outcomes[0].result.median_angle_relative_nucleus_deg,
            expected.median_angle_relative_nucleus_deg,
        )

    def test_blank_frame_keeps_index_and_failure_reason(self) -> None:
        blank = np.zeros((128, 128), dtype=np.uint8)
        video = compute_video_structural_orientation(
            [(5, blank)],
            sample_id="blank",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        expected = compute_structural_orientation(
            blank,
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            sample_id="blank",
            reference_frame_index=5,
        )
        outcome = video.frame_outcomes[0]
        self.assertEqual(outcome.frame_index, 5)
        self.assertTrue(outcome.method_eligible)
        self.assertFalse(outcome.scientifically_valid)
        self.assertFalse(expected.has_valid_result)
        _assert_structural_parity(self, outcome.result, expected)
        self.assertTrue(outcome.failure_reason)

    def test_insufficient_measurements_keep_index_and_reason(self) -> None:
        settings = StructuralOrientationSettings(minimum_measurements=10_000)
        video = compute_video_structural_orientation(
            [(1, self.frame)],
            sample_id="few",
            nucleus_xy_px=self.nucleus,
            settings=settings,
        )
        expected = compute_structural_orientation(
            self.frame,
            nucleus_xy_px=self.nucleus,
            settings=settings,
            sample_id="few",
            reference_frame_index=1,
        )
        outcome = video.frame_outcomes[0]
        self.assertEqual(outcome.frame_index, 1)
        self.assertFalse(outcome.scientifically_valid)
        self.assertIn("minimum is", outcome.failure_reason)
        _assert_structural_parity(self, outcome.result, expected)
        self.assertIsNotNone(outcome.result.measurements)

    def test_empty_mask_keeps_index_and_scientific_failure(self) -> None:
        mask = np.zeros(self.frame.shape, dtype=bool)
        video = compute_video_structural_orientation(
            [(8, self.frame)],
            sample_id="empty_mask",
            nucleus_xy_px=self.nucleus,
            valid_mask=mask,
            settings=self.settings,
        )
        expected = compute_structural_orientation(
            self.frame,
            nucleus_xy_px=self.nucleus,
            valid_mask=mask,
            settings=self.settings,
            sample_id="empty_mask",
            reference_frame_index=8,
        )
        outcome = video.frame_outcomes[0]
        self.assertEqual(outcome.frame_index, 8)
        self.assertFalse(outcome.scientifically_valid)
        _assert_structural_parity(self, outcome.result, expected)
        self.assertEqual(outcome.result.valid_pixel_count, 0)


class VideoStructuralTemporalIndependenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings()
        self.nucleus = (20.0, 64.0)
        self.valid = _cable_frame(45.0)
        self.invalid = np.zeros((128, 128), dtype=np.uint8)

    def test_valid_invalid_valid_sequence_does_not_transfer(self) -> None:
        video = compute_video_structural_orientation(
            [(0, self.valid), (1, self.invalid), (2, self.valid)],
            sample_id="seq",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        self.assertEqual(
            [item.frame_index for item in video.frame_outcomes],
            [0, 1, 2],
        )
        self.assertTrue(video.frame_outcomes[0].scientifically_valid)
        self.assertFalse(video.frame_outcomes[1].scientifically_valid)
        self.assertTrue(video.frame_outcomes[2].scientifically_valid)
        self.assertEqual(video.scientifically_valid_frame_count, 2)
        expected_first = compute_structural_orientation(
            self.valid,
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            sample_id="seq",
            reference_frame_index=0,
        )
        expected_last = compute_structural_orientation(
            self.valid,
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            sample_id="seq",
            reference_frame_index=2,
        )
        _assert_structural_parity(self, video.frame_outcomes[0].result, expected_first)
        _assert_structural_parity(self, video.frame_outcomes[2].result, expected_last)
        self.assertNotEqual(
            video.frame_outcomes[1].result.measurements,
            video.frame_outcomes[0].result.measurements,
        )

    def test_malformed_indexed_frame_does_not_erase_neighbors(self) -> None:
        malformed = np.zeros((0,), dtype=np.uint8)
        video = compute_video_structural_orientation(
            [(0, self.valid), (1, malformed), (2, self.valid)],
            sample_id="malformed",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        self.assertEqual(
            [item.frame_index for item in video.frame_outcomes],
            [0, 1, 2],
        )
        self.assertTrue(video.frame_outcomes[0].scientifically_valid)
        self.assertFalse(video.frame_outcomes[1].decoded)
        self.assertIsNone(video.frame_outcomes[1].result)
        self.assertTrue(video.frame_outcomes[2].scientifically_valid)
        self.assertEqual(video.frame_outcomes[2].result.reference_frame_index, 2)

    def test_later_indices_are_not_renumbered_after_invalid_frame(self) -> None:
        video = compute_video_structural_orientation(
            [(4, self.invalid), (9, self.valid)],
            sample_id="gaps",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        self.assertEqual(
            [item.frame_index for item in video.frame_outcomes],
            [4, 9],
        )
        self.assertEqual(video.frame_outcomes[1].result.reference_frame_index, 9)

    def test_no_temporal_interpolation_or_motion_dependency(self) -> None:
        source = inspect.getsource(video_orientation)
        self.assertNotIn("track_points", source)
        self.assertNotIn("optical_flow", source)
        self.assertNotIn("np.interp", source)
        self.assertNotIn("scipy.interpolate", source)
        signature = inspect.signature(compute_video_structural_orientation)
        self.assertNotIn("seconds_per_frame", signature.parameters)
        self.assertNotIn("acquisition_interval_s", signature.parameters)
        self.assertNotIn("fps", signature.parameters)
        video = compute_video_structural_orientation(
            [(0, self.valid), (1, self.invalid), (2, self.valid)],
            sample_id="no_fill",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        self.assertIsNone(
            video.frame_outcomes[1].result.median_angle_relative_nucleus_deg
        )
        self.assertNotEqual(
            video.frame_outcomes[1].result.has_valid_result,
            video.frame_outcomes[0].result.has_valid_result,
        )


class VideoStructuralDecoderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.orientation = OrientationState()
        self.roi = RectROI(0, 0, 16, 12)
        self.frame = _bgr(np.full((12, 16), 40, dtype=np.uint8))

    def test_empty_video(self) -> None:
        cap = _fake_cap(count=0, read_results=[(False, None)])
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("empty.avi"),
                self.orientation,
                self.roi,
            )
        self.assertEqual(decode.decoded_frame_count, 0)
        self.assertIsNone(decode.reported_frame_count)
        self.assertEqual(decode.terminal_status, DECODE_STATUS_EMPTY)
        cap.release.assert_called()

    def test_single_frame_video(self) -> None:
        cap = _fake_cap(count=1, read_results=[(True, self.frame), (False, None)])
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("one.mp4"),
                self.orientation,
                self.roi,
            )
        self.assertEqual(decode.decoded_frame_count, 1)
        self.assertEqual(decode.reported_frame_count, 1)
        self.assertEqual(decode.frames[0].frame_index, 0)
        self.assertEqual(decode.terminal_status, DECODE_STATUS_COMPLETE)
        self.assertEqual(decode.frames[0].crop.shape[:2], (12, 16))

    def test_normal_multi_frame_video_preserves_indices(self) -> None:
        frames = [
            _bgr(np.full((12, 16), value, dtype=np.uint8))
            for value in (10, 20, 30)
        ]
        reads = [(True, frame) for frame in frames] + [(False, None)]
        cap = _fake_cap(count=3, read_results=reads)
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("multi.avi"),
                self.orientation,
                self.roi,
            )
        self.assertEqual([item.frame_index for item in decode.frames], [0, 1, 2])
        self.assertEqual(decode.decoded_frame_count, 3)
        self.assertEqual(decode.terminal_status, DECODE_STATUS_COMPLETE)

    def test_early_decoding_termination_is_not_complete(self) -> None:
        reads = [(True, self.frame), (True, self.frame), (False, None)]
        cap = _fake_cap(count=5, read_results=reads)
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("short.avi"),
                self.orientation,
                self.roi,
            )
        self.assertEqual(decode.decoded_frame_count, 2)
        self.assertEqual(decode.reported_frame_count, 5)
        self.assertEqual(decode.terminal_status, DECODE_STATUS_TRUNCATED)
        self.assertNotEqual(decode.terminal_status, DECODE_STATUS_COMPLETE)
        self.assertEqual([item.frame_index for item in decode.frames], [0, 1])

    def test_unknown_reported_count_stays_unknown(self) -> None:
        cap = _fake_cap(
            count=0,
            read_results=[(True, self.frame), (True, self.frame), (False, None)],
        )
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("unknown.mp4"),
                self.orientation,
                self.roi,
            )
        self.assertIsNone(decode.reported_frame_count)
        self.assertEqual(decode.decoded_frame_count, 2)
        self.assertEqual(decode.terminal_status, DECODE_STATUS_UNKNOWN_COVERAGE)

    def test_reported_count_mismatch(self) -> None:
        cap = _fake_cap(
            count=2,
            read_results=[
                (True, self.frame),
                (True, self.frame),
                (True, self.frame),
                (False, None),
            ],
        )
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("mismatch.avi"),
                self.orientation,
                self.roi,
            )
        self.assertEqual(decode.reported_frame_count, 2)
        self.assertEqual(decode.decoded_frame_count, 3)
        self.assertNotEqual(decode.terminal_status, DECODE_STATUS_COMPLETE)

    def test_decoder_release_after_failure(self) -> None:
        cap = _fake_cap(count=4, read_error=cv2.error("decode failure"))
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("broken.avi"),
                self.orientation,
                self.roi,
            )
        cap.release.assert_called()
        self.assertEqual(decode.decoded_frame_count, 0)
        self.assertNotEqual(decode.terminal_status, DECODE_STATUS_COMPLETE)

    def test_no_acquisition_timing_or_fps_dependency(self) -> None:
        source = inspect.getsource(read_indexed_cropped_frames_from_video)
        self.assertNotIn("CAP_PROP_FPS", source)
        self.assertNotIn("seconds_per_frame", source)
        self.assertNotIn("acquisition_interval", source)
        cap = _fake_cap(count=1, read_results=[(True, self.frame), (False, None)])
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            read_indexed_cropped_frames_from_video(
                Path("timing.avi"),
                self.orientation,
                self.roi,
            )
        queried = [call.args[0] for call in cap.get.call_args_list]
        self.assertEqual(queried, [cv2.CAP_PROP_FRAME_COUNT])

    def test_existing_loader_signature_is_unchanged(self) -> None:
        signature = inspect.signature(load_cropped_frames_from_video)
        self.assertEqual(
            list(signature.parameters),
            ["video_path", "orientation", "roi_oriented"],
        )

    def test_malformed_decoded_frame_keeps_later_indices(self) -> None:
        empty = np.zeros((0,), dtype=np.uint8)
        reads = [
            (True, self.frame),
            (True, empty),
            (True, self.frame),
            (False, None),
        ]
        cap = _fake_cap(count=3, read_results=reads)
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("holes.avi"),
                self.orientation,
                self.roi,
            )
        self.assertEqual([item.frame_index for item in decode.frames], [0, 1, 2])
        self.assertTrue(decode.frames[0].decoded)
        self.assertFalse(decode.frames[1].decoded)
        self.assertTrue(decode.frames[2].decoded)
        self.assertEqual(decode.decoded_frame_count, 2)


class VideoStructuralEncodedParityTests(unittest.TestCase):
    def test_encoded_video_matches_independently_decoded_crops(self) -> None:
        orientation = OrientationState(mirror_y_axis=True)
        roi = RectROI(6, 4, 50, 36)
        raw_frames = [
            _bgr(_cable_frame(angle, shape=(48, 64), origin=(42.0, 24.0)))
            for angle in (0.0, 45.0, 90.0)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "parity.avi"
            if not _write_video(path, raw_frames):
                self.skipTest("MJPG encoder is unavailable")
            decoded = _independently_decode_crops(path, orientation, roi)
            if len(decoded) < 1:
                self.skipTest("MJPG decoder produced no frames")
            video = compute_video_structural_orientation_from_path(
                path,
                orientation,
                roi,
                sample_id="encoded",
                nucleus_xy_px=(8.0, 18.0),
                settings=_settings(),
            )
        self.assertEqual(len(video.frame_outcomes), len(decoded))
        self.assertEqual(video.decoded_frame_count, len(decoded))
        for index, crop in enumerate(decoded):
            expected = compute_structural_orientation(
                crop,
                nucleus_xy_px=(8.0, 18.0),
                settings=_settings(),
                sample_id="encoded",
                reference_frame_index=index,
            )
            outcome = video.frame_outcomes[index]
            self.assertEqual(outcome.frame_index, index)
            _assert_structural_parity(self, outcome.result, expected)

    def test_partial_decode_can_still_contain_valid_measurements(self) -> None:
        valid = _cable_frame(30.0)
        video = compute_video_structural_orientation(
            [(0, valid)],
            sample_id="partial",
            nucleus_xy_px=(20.0, 64.0),
            settings=_settings(),
            reported_frame_count=4,
            decoded_frame_count=1,
            terminal_decoding_status=DECODE_STATUS_TRUNCATED,
            terminal_decoding_reason="Decoded fewer frames than the reported frame count.",
        )
        self.assertEqual(video.terminal_decoding_status, DECODE_STATUS_TRUNCATED)
        self.assertEqual(video.scientifically_valid_frame_count, 1)
        self.assertTrue(video.frame_outcomes[0].scientifically_valid)
        self.assertFalse(video.decoding_complete)


class VideoStructuralInputHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = _settings()
        self.nucleus = (20.0, 64.0)
        self.valid_bgr = _bgr(_cable_frame(45.0))

    def test_two_channel_malformed_frame_preserves_neighboring_valid_results(self) -> None:
        malformed = np.zeros((128, 128, 2), dtype=np.uint8)
        video = compute_video_structural_orientation(
            [(0, self.valid_bgr), (1, malformed), (2, self.valid_bgr)],
            sample_id="channels",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        self.assertEqual([item.frame_index for item in video.frame_outcomes], [0, 1, 2])
        self.assertTrue(video.frame_outcomes[0].scientifically_valid)
        self.assertFalse(video.frame_outcomes[1].decoded)
        self.assertFalse(video.frame_outcomes[1].scientifically_valid)
        self.assertIsNone(video.frame_outcomes[1].result)
        self.assertEqual(video.frame_outcomes[1].failure_reason, REASON_MALFORMED_FRAME)
        self.assertTrue(video.frame_outcomes[2].scientifically_valid)
        expected_first = compute_structural_orientation(
            self.valid_bgr,
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            sample_id="channels",
            reference_frame_index=0,
        )
        expected_last = compute_structural_orientation(
            self.valid_bgr,
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
            sample_id="channels",
            reference_frame_index=2,
        )
        _assert_structural_parity(self, video.frame_outcomes[0].result, expected_first)
        _assert_structural_parity(self, video.frame_outcomes[2].result, expected_last)
        self.assertEqual(video.scientifically_valid_frame_count, 2)

    def test_supported_grayscale_and_bgr_frames_remain_eligible(self) -> None:
        gray = _cable_frame(30.0)
        bgr = _bgr(gray)
        video = compute_video_structural_orientation(
            [(0, gray), (1, bgr)],
            sample_id="formats",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        self.assertTrue(video.frame_outcomes[0].method_eligible)
        self.assertTrue(video.frame_outcomes[1].method_eligible)
        self.assertTrue(video.frame_outcomes[0].scientifically_valid)
        self.assertTrue(video.frame_outcomes[1].scientifically_valid)

    def test_three_channel_mask_is_rejected_without_kernel_crash(self) -> None:
        mask = np.ones((128, 128, 3), dtype=bool)
        video = compute_video_structural_orientation(
            [(0, self.valid_bgr)],
            sample_id="mask3",
            nucleus_xy_px=self.nucleus,
            valid_mask=mask,
            settings=self.settings,
        )
        outcome = video.frame_outcomes[0]
        self.assertFalse(outcome.method_eligible)
        self.assertIsNone(outcome.result)
        self.assertEqual(outcome.failure_reason, REASON_MASK_MISMATCH)

    def test_singleton_channel_mask_is_rejected_without_kernel_crash(self) -> None:
        mask = np.ones((128, 128, 1), dtype=bool)
        video = compute_video_structural_orientation(
            [(4, self.valid_bgr)],
            sample_id="mask1",
            nucleus_xy_px=self.nucleus,
            valid_mask=mask,
            settings=self.settings,
        )
        outcome = video.frame_outcomes[0]
        self.assertEqual(outcome.frame_index, 4)
        self.assertFalse(outcome.method_eligible)
        self.assertEqual(outcome.failure_reason, REASON_MASK_MISMATCH)

    def test_exact_two_dimensional_mask_is_accepted(self) -> None:
        mask = np.ones((128, 128), dtype=bool)
        video = compute_video_structural_orientation(
            [(0, self.valid_bgr)],
            sample_id="mask2d",
            nucleus_xy_px=self.nucleus,
            valid_mask=mask,
            settings=self.settings,
        )
        expected = compute_structural_orientation(
            self.valid_bgr,
            nucleus_xy_px=self.nucleus,
            valid_mask=mask,
            settings=self.settings,
            sample_id="mask2d",
            reference_frame_index=0,
        )
        _assert_structural_parity(self, video.frame_outcomes[0].result, expected)

    def test_negative_duplicate_fractional_and_boolean_indices_are_rejected(self) -> None:
        frame = self.valid_bgr
        with self.assertRaises(ValueError) as negative:
            compute_video_structural_orientation(
                [(-1, frame)],
                sample_id="neg",
                nucleus_xy_px=self.nucleus,
                settings=self.settings,
            )
        self.assertEqual(str(negative.exception), REASON_INVALID_FRAME_INDEX)

        with self.assertRaises(ValueError) as duplicate:
            compute_video_structural_orientation(
                [(0, frame), (0, frame)],
                sample_id="dup",
                nucleus_xy_px=self.nucleus,
                settings=self.settings,
            )
        self.assertEqual(str(duplicate.exception), REASON_DUPLICATE_FRAME_INDEX)

        with self.assertRaises(ValueError) as fractional:
            compute_video_structural_orientation(
                [(1.5, frame)],
                sample_id="frac",
                nucleus_xy_px=self.nucleus,
                settings=self.settings,
            )
        self.assertEqual(str(fractional.exception), REASON_INVALID_FRAME_INDEX)

        with self.assertRaises(ValueError) as boolean:
            compute_video_structural_orientation(
                [(True, frame)],
                sample_id="bool",
                nucleus_xy_px=self.nucleus,
                settings=self.settings,
            )
        self.assertEqual(str(boolean.exception), REASON_INVALID_FRAME_INDEX)

    def test_numpy_integer_indices_and_nonconsecutive_identities_are_preserved(self) -> None:
        video = compute_video_structural_orientation(
            [
                (np.int64(4), self.valid_bgr),
                IndexedCroppedFrame(frame_index=np.int32(9), frame=self.valid_bgr),
            ],
            sample_id="numpy_idx",
            nucleus_xy_px=self.nucleus,
            settings=self.settings,
        )
        self.assertEqual([item.frame_index for item in video.frame_outcomes], [4, 9])
        self.assertEqual(video.frame_outcomes[0].result.reference_frame_index, 4)
        self.assertEqual(video.frame_outcomes[1].result.reference_frame_index, 9)

    def test_nonfinite_reported_frame_counts_are_unknown(self) -> None:
        for raw in (float("inf"), float("-inf"), float("nan")):
            cap = mock.MagicMock()
            cap.get.return_value = raw
            self.assertIsNone(reported_frame_count_from_capture(cap))

        cap = _fake_cap(
            count=float("inf"),
            read_results=[(True, _bgr(np.full((12, 16), 40, dtype=np.uint8))), (False, None)],
        )
        with mock.patch.object(preview_workflow.cv2, "VideoCapture", return_value=cap):
            decode = read_indexed_cropped_frames_from_video(
                Path("inf.avi"),
                OrientationState(),
                RectROI(0, 0, 16, 12),
            )
        self.assertIsNone(decode.reported_frame_count)
        self.assertEqual(decode.terminal_status, DECODE_STATUS_UNKNOWN_COVERAGE)
        self.assertEqual(decode.decoded_frame_count, 1)


if __name__ == "__main__":
    unittest.main()
