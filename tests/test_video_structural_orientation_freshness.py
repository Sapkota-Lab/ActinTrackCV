"""Tests for video structural snapshot freshness (VO-2B)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.preview_workflow import (
    DECODE_STATUS_OPEN_FAILED,
    DECODE_STATUS_TRUNCATED,
)
from actintrack_app.schema_compat import (
    draft_optical_flow_path,
    draft_structural_orientation_path,
    draft_tracking_path,
    draft_video_structural_orientation_path,
)
from actintrack_app.scientific_annotations import (
    CellRegion,
    CutoffBoundary,
    valid_mask_crop_local,
)
from actintrack_app.structural_orientation import (
    ALGORITHM_NAME,
    ALGORITHM_VERSION,
    StructuralOrientationSettings,
)
from actintrack_app.video_structural_orientation import (
    VideoStructuralOrientationResult,
    compute_video_structural_orientation,
)
from actintrack_app.video_structural_orientation_freshness import (
    FRESHNESS_CURRENT,
    FRESHNESS_STALE,
    PRESENCE_CORRUPT,
    PRESENCE_MISSING,
    evaluate_video_structural_snapshot_freshness,
    video_structural_run_inputs_match,
)
from actintrack_app.video_structural_orientation_persistence import (
    VideoStructuralOrientationRunInputs,
    VideoStructuralOrientationSourceIdentity,
    save_video_structural_orientation_snapshot,
)


def _cable_frame(angle_deg: float = 45.0) -> np.ndarray:
    rng = np.random.default_rng(811)
    frame = rng.normal(10.0, 3.0, (128, 128)).clip(0, 255).astype(np.uint8)
    center = np.array([88.0, 64.0], dtype=np.float64)
    direction = np.array(
        [np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))]
    )
    p0 = tuple(np.round(center - direction * 25).astype(int))
    p1 = tuple(np.round(center + direction * 25).astype(int))
    cv2.line(frame, p0, p1, 220, 3, cv2.LINE_AA)
    return cv2.GaussianBlur(frame, (3, 3), 0)


def _settings() -> StructuralOrientationSettings:
    return StructuralOrientationSettings(sample_spacing_px=4)


def _inputs(**overrides) -> VideoStructuralOrientationRunInputs:
    crop = overrides.pop("crop", RectROI(0, 0, 128, 128))
    region = overrides.pop("cell_region", CellRegion.from_rect(crop))
    cutoff = overrides.pop("cutoff_boundary", CutoffBoundary(y=120.0))
    mask = overrides.pop(
        "valid_mask",
        valid_mask_crop_local(crop, cell_region=region, cutoff=cutoff),
    )
    values = dict(
        source_identity=VideoStructuralOrientationSourceIdentity(
            path="/tmp/sample.avi",
            filename="sample.avi",
        ),
        orientation=OrientationState(),
        effective_oriented_crop=crop,
        nucleus_xy_px=(20.0, 64.0),
        cell_region=region,
        cutoff_boundary=cutoff,
        valid_mask=mask,
        settings=_settings(),
        algorithm=ALGORITHM_NAME,
        algorithm_version=ALGORITHM_VERSION,
    )
    values.update(overrides)
    return VideoStructuralOrientationRunInputs(**values)


class VideoStructuralOrientationFreshnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = _cable_frame()
        self.result = compute_video_structural_orientation(
            [(0, self.frame)],
            sample_id="sample_1",
            nucleus_xy_px=(20.0, 64.0),
            valid_mask=_inputs().valid_mask,
            settings=_settings(),
        )

    def test_matching_inputs_are_current_and_timing_is_ignored(self) -> None:
        inputs = _inputs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                self.result,
                run_id="run-1",
                run_inputs=inputs,
            )
            status = evaluate_video_structural_snapshot_freshness(
                root, "sample_1", inputs
            )
        self.assertEqual(status.presence, "present")
        self.assertEqual(status.freshness, FRESHNESS_CURRENT)
        self.assertTrue(status.is_current)
        self.assertTrue(
            video_structural_run_inputs_match(inputs, _inputs())
        )

    def test_source_transform_crop_nucleus_mask_and_settings_changes_are_stale(
        self,
    ) -> None:
        baseline = _inputs()
        changed = [
            _inputs(
                source_identity=VideoStructuralOrientationSourceIdentity(
                    path="/tmp/other.avi",
                    filename="other.avi",
                )
            ),
            _inputs(orientation=OrientationState(mirror_y_axis=True)),
            _inputs(crop=RectROI(1, 0, 128, 128)),
            _inputs(nucleus_xy_px=(21.0, 64.0)),
            _inputs(settings=StructuralOrientationSettings(sample_spacing_px=6)),
            _inputs(algorithm_version=ALGORITHM_VERSION + 1),
        ]
        mask = np.ones((128, 128), dtype=bool)
        mask[0, 0] = False
        changed.append(_inputs(valid_mask=mask, cell_region=None, cutoff_boundary=None))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                self.result,
                run_id="run-1",
                run_inputs=baseline,
            )
            for current in changed:
                status = evaluate_video_structural_snapshot_freshness(
                    root, "sample_1", current
                )
                self.assertEqual(status.freshness, FRESHNESS_STALE)
                self.assertFalse(status.is_current)

    def test_incomplete_coverage_is_separate_from_freshness(self) -> None:
        partial = compute_video_structural_orientation(
            [(0, self.frame)],
            sample_id="sample_1",
            nucleus_xy_px=(20.0, 64.0),
            valid_mask=_inputs().valid_mask,
            settings=_settings(),
            reported_frame_count=4,
            decoded_frame_count=1,
            terminal_decoding_status=DECODE_STATUS_TRUNCATED,
            terminal_decoding_reason="Decoded fewer frames than the reported frame count.",
        )
        inputs = _inputs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                partial,
                run_id="run-partial",
                run_inputs=inputs,
            )
            status = evaluate_video_structural_snapshot_freshness(
                root, "sample_1", inputs
            )
        self.assertEqual(status.freshness, FRESHNESS_CURRENT)
        self.assertFalse(status.coverage_complete)
        self.assertEqual(status.coverage_status, DECODE_STATUS_TRUNCATED)

    def test_hard_decode_failure_is_not_current(self) -> None:
        failed = VideoStructuralOrientationResult(
            sample_id="sample_1",
            frame_outcomes=(),
            reported_frame_count=None,
            decoded_frame_count=0,
            scientifically_valid_frame_count=0,
            terminal_decoding_status=DECODE_STATUS_OPEN_FAILED,
            terminal_decoding_reason="Cannot open data file",
        )
        inputs = _inputs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                failed,
                run_id="run-failed",
                run_inputs=inputs,
            )
            status = evaluate_video_structural_snapshot_freshness(
                root, "sample_1", inputs
            )
        self.assertEqual(status.presence, "present")
        self.assertEqual(status.freshness, FRESHNESS_STALE)
        self.assertFalse(status.is_current)
        self.assertEqual(status.coverage_status, DECODE_STATUS_OPEN_FAILED)

    def test_missing_and_corrupt_snapshots_are_safe(self) -> None:
        inputs = _inputs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = evaluate_video_structural_snapshot_freshness(
                root, "sample_1", inputs
            )
            self.assertEqual(missing.presence, PRESENCE_MISSING)
            self.assertIsNone(missing.freshness)
            self.assertFalse(missing.is_current)
            path = draft_video_structural_orientation_path(root, "sample_1")
            path.parent.mkdir(parents=True)
            path.write_text("{bad", encoding="utf-8")
            corrupt = evaluate_video_structural_snapshot_freshness(
                root, "sample_1", inputs
            )
            self.assertEqual(corrupt.presence, PRESENCE_CORRUPT)
            self.assertIsNone(corrupt.snapshot)
            self.assertFalse(corrupt.is_current)

    def test_motion_invalidation_does_not_delete_structural_video_snapshot(self) -> None:
        inputs = _inputs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_video_structural_orientation_snapshot(
                root,
                "sample_1",
                self.result,
                run_id="run-1",
                run_inputs=inputs,
            )
            video_path = draft_video_structural_orientation_path(root, "sample_1")
            for path in (
                draft_tracking_path(root, "sample_1"),
                draft_optical_flow_path(root, "sample_1"),
                draft_structural_orientation_path(root, "sample_1"),
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}", encoding="utf-8")
                path.unlink()
            self.assertTrue(video_path.is_file())
            status = evaluate_video_structural_snapshot_freshness(
                root, "sample_1", inputs
            )
            self.assertTrue(status.is_current)


if __name__ == "__main__":
    unittest.main()
