"""Tests for method-specific video metric eligibility (VO-2B)."""

from __future__ import annotations

import math
import unittest

from actintrack_app.media_capabilities import SampleMediaType, capabilities_for
from actintrack_app.motion_index import MotionIndexParams
from actintrack_app.video_metric_eligibility import (
    REASON_CROP_MINIMUM,
    REASON_NUCLEUS,
    REASON_NUCLEUS_NONFINITE,
    REASON_NUCLEUS_REVIEW,
    REASON_TIMING,
    evaluate_video_metric_eligibility,
    tracking_crop_minimum_px,
)
from actintrack_app.workflow_state import build_workflow_snapshot


def _ready_kwargs(**overrides):
    values = dict(
        has_sample=True,
        has_data=True,
        has_crop=True,
        has_cell_region=True,
        has_cutoff=True,
        nucleus_xy_px=(20.0, 64.0),
        nucleus_pending_review=False,
        has_valid_video_timing=True,
        crop_width=128,
        crop_height=128,
        motion_params=MotionIndexParams(),
        motion_params_valid=True,
    )
    values.update(overrides)
    return values


class VideoMetricEligibilityTests(unittest.TestCase):
    def test_both_methods_eligible_when_setup_and_timing_are_ready(self) -> None:
        result = evaluate_video_metric_eligibility(**_ready_kwargs())
        self.assertTrue(result.motion_eligible)
        self.assertTrue(result.structural_eligible)
        self.assertTrue(result.any_eligible)

    def test_motion_runs_without_nucleus_when_timing_is_valid(self) -> None:
        result = evaluate_video_metric_eligibility(
            **_ready_kwargs(nucleus_xy_px=None)
        )
        self.assertTrue(result.motion_eligible)
        self.assertFalse(result.structural_eligible)
        self.assertEqual(result.structural_block_reason, REASON_NUCLEUS)

    def test_structural_runs_without_timing_motion_params_or_crop_minimum(self) -> None:
        tiny = MotionIndexParams()
        minimum = tracking_crop_minimum_px(tiny)
        result = evaluate_video_metric_eligibility(
            **_ready_kwargs(
                has_valid_video_timing=False,
                crop_width=minimum - 1,
                crop_height=minimum - 1,
                motion_params=tiny,
                motion_params_valid=False,
            )
        )
        self.assertFalse(result.motion_eligible)
        self.assertTrue(result.structural_eligible)
        self.assertEqual(result.motion_block_reason, REASON_TIMING)

    def test_structural_requires_confirmed_geometry_and_valid_nucleus(self) -> None:
        missing_cutoff = evaluate_video_metric_eligibility(
            **_ready_kwargs(has_cutoff=False)
        )
        self.assertFalse(missing_cutoff.structural_eligible)
        nonfinite = evaluate_video_metric_eligibility(
            **_ready_kwargs(nucleus_xy_px=(math.nan, 4.0))
        )
        self.assertFalse(nonfinite.structural_eligible)
        self.assertEqual(nonfinite.structural_block_reason, REASON_NUCLEUS_NONFINITE)
        pending = evaluate_video_metric_eligibility(
            **_ready_kwargs(nucleus_pending_review=True)
        )
        self.assertFalse(pending.structural_eligible)
        self.assertEqual(pending.structural_block_reason, REASON_NUCLEUS_REVIEW)
        self.assertTrue(pending.motion_eligible)

    def test_motion_still_requires_timing_and_tracking_crop_minimum(self) -> None:
        params = MotionIndexParams()
        minimum = tracking_crop_minimum_px(params)
        too_small = evaluate_video_metric_eligibility(
            **_ready_kwargs(crop_width=minimum - 1, crop_height=128)
        )
        self.assertFalse(too_small.motion_eligible)
        self.assertEqual(too_small.motion_block_reason, REASON_CROP_MINIMUM)
        self.assertTrue(too_small.structural_eligible)

    def test_no_timing_with_confirmed_nucleus_is_structurally_eligible(self) -> None:
        result = evaluate_video_metric_eligibility(
            **_ready_kwargs(has_valid_video_timing=False)
        )
        self.assertFalse(result.motion_eligible)
        self.assertTrue(result.structural_eligible)
        self.assertTrue(result.any_eligible)
        self.assertEqual(result.motion_block_reason, REASON_TIMING)

    def test_no_timing_without_nucleus_is_blocked(self) -> None:
        result = evaluate_video_metric_eligibility(
            **_ready_kwargs(has_valid_video_timing=False, nucleus_xy_px=None)
        )
        self.assertFalse(result.motion_eligible)
        self.assertFalse(result.structural_eligible)
        self.assertFalse(result.any_eligible)
        self.assertEqual(result.motion_block_reason, REASON_TIMING)
        self.assertEqual(result.structural_block_reason, REASON_NUCLEUS)

    def test_image_orientation_rules_are_unchanged(self) -> None:
        image_caps = capabilities_for(SampleMediaType.IMAGE)
        video_caps = capabilities_for(SampleMediaType.VIDEO)
        self.assertTrue(image_caps.requires_nucleus_for_run)
        self.assertFalse(image_caps.requires_video_timing)
        self.assertTrue(video_caps.requires_video_timing)
        self.assertFalse(video_caps.requires_nucleus_for_run)
        image_ready = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=True,
            has_cutoff=True,
            timing_confirmed=False,
            has_valid_video_timing=False,
            metrics_present=False,
            metrics_stale=False,
            media_type=SampleMediaType.IMAGE,
        )
        self.assertTrue(image_ready.ready_to_run)
        image_missing_nucleus = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=False,
            has_cutoff=True,
            timing_confirmed=False,
            has_valid_video_timing=False,
            metrics_present=False,
            metrics_stale=False,
            media_type=SampleMediaType.IMAGE,
        )
        self.assertFalse(image_missing_nucleus.ready_to_run)
        video_ready = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=False,
            has_cutoff=True,
            timing_confirmed=True,
            has_valid_video_timing=True,
            metrics_present=False,
            metrics_stale=False,
            media_type=SampleMediaType.VIDEO,
        )
        self.assertTrue(video_ready.ready_to_run)
        video_no_timing = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=True,
            has_cutoff=True,
            timing_confirmed=False,
            has_valid_video_timing=False,
            metrics_present=False,
            metrics_stale=False,
            media_type=SampleMediaType.VIDEO,
        )
        self.assertTrue(video_no_timing.ready_to_run)
        video_no_timing_no_nucleus = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=False,
            has_cutoff=True,
            timing_confirmed=False,
            has_valid_video_timing=False,
            metrics_present=False,
            metrics_stale=False,
            media_type=SampleMediaType.VIDEO,
        )
        self.assertFalse(video_no_timing_no_nucleus.ready_to_run)


if __name__ == "__main__":
    unittest.main()
