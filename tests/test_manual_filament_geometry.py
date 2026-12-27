"""Tests for pure manual filament geometry and nucleus-relative orientation."""

from __future__ import annotations

import math
import unittest

import numpy as np

from actintrack_app.manual_filament_geometry import (
    MASK_NEAREST_CENTER_TIE_RULE,
    REASON_MASKED,
    REASON_ZERO_RADIAL,
    ArcLengthConvergenceError,
    InvalidFilamentGeometryError,
    SampleCountLimitError,
    angle_relative_to_nucleus_deg,
    build_manual_filament_curve,
    measure_manual_filament_orientation,
    nearest_pixel_center,
    resolve_spacing_px,
)
from actintrack_app.orientation_research import (
    angle_relative_to_nucleus_deg as existing_angle_relative_to_nucleus_deg,
)


IMAGE_SHAPE = (32, 32)
NUCLEUS_13PX = (0.0, 5.0)
PATH_13PX = ((0.0, 0.0), (13.0, 0.0))
EXPECTED_13PX_X = (1.5, 6.5, 11.5)
EXPECTED_13PX_MEDIAN = 37.568592


def _measure(points, *, nucleus, spacing_px=5.0, image_shape=IMAGE_SHAPE, mask=None, **kwargs):
    return measure_manual_filament_orientation(
        points,
        image_shape=image_shape,
        nucleus_xy_px=nucleus,
        spacing_px=spacing_px,
        valid_mask=mask,
        **kwargs,
    )


def _rotate(points, nucleus, *, degrees, origin=(0.0, 0.0), shift=(0.0, 0.0)):
    theta = math.radians(degrees)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    ox, oy = origin

    def _map(xy):
        x = float(xy[0]) - ox
        y = float(xy[1]) - oy
        return (
            ox + cos_t * x - sin_t * y + shift[0],
            oy + sin_t * x + cos_t * y + shift[1],
        )

    return tuple(_map(point) for point in points), _map(nucleus)


class ManualFilamentGeometryTests(unittest.TestCase):
    def test_spacing_has_no_production_default(self) -> None:
        with self.assertRaises(InvalidFilamentGeometryError):
            resolve_spacing_px()
        with self.assertRaises(InvalidFilamentGeometryError):
            measure_manual_filament_orientation(
                PATH_13PX,
                image_shape=IMAGE_SHAPE,
                nucleus_xy_px=NUCLEUS_13PX,
            )

    def test_thirteen_px_horizontal_samples_and_median_both_directions(self) -> None:
        forward = _measure(PATH_13PX, nucleus=NUCLEUS_13PX, spacing_px=5.0)
        reverse = _measure(tuple(reversed(PATH_13PX)), nucleus=NUCLEUS_13PX, spacing_px=5.0)

        self.assertEqual(forward.sample_count, 3)
        self.assertEqual(reverse.sample_count, 3)
        np.testing.assert_allclose(
            [sample.x_px for sample in forward.samples],
            EXPECTED_13PX_X,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            [sample.x_px for sample in reverse.samples],
            tuple(reversed(EXPECTED_13PX_X)),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            [sample.y_px for sample in forward.samples],
            (0.0, 0.0, 0.0),
            atol=1e-9,
        )
        self.assertAlmostEqual(
            forward.median_angle_relative_nucleus_deg, EXPECTED_13PX_MEDIAN, places=6
        )
        self.assertAlmostEqual(
            reverse.median_angle_relative_nucleus_deg, EXPECTED_13PX_MEDIAN, places=6
        )
        self.assertEqual(
            forward.median_angle_relative_nucleus_deg,
            float(np.median([sample.angle_relative_nucleus_deg for sample in forward.samples])),
        )
        self.assertIs(forward.curve, forward.curve)
        self.assertGreater(len(forward.curve.polyline()), 2)

    def test_angle_convention_matches_existing_science(self) -> None:
        result = _measure(PATH_13PX, nucleus=NUCLEUS_13PX, spacing_px=5.0)
        sample = result.samples[1]
        expected = existing_angle_relative_to_nucleus_deg(
            sample.local_orientation_deg,
            sample.x_px,
            sample.y_px,
            NUCLEUS_13PX,
        )
        self.assertEqual(sample.angle_relative_nucleus_deg, expected)
        self.assertEqual(
            angle_relative_to_nucleus_deg(
                sample.local_orientation_deg,
                sample.x_px,
                sample.y_px,
                NUCLEUS_13PX,
            ),
            expected,
        )

    def test_curved_unequal_control_spacing_uses_equal_arc_length(self) -> None:
        points = ((2.0, 4.0), (5.0, 14.0), (14.0, 16.0), (22.0, 8.0))
        result = _measure(points, nucleus=(12.0, 2.0), spacing_px=4.0)
        self.assertGreaterEqual(result.sample_count, 3)
        chord_lengths = [
            math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
            for i in range(len(points) - 1)
        ]
        self.assertGreater(max(chord_lengths) - min(chord_lengths), 1.0)
        gaps = np.diff([sample.s_px for sample in result.samples])
        np.testing.assert_allclose(gaps, 4.0, atol=1e-9)
        recovered = []
        for sample in result.samples:
            point = result.curve.point_at_arc_length(sample.s_px)
            recovered.append((float(point[0]), float(point[1])))
            self.assertAlmostEqual(sample.x_px, float(point[0]), places=9)
            self.assertAlmostEqual(sample.y_px, float(point[1]), places=9)
        self.assertEqual(len(recovered), result.sample_count)

    def test_analytic_derivative_matches_numerical_difference(self) -> None:
        points = ((3.0, 5.0), (8.0, 12.0), (16.0, 9.0), (24.0, 18.0))
        curve = build_manual_filament_curve(points, image_shape=IMAGE_SHAPE)
        step = 1e-6
        for segment_index in range(len(curve.segments)):
            for u in (0.15, 0.5, 0.85):
                analytic = curve.derivative_segment(segment_index, u)
                plus = curve.evaluate_segment(segment_index, min(1.0, u + step))
                minus = curve.evaluate_segment(segment_index, max(0.0, u - step))
                numerical = (plus - minus) / (2.0 * step)
                np.testing.assert_allclose(analytic, numerical, atol=2e-5, rtol=2e-5)

    def test_curve_interpolates_control_points_and_is_shared_for_display(self) -> None:
        points = np.array(((4.0, 6.0), (10.0, 14.0), (18.0, 8.0)), dtype=np.float64)
        result = _measure(points, nucleus=(8.0, 2.0), spacing_px=3.0)
        start = result.curve.evaluate_segment(0, 0.0)
        mid = result.curve.evaluate_segment(0, 1.0)
        end = result.curve.evaluate_segment(1, 1.0)
        np.testing.assert_allclose(start, points[0], atol=1e-12)
        np.testing.assert_allclose(mid, points[1], atol=1e-12)
        np.testing.assert_allclose(end, points[2], atol=1e-12)
        polyline = result.curve.polyline(samples_per_segment=8)
        np.testing.assert_allclose(polyline[0], points[0], atol=1e-12)
        np.testing.assert_allclose(polyline[-1], points[-1], atol=1e-12)

    def test_reversal_preserves_median_and_sample_set(self) -> None:
        points = ((3.0, 4.0), (9.0, 11.0), (17.0, 7.0), (25.0, 15.0))
        nucleus = (10.0, 2.0)
        forward = _measure(points, nucleus=nucleus, spacing_px=3.5)
        reverse = _measure(tuple(reversed(points)), nucleus=nucleus, spacing_px=3.5)
        self.assertEqual(forward.sample_count, reverse.sample_count)
        self.assertAlmostEqual(
            forward.median_angle_relative_nucleus_deg,
            reverse.median_angle_relative_nucleus_deg,
            places=8,
        )
        forward_xy = sorted((round(s.x_px, 8), round(s.y_px, 8)) for s in forward.samples)
        reverse_xy = sorted((round(s.x_px, 8), round(s.y_px, 8)) for s in reverse.samples)
        self.assertEqual(forward_xy, reverse_xy)

    def test_arc_length_matches_dense_reference(self) -> None:
        points = ((2.0, 3.0), (7.0, 12.0), (15.0, 6.0), (23.0, 14.0), (28.0, 9.0))
        curve = build_manual_filament_curve(points, image_shape=IMAGE_SHAPE)
        dense = 0.0
        previous = curve.evaluate_segment(0, 0.0)
        for segment_index in range(len(curve.segments)):
            for step in range(1, 2001):
                point = curve.evaluate_segment(segment_index, step / 2000.0)
                dense += float(np.hypot(*(point - previous)))
                previous = point
        self.assertAlmostEqual(curve.arc_length_px, dense, places=5)
        self.assertLess(curve.length_error_px, 1e-6)

    def test_short_path_places_one_centered_sample(self) -> None:
        result = _measure(((4.0, 4.0), (7.0, 4.0)), nucleus=(4.0, 10.0), spacing_px=5.0)
        self.assertEqual(result.sample_count, 1)
        self.assertAlmostEqual(result.arc_length_px, 3.0, places=9)
        self.assertAlmostEqual(result.samples[0].s_px, 1.5, places=9)
        self.assertAlmostEqual(result.samples[0].x_px, 5.5, places=9)
        self.assertEqual(result.valid_angle_count, 1)
        self.assertIsNotNone(result.median_angle_relative_nucleus_deg)

    def test_collinear_multipoint_path_stays_straight(self) -> None:
        points = ((2.0, 8.0), (6.0, 8.0), (11.0, 8.0), (18.0, 8.0))
        result = _measure(points, nucleus=(2.0, 14.0), spacing_px=4.0)
        np.testing.assert_allclose(
            [sample.y_px for sample in result.samples],
            8.0,
            atol=1e-9,
        )
        self.assertAlmostEqual(result.arc_length_px, 16.0, places=8)
        for sample in result.samples:
            self.assertAlmostEqual(abs(sample.local_orientation_deg) % 180.0, 0.0, places=6)

    def test_near_degenerate_short_chords_remain_valid(self) -> None:
        points = ((5.0, 5.0), (5.0 + 1e-6, 5.0), (5.0 + 2e-6, 5.0 + 1e-6))
        result = _measure(points, nucleus=(5.0, 12.0), spacing_px=1.0)
        self.assertEqual(result.sample_count, 1)
        self.assertGreater(result.arc_length_px, 0.0)
        self.assertEqual(result.valid_angle_count, 1)

    def test_mask_is_applied_after_full_curve_sampling(self) -> None:
        mask = np.ones(IMAGE_SHAPE, dtype=bool)
        mask[0, 6:8] = False
        result = _measure(PATH_13PX, nucleus=NUCLEUS_13PX, spacing_px=5.0, mask=mask)
        self.assertEqual(result.sample_count, 3)
        self.assertEqual(len(result.samples), 3)
        self.assertEqual(result.samples[1].exclusion_reason, REASON_MASKED)
        self.assertFalse(result.samples[1].included)
        self.assertIsNone(result.samples[1].angle_relative_nucleus_deg)
        self.assertEqual(result.valid_angle_count, 2)
        self.assertEqual(result.excluded_count, 1)
        remaining = [
            result.samples[0].angle_relative_nucleus_deg,
            result.samples[2].angle_relative_nucleus_deg,
        ]
        self.assertEqual(
            result.median_angle_relative_nucleus_deg, float(np.median(remaining))
        )
        self.assertEqual(result.mask_tie_rule, MASK_NEAREST_CENTER_TIE_RULE)

    def test_mask_nearest_center_tie_uses_lower_index(self) -> None:
        self.assertEqual(nearest_pixel_center(1.5), 1)
        self.assertEqual(nearest_pixel_center(1.5000001), 2)
        mask = np.ones(IMAGE_SHAPE, dtype=bool)
        mask[0, 1] = False
        mask[0, 2] = True
        result = _measure(((0.0, 0.0), (3.0, 0.0)), nucleus=(0.0, 5.0), spacing_px=3.0, mask=mask)
        self.assertEqual(result.sample_count, 1)
        self.assertAlmostEqual(result.samples[0].x_px, 1.5, places=9)
        self.assertEqual(result.samples[0].exclusion_reason, REASON_MASKED)

    def test_all_samples_masked_returns_none_median(self) -> None:
        mask = np.zeros(IMAGE_SHAPE, dtype=bool)
        result = _measure(PATH_13PX, nucleus=NUCLEUS_13PX, spacing_px=5.0, mask=mask)
        self.assertEqual(result.valid_angle_count, 0)
        self.assertEqual(result.excluded_count, 3)
        self.assertIsNone(result.median_angle_relative_nucleus_deg)
        self.assertEqual(len(result.samples), 3)

    def test_micron_spacing_matches_pixel_spacing(self) -> None:
        pixels = _measure(PATH_13PX, nucleus=NUCLEUS_13PX, spacing_px=5.0)
        microns = measure_manual_filament_orientation(
            PATH_13PX,
            image_shape=IMAGE_SHAPE,
            nucleus_xy_px=NUCLEUS_13PX,
            spacing_um=1.325,
            microns_per_pixel=0.265,
        )
        self.assertAlmostEqual(microns.spacing_px, 5.0, places=12)
        self.assertEqual(pixels.sample_count, microns.sample_count)
        np.testing.assert_allclose(
            [sample.x_px for sample in pixels.samples],
            [sample.x_px for sample in microns.samples],
            atol=1e-12,
        )

    def test_translation_preserves_relative_angles(self) -> None:
        points = ((4.0, 6.0), (17.0, 6.0))
        nucleus = (4.0, 11.0)
        original = _measure(points, nucleus=nucleus, spacing_px=5.0)
        shifted_points = tuple((x + 3.0, y + 4.0) for x, y in points)
        shifted = _measure(shifted_points, nucleus=(7.0, 15.0), spacing_px=5.0)
        np.testing.assert_allclose(
            [sample.angle_relative_nucleus_deg for sample in original.samples],
            [sample.angle_relative_nucleus_deg for sample in shifted.samples],
            atol=1e-10,
        )

    def test_rotation_preserves_relative_angles(self) -> None:
        points = ((6.0, 8.0), (19.0, 8.0))
        nucleus = (6.0, 13.0)
        original = _measure(points, nucleus=nucleus, spacing_px=5.0)
        rotated_points, rotated_nucleus = _rotate(
            points, nucleus, degrees=90.0, shift=(20.0, 0.0)
        )
        rotated = _measure(rotated_points, nucleus=rotated_nucleus, spacing_px=5.0)
        np.testing.assert_allclose(
            [sample.angle_relative_nucleus_deg for sample in original.samples],
            [sample.angle_relative_nucleus_deg for sample in rotated.samples],
            atol=1e-9,
        )

    def test_zero_radial_sample_is_skipped(self) -> None:
        result = _measure(((0.0, 0.0), (10.0, 0.0)), nucleus=(5.0, 0.0), spacing_px=10.0)
        self.assertEqual(result.sample_count, 1)
        self.assertAlmostEqual(result.samples[0].x_px, 5.0, places=9)
        self.assertEqual(result.samples[0].exclusion_reason, REASON_ZERO_RADIAL)
        self.assertIsNone(result.median_angle_relative_nucleus_deg)

    def test_crossings_are_allowed(self) -> None:
        points = ((4.0, 4.0), (16.0, 16.0), (4.0, 16.0), (16.0, 4.0))
        result = _measure(points, nucleus=(10.0, 2.0), spacing_px=4.0)
        self.assertGreater(result.sample_count, 1)
        self.assertGreaterEqual(result.valid_angle_count, 1)

    def test_rejects_nonfinite_duplicate_and_out_of_image_geometry(self) -> None:
        with self.assertRaises(InvalidFilamentGeometryError):
            build_manual_filament_curve(
                ((0.0, 0.0), (math.nan, 1.0)), image_shape=IMAGE_SHAPE
            )
        with self.assertRaises(InvalidFilamentGeometryError):
            build_manual_filament_curve(
                ((1.0, 1.0), (1.0, 1.0)), image_shape=IMAGE_SHAPE
            )
        with self.assertRaises(InvalidFilamentGeometryError):
            build_manual_filament_curve(
                ((0.0, 0.0), (40.0, 0.0)), image_shape=IMAGE_SHAPE
            )
        with self.assertRaises(InvalidFilamentGeometryError):
            _measure(PATH_13PX, nucleus=(math.inf, 5.0), spacing_px=5.0)
        with self.assertRaises(InvalidFilamentGeometryError):
            resolve_spacing_px(spacing_px=0.0)
        with self.assertRaises(InvalidFilamentGeometryError):
            resolve_spacing_px(spacing_um=1.0, microns_per_pixel=-0.2)
        with self.assertRaises(InvalidFilamentGeometryError):
            resolve_spacing_px(spacing_px=5.0, spacing_um=1.0)

    def test_rejects_cubic_extremum_outside_image(self) -> None:
        points = ((0.2, 5.0), (4.0, 5.0), (4.2, 1.2), (8.0, 1.2))
        build_manual_filament_curve(points, image_shape=(8, 12))
        with self.assertRaises(InvalidFilamentGeometryError):
            build_manual_filament_curve(points, image_shape=(6, 12))

    def test_rejects_huge_sample_counts(self) -> None:
        with self.assertRaises(SampleCountLimitError):
            _measure(PATH_13PX, nucleus=NUCLEUS_13PX, spacing_px=1e-8)

    def test_reference_trace_median_reversal_and_single_inversion(self) -> None:
        points = ((10.0, 20.0), (30.0, 80.0), (90.0, 130.0), (145.0, 140.0), (160.0, 205.0))
        forward = measure_manual_filament_orientation(
            points,
            image_shape=(300, 300),
            nucleus_xy_px=(0.0, 5.0),
            spacing_px=5.0,
        )
        reverse = measure_manual_filament_orientation(
            tuple(reversed(points)),
            image_shape=(300, 300),
            nucleus_xy_px=(0.0, 5.0),
            spacing_px=5.0,
        )
        self.assertEqual(forward.sample_count, 54)
        self.assertEqual(reverse.sample_count, 54)
        self.assertAlmostEqual(
            forward.median_angle_relative_nucleus_deg, 23.68968375438668, places=12
        )
        self.assertAlmostEqual(
            reverse.median_angle_relative_nucleus_deg,
            forward.median_angle_relative_nucleus_deg,
            places=12,
        )
        sample = forward.samples[10]
        point, tangent = forward.curve.sample_at_arc_length(sample.s_px)
        np.testing.assert_allclose(point, (sample.x_px, sample.y_px), atol=1e-12)
        self.assertIsNotNone(sample.tangent_xy)
        assert sample.tangent_xy is not None
        np.testing.assert_allclose(tangent, sample.tangent_xy, atol=1e-12)

    def test_integer_length_ratio_snaps_within_integration_error(self) -> None:
        result = _measure(((1.0, 1.0), (16.0, 1.0)), nucleus=(1.0, 8.0), spacing_px=5.0)
        self.assertEqual(result.sample_count, 3)
        np.testing.assert_allclose(
            [sample.s_px for sample in result.samples],
            (2.5, 7.5, 12.5),
            atol=1e-9,
        )


class ManualFilamentConvergenceGuardTests(unittest.TestCase):
    def test_convergence_error_type_is_explicit(self) -> None:
        self.assertTrue(issubclass(ArcLengthConvergenceError, ValueError))


if __name__ == "__main__":
    unittest.main()
