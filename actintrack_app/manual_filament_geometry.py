"""Manual open-path filament geometry and nucleus-relative orientation.

Pure NumPy geometry. Does not read images, persist results, or draw UI.
Pixel coordinates are source pixel centers in float64. Optional masks use the
same pixel-center coordinates and are applied only after full-curve sampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MASK_NEAREST_CENTER_TIE_RULE = (
    "Nearest pixel center; an exact halfway tie resolves to the lower index."
)

REASON_MASKED = "Sample is outside the boolean mask."
REASON_MASK_CENTER_OUTSIDE = "Nearest mask center is outside the image."
REASON_ZERO_RADIAL = "Radial direction is undefined at the nucleus center."
REASON_UNDEFINED_TANGENT = "Curve tangent is undefined."

_ZERO_LENGTH = 0.0
_TANGENT_EPS = 1e-15
_IMAGE_EPS = 1e-9
_LENGTH_ABS_TOL = 1e-10
_LENGTH_REL_TOL = 1e-10
_INVERT_ABS_TOL = 1e-12
_INVERT_U_TOL = 1e-12
_MAX_QUAD_DEPTH = 16
_MAX_INVERT_ITERS = 80
_MAX_SAMPLE_COUNT = 1_000_000
_LENGTH_TABLE_BINS = 64
_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(8)


class ManualFilamentGeometryError(ValueError):
    """Base error for manual filament geometry."""


class InvalidFilamentGeometryError(ManualFilamentGeometryError):
    """Input path, spacing, nucleus, mask, or image geometry is invalid."""


class ArcLengthConvergenceError(ManualFilamentGeometryError):
    """Arc-length quadrature or inversion failed to converge."""


class SampleCountLimitError(ManualFilamentGeometryError):
    """Requested sample count exceeds the guarded maximum."""


@dataclass(frozen=True)
class ManualFilamentSample:
    """One arc-length sample on a manual filament."""

    sample_index: int
    s_px: float
    x_px: float
    y_px: float
    tangent_xy: tuple[float, float] | None
    local_orientation_deg: float | None
    angle_relative_nucleus_deg: float | None
    included: bool
    exclusion_reason: str = ""


@dataclass(frozen=True)
class ManualFilamentOrientationResult:
    """Sampled manual-filament orientation with preserved exclusions."""

    curve: "ManualFilamentCurve"
    arc_length_px: float
    spacing_px: float
    sample_count: int
    samples: tuple[ManualFilamentSample, ...]
    valid_angle_count: int
    excluded_count: int
    median_angle_relative_nucleus_deg: float | None
    mask_tie_rule: str = MASK_NEAREST_CENTER_TIE_RULE


@dataclass(frozen=True)
class _HermiteSegment:
    p0: np.ndarray
    m0: np.ndarray
    p1: np.ndarray
    m1: np.ndarray
    arc_length_px: float
    length_error_px: float
    cumulative_start_px: float
    table_u: np.ndarray
    table_s: np.ndarray
    straight: bool = False
    linear: bool = False


class ManualFilamentCurve:
    """Open interpolating curve shared by measurement and later display."""

    def __init__(
        self,
        points_xy: np.ndarray,
        segments: tuple[_HermiteSegment, ...],
        image_shape: tuple[int, int],
        arc_length_px: float,
        length_error_px: float,
    ) -> None:
        self.points_xy = points_xy
        self.segments = segments
        self.image_shape = image_shape
        self.arc_length_px = float(arc_length_px)
        self.length_error_px = float(length_error_px)

    def evaluate_segment(self, segment_index: int, u: float) -> np.ndarray:
        segment = self.segments[int(segment_index)]
        return _hermite(segment.p0, segment.m0, segment.p1, segment.m1, float(u))

    def derivative_segment(self, segment_index: int, u: float) -> np.ndarray:
        segment = self.segments[int(segment_index)]
        return _hermite_derivative(
            segment.p0, segment.m0, segment.p1, segment.m1, float(u)
        )

    def point_at_arc_length(self, s_px: float) -> np.ndarray:
        point, _tangent = self.sample_at_arc_length(s_px)
        return point

    def tangent_at_arc_length(self, s_px: float) -> np.ndarray:
        _point, tangent = self.sample_at_arc_length(s_px)
        return tangent

    def sample_at_arc_length(self, s_px: float) -> tuple[np.ndarray, np.ndarray]:
        """Invert arc length once and return both position and analytic tangent."""
        segment_index, u = self._segment_parameter_at_arc_length(s_px)
        return (
            self.evaluate_segment(segment_index, u),
            self.derivative_segment(segment_index, u),
        )

    def polyline(self, samples_per_segment: int = 16) -> np.ndarray:
        """Return display vertices along the same curve used for measurement."""
        count = max(2, int(samples_per_segment))
        vertices: list[np.ndarray] = []
        for index, _segment in enumerate(self.segments):
            us = np.linspace(0.0, 1.0, count, dtype=np.float64)
            if index:
                us = us[1:]
            for u in us:
                vertices.append(self.evaluate_segment(index, float(u)))
        return np.vstack(vertices)

    def _segment_parameter_at_arc_length(self, s_px: float) -> tuple[int, float]:
        target = float(s_px)
        if not math.isfinite(target):
            raise InvalidFilamentGeometryError("Arc-length position must be finite.")
        length = self.arc_length_px
        if target <= 0.0:
            return 0, 0.0
        if target >= length:
            return len(self.segments) - 1, 1.0
        for index, segment in enumerate(self.segments):
            start = segment.cumulative_start_px
            end = start + segment.arc_length_px
            if target <= end or index == len(self.segments) - 1:
                local = target - start
                u = _invert_segment_arc_length(segment, local)
                return index, u
        return len(self.segments) - 1, 1.0


def resolve_spacing_px(
    *,
    spacing_px: float | None = None,
    spacing_um: float | None = None,
    microns_per_pixel: float | None = None,
) -> float:
    """Return positive finite spacing in pixels. No default is applied."""
    has_px = spacing_px is not None
    has_um = spacing_um is not None
    if has_px == has_um:
        raise InvalidFilamentGeometryError(
            "Provide exactly one of spacing_px or spacing_um."
        )
    if has_px:
        return _positive_finite(spacing_px, label="spacing_px")
    mpp = _positive_finite(microns_per_pixel, label="microns_per_pixel")
    spacing = _positive_finite(spacing_um, label="spacing_um")
    return spacing / mpp


def nearest_pixel_center(value: float) -> int:
    """Nearest integer pixel center; halfway ties resolve to the lower index."""
    number = float(value)
    lower = math.floor(number)
    frac = number - lower
    if frac > 0.5:
        return int(lower + 1)
    return int(lower)


def build_manual_filament_curve(
    points_xy,
    *,
    image_shape: tuple[int, int],
) -> ManualFilamentCurve:
    """Build the open straight or centripetal Catmull-Rom curve."""
    height, width = _validated_image_shape(image_shape)
    points = _validated_points(points_xy)
    _reject_out_of_image_points(points, height=height, width=width)
    segments = _build_segments(points)
    _reject_curve_outside_image(segments, height=height, width=width)
    measured: list[_HermiteSegment] = []
    cumulative = 0.0
    total_error = 0.0
    for segment in segments:
        length, error, table_u, table_s = _measure_segment(segment)
        measured.append(
            _HermiteSegment(
                p0=segment.p0,
                m0=segment.m0,
                p1=segment.p1,
                m1=segment.m1,
                arc_length_px=length,
                length_error_px=error,
                cumulative_start_px=cumulative,
                table_u=table_u,
                table_s=table_s,
                straight=segment.straight,
                linear=segment.linear,
            )
        )
        cumulative += length
        total_error += error
    if not math.isfinite(cumulative) or cumulative <= _ZERO_LENGTH:
        raise InvalidFilamentGeometryError("Filament arc length must be positive.")
    return ManualFilamentCurve(
        points_xy=points,
        segments=tuple(measured),
        image_shape=(height, width),
        arc_length_px=cumulative,
        length_error_px=total_error,
    )


def measure_manual_filament_orientation(
    points_xy,
    *,
    image_shape: tuple[int, int],
    nucleus_xy_px: tuple[float, float],
    spacing_px: float | None = None,
    spacing_um: float | None = None,
    microns_per_pixel: float | None = None,
    valid_mask: np.ndarray | None = None,
) -> ManualFilamentOrientationResult:
    """Sample one manual filament and compute nucleus-relative orientation."""
    spacing = resolve_spacing_px(
        spacing_px=spacing_px,
        spacing_um=spacing_um,
        microns_per_pixel=microns_per_pixel,
    )
    nucleus = _validated_nucleus(nucleus_xy_px)
    curve = build_manual_filament_curve(points_xy, image_shape=image_shape)
    mask = _validated_mask(valid_mask, image_shape=curve.image_shape)
    sample_count = _sample_count(
        curve.arc_length_px, spacing, curve.length_error_px
    )
    samples = _sample_curve(
        curve,
        sample_count=sample_count,
        spacing_px=spacing,
        nucleus_xy_px=nucleus,
        valid_mask=mask,
    )
    valid_angles = [
        sample.angle_relative_nucleus_deg
        for sample in samples
        if sample.included and sample.angle_relative_nucleus_deg is not None
    ]
    median = float(np.median(valid_angles)) if valid_angles else None
    excluded = sum(1 for sample in samples if not sample.included)
    return ManualFilamentOrientationResult(
        curve=curve,
        arc_length_px=curve.arc_length_px,
        spacing_px=spacing,
        sample_count=sample_count,
        samples=samples,
        valid_angle_count=len(valid_angles),
        excluded_count=excluded,
        median_angle_relative_nucleus_deg=median,
    )


def _positive_finite(value: float | None, *, label: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise InvalidFilamentGeometryError(f"{label} must be a finite number.") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise InvalidFilamentGeometryError(f"{label} must be positive and finite.")
    return number


def _validated_image_shape(image_shape: tuple[int, int]) -> tuple[int, int]:
    try:
        height = int(image_shape[0])
        width = int(image_shape[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise InvalidFilamentGeometryError(
            "image_shape must be (height, width)."
        ) from exc
    if height <= 0 or width <= 0:
        raise InvalidFilamentGeometryError("image_shape must be positive.")
    return height, width


def _validated_points(points_xy) -> np.ndarray:
    try:
        points = np.asarray(points_xy, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidFilamentGeometryError(
            "Filament points must be a finite (N, 2) array."
        ) from exc
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 2:
        raise InvalidFilamentGeometryError(
            "An open filament path needs at least two (x, y) points."
        )
    if not np.isfinite(points).all():
        raise InvalidFilamentGeometryError("Filament points must be finite.")
    deltas = np.diff(points, axis=0)
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    if np.any(lengths <= _ZERO_LENGTH):
        raise InvalidFilamentGeometryError(
            "Consecutive filament points must be distinct."
        )
    return points


def _validated_nucleus(nucleus_xy_px: tuple[float, float]) -> tuple[float, float]:
    try:
        x = float(nucleus_xy_px[0])
        y = float(nucleus_xy_px[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise InvalidFilamentGeometryError("Nucleus coordinates must be finite.") from exc
    if not math.isfinite(x) or not math.isfinite(y):
        raise InvalidFilamentGeometryError("Nucleus coordinates must be finite.")
    return x, y


def _validated_mask(
    valid_mask: np.ndarray | None,
    *,
    image_shape: tuple[int, int],
) -> np.ndarray | None:
    if valid_mask is None:
        return None
    mask = np.asarray(valid_mask)
    if mask.ndim != 2 or mask.shape != image_shape:
        raise InvalidFilamentGeometryError(
            "valid_mask must be a 2D array matching image_shape."
        )
    return mask.astype(bool, copy=False)


def _reject_out_of_image_points(
    points: np.ndarray, *, height: int, width: int
) -> None:
    xs = points[:, 0]
    ys = points[:, 1]
    if (
        np.any(xs < -_IMAGE_EPS)
        or np.any(xs > (width - 1) + _IMAGE_EPS)
        or np.any(ys < -_IMAGE_EPS)
        or np.any(ys > (height - 1) + _IMAGE_EPS)
    ):
        raise InvalidFilamentGeometryError(
            "Filament geometry is outside the image pixel-center bounds."
        )


def _reflected_endpoint_neighbors(points: np.ndarray) -> np.ndarray:
    first = 2.0 * points[0] - points[1]
    last = 2.0 * points[-1] - points[-2]
    return np.vstack((first, points, last))


def _centripetal_tangents(padded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = padded.shape[0] - 3
    m_start = np.zeros((count, 2), dtype=np.float64)
    m_end = np.zeros((count, 2), dtype=np.float64)
    for i in range(count):
        a_pt = padded[i]
        b_pt = padded[i + 1]
        c_pt = padded[i + 2]
        d_pt = padded[i + 3]
        ab = float(np.hypot(*(b_pt - a_pt)))
        bc = float(np.hypot(*(c_pt - b_pt)))
        cd = float(np.hypot(*(d_pt - c_pt)))
        if ab <= _ZERO_LENGTH or bc <= _ZERO_LENGTH or cd <= _ZERO_LENGTH:
            raise InvalidFilamentGeometryError(
                "Centripetal Catmull-Rom chords must be positive."
            )
        a = math.sqrt(ab)
        b = math.sqrt(bc)
        c = math.sqrt(cd)
        v_ab = (b_pt - a_pt) / a
        v_bc = (c_pt - b_pt) / b
        v_cd = (d_pt - c_pt) / c
        m_start[i] = b * (b * v_ab + a * v_bc) / (a + b)
        m_end[i] = b * (c * v_bc + b * v_cd) / (b + c)
    return m_start, m_end


def _build_segments(points: np.ndarray) -> tuple[_HermiteSegment, ...]:
    if points.shape[0] == 2:
        delta = points[1] - points[0]
        empty_u = np.zeros(0, dtype=np.float64)
        empty_s = np.zeros(0, dtype=np.float64)
        segment = _HermiteSegment(
            p0=points[0].copy(),
            m0=delta.copy(),
            p1=points[1].copy(),
            m1=delta.copy(),
            arc_length_px=0.0,
            length_error_px=0.0,
            cumulative_start_px=0.0,
            table_u=empty_u,
            table_s=empty_s,
            straight=True,
            linear=True,
        )
        return (segment,)
    padded = _reflected_endpoint_neighbors(points)
    m_start, m_end = _centripetal_tangents(padded)
    segments = []
    for i in range(points.shape[0] - 1):
        segments.append(
            _HermiteSegment(
                p0=points[i].copy(),
                m0=m_start[i].copy(),
                p1=points[i + 1].copy(),
                m1=m_end[i].copy(),
                arc_length_px=0.0,
                length_error_px=0.0,
                cumulative_start_px=0.0,
                table_u=np.zeros(0, dtype=np.float64),
                table_s=np.zeros(0, dtype=np.float64),
                straight=_segment_is_straight(points[i], m_start[i], points[i + 1], m_end[i]),
                linear=_segment_is_linear(points[i], m_start[i], points[i + 1], m_end[i]),
            )
        )
    return tuple(segments)


def _hermite(
    p0: np.ndarray,
    m0: np.ndarray,
    p1: np.ndarray,
    m1: np.ndarray,
    u: float,
) -> np.ndarray:
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def _hermite_derivative(
    p0: np.ndarray,
    m0: np.ndarray,
    p1: np.ndarray,
    m1: np.ndarray,
    u: float,
) -> np.ndarray:
    u2 = u * u
    dh00 = 6.0 * u2 - 6.0 * u
    dh10 = 3.0 * u2 - 4.0 * u + 1.0
    dh01 = -6.0 * u2 + 6.0 * u
    dh11 = 3.0 * u2 - 2.0 * u
    return dh00 * p0 + dh10 * m0 + dh01 * p1 + dh11 * m1


def _segment_is_linear(
    p0: np.ndarray, m0: np.ndarray, p1: np.ndarray, m1: np.ndarray
) -> bool:
    chord = p1 - p0
    return bool(np.allclose(m0, chord, rtol=0.0, atol=1e-12) and np.allclose(m1, chord, rtol=0.0, atol=1e-12))


def _segment_is_straight(
    p0: np.ndarray, m0: np.ndarray, p1: np.ndarray, m1: np.ndarray
) -> bool:
    chord = p1 - p0
    length = float(np.hypot(chord[0], chord[1]))
    if length <= _ZERO_LENGTH:
        return False
    direction = chord / length
    if abs(float(m0[0] * direction[1] - m0[1] * direction[0])) > 1e-12:
        return False
    if abs(float(m1[0] * direction[1] - m1[1] * direction[0])) > 1e-12:
        return False
    if float(m0 @ direction) <= 0.0 or float(m1 @ direction) <= 0.0:
        return False
    return True


def _hermite_derivatives(
    p0: np.ndarray,
    m0: np.ndarray,
    p1: np.ndarray,
    m1: np.ndarray,
    us: np.ndarray,
) -> np.ndarray:
    values = np.asarray(us, dtype=np.float64)
    u2 = values * values
    dh00 = 6.0 * u2 - 6.0 * values
    dh10 = 3.0 * u2 - 4.0 * values + 1.0
    dh01 = -6.0 * u2 + 6.0 * values
    dh11 = 3.0 * u2 - 2.0 * values
    return (
        dh00[:, None] * p0
        + dh10[:, None] * m0
        + dh01[:, None] * p1
        + dh11[:, None] * m1
    )


def _point_outside_image(
    point: np.ndarray, *, height: int, width: int
) -> bool:
    x = float(point[0])
    y = float(point[1])
    return (
        x < -_IMAGE_EPS
        or x > (width - 1) + _IMAGE_EPS
        or y < -_IMAGE_EPS
        or y > (height - 1) + _IMAGE_EPS
    )


def _cubic_extrema_parameters(p0: float, m0: float, p1: float, m1: float) -> list[float]:
    # p(u) = a u^3 + b u^2 + c u + d
    a = 2.0 * p0 + m0 - 2.0 * p1 + m1
    b = -3.0 * p0 - 2.0 * m0 + 3.0 * p1 - m1
    c = m0
    # p'(u) = 3a u^2 + 2b u + c
    qa = 3.0 * a
    qb = 2.0 * b
    qc = c
    roots: list[float] = []
    if abs(qa) <= 1e-18:
        if abs(qb) > 1e-18:
            u = -qc / qb
            if 0.0 < u < 1.0:
                roots.append(float(u))
        return roots
    discriminant = qb * qb - 4.0 * qa * qc
    if discriminant < 0.0:
        return roots
    sqrt_disc = math.sqrt(max(0.0, discriminant))
    for sign in (-1.0, 1.0):
        u = (-qb + sign * sqrt_disc) / (2.0 * qa)
        if 0.0 < u < 1.0:
            roots.append(float(u))
    return roots


def _reject_curve_outside_image(
    segments: tuple[_HermiteSegment, ...],
    *,
    height: int,
    width: int,
) -> None:
    for segment in segments:
        candidates = [0.0, 1.0]
        candidates.extend(
            _cubic_extrema_parameters(
                float(segment.p0[0]),
                float(segment.m0[0]),
                float(segment.p1[0]),
                float(segment.m1[0]),
            )
        )
        candidates.extend(
            _cubic_extrema_parameters(
                float(segment.p0[1]),
                float(segment.m0[1]),
                float(segment.p1[1]),
                float(segment.m1[1]),
            )
        )
        for u in candidates:
            point = _hermite(segment.p0, segment.m0, segment.p1, segment.m1, u)
            if _point_outside_image(point, height=height, width=width):
                raise InvalidFilamentGeometryError(
                    "Filament curve leaves the image, including a cubic extremum."
                )


def _speeds(segment: _HermiteSegment, us: np.ndarray) -> np.ndarray:
    derivatives = _hermite_derivatives(
        segment.p0, segment.m0, segment.p1, segment.m1, us
    )
    speeds = np.hypot(derivatives[:, 0], derivatives[:, 1])
    if not np.isfinite(speeds).all():
        raise ArcLengthConvergenceError("Curve speed is not finite.")
    return speeds


def _gauss_integral(segment: _HermiteSegment, u0: float, u1: float) -> float:
    half = 0.5 * (u1 - u0)
    mid = 0.5 * (u1 + u0)
    nodes = mid + half * _GAUSS_NODES
    return float(np.dot(_GAUSS_WEIGHTS, _speeds(segment, nodes)) * half)


def _gauss_integrals(
    segment: _HermiteSegment, u0: np.ndarray, u1: np.ndarray
) -> np.ndarray:
    half = 0.5 * (u1 - u0)
    mid = 0.5 * (u1 + u0)
    nodes = mid[:, None] + half[:, None] * _GAUSS_NODES[None, :]
    speeds = _speeds(segment, nodes.reshape(-1)).reshape(nodes.shape)
    return (speeds * _GAUSS_WEIGHTS[None, :]).sum(axis=1) * half


def _adaptive_length(
    segment: _HermiteSegment,
    u0: float,
    u1: float,
    whole: float,
    depth: int,
) -> tuple[float, float]:
    mid = 0.5 * (u0 + u1)
    left = _gauss_integral(segment, u0, mid)
    right = _gauss_integral(segment, mid, u1)
    combined = left + right
    error = abs(combined - whole)
    tolerance = _LENGTH_ABS_TOL + _LENGTH_REL_TOL * abs(combined)
    if error <= tolerance:
        return combined, error
    if depth >= _MAX_QUAD_DEPTH:
        raise ArcLengthConvergenceError(
            "Arc-length quadrature did not converge within the bounded depth."
        )
    left_len, left_err = _adaptive_length(segment, u0, mid, left, depth + 1)
    right_len, right_err = _adaptive_length(segment, mid, u1, right, depth + 1)
    return left_len + right_len, left_err + right_err


def _interval_length(
    segment: _HermiteSegment, u0: float, u1: float
) -> tuple[float, float]:
    if u1 <= u0:
        return 0.0, 0.0
    whole = _gauss_integral(segment, u0, u1)
    return _adaptive_length(segment, u0, u1, whole, 0)


def _straight_length(segment: _HermiteSegment) -> float:
    return float(np.hypot(*(segment.p1 - segment.p0)))


def _measure_segment(
    segment: _HermiteSegment,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    table_u = np.linspace(0.0, 1.0, _LENGTH_TABLE_BINS + 1, dtype=np.float64)
    if segment.straight:
        total = _straight_length(segment)
        table_s = _straight_table_lengths(segment, table_u)
        if not math.isfinite(total) or total < 0.0:
            raise ArcLengthConvergenceError("Segment arc length is invalid.")
        return total, 0.0, table_u, table_s

    left = table_u[:-1]
    right = table_u[1:]
    mid = 0.5 * (left + right)
    whole = _gauss_integrals(segment, left, right)
    first = _gauss_integrals(segment, left, mid)
    second = _gauss_integrals(segment, mid, right)
    combined = first + second
    errors = np.abs(combined - whole)
    tolerances = _LENGTH_ABS_TOL + _LENGTH_REL_TOL * np.abs(combined)
    table_s = np.zeros(_LENGTH_TABLE_BINS + 1, dtype=np.float64)
    total_error = 0.0
    for index in range(_LENGTH_TABLE_BINS):
        if float(errors[index]) <= float(tolerances[index]):
            length = float(combined[index])
            error = float(errors[index])
        else:
            length, error = _adaptive_length(
                segment,
                float(left[index]),
                float(right[index]),
                float(whole[index]),
                0,
            )
        table_s[index + 1] = table_s[index] + length
        total_error += error
    total = float(table_s[-1])
    if not math.isfinite(total) or total < 0.0:
        raise ArcLengthConvergenceError("Segment arc length is invalid.")
    return total, total_error, table_u, table_s


def _straight_table_lengths(segment: _HermiteSegment, table_u: np.ndarray) -> np.ndarray:
    direction = segment.p1 - segment.p0
    length = float(np.hypot(direction[0], direction[1]))
    if segment.linear:
        return table_u * length
    unit = direction / length
    table_s = np.zeros(table_u.shape[0], dtype=np.float64)
    for index, u in enumerate(table_u):
        point = _hermite(segment.p0, segment.m0, segment.p1, segment.m1, float(u))
        table_s[index] = float((point - segment.p0) @ unit)
    table_s[0] = 0.0
    table_s[-1] = length
    return table_s


def _straight_progress(segment: _HermiteSegment, u: float) -> float:
    if segment.linear:
        return float(u) * segment.arc_length_px
    direction = segment.p1 - segment.p0
    length = segment.arc_length_px
    point = _hermite(segment.p0, segment.m0, segment.p1, segment.m1, float(u))
    return float((point - segment.p0) @ (direction / length))


def _straight_speed(segment: _HermiteSegment, u: float) -> float:
    if segment.linear:
        return segment.arc_length_px
    direction = segment.p1 - segment.p0
    tangent = _hermite_derivative(segment.p0, segment.m0, segment.p1, segment.m1, float(u))
    return float(tangent @ (direction / segment.arc_length_px))


def _length_to_u(segment: _HermiteSegment, u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return segment.arc_length_px
    if segment.straight:
        return _straight_progress(segment, u)
    table_u = segment.table_u
    table_s = segment.table_s
    index = int(np.searchsorted(table_u, u, side="right") - 1)
    index = min(max(index, 0), int(table_u.size) - 2)
    base_u = float(table_u[index])
    base_s = float(table_s[index])
    if u <= base_u:
        return base_s
    extra, _error = _interval_length(segment, base_u, float(u))
    return base_s + extra


def _invert_segment_arc_length(segment: _HermiteSegment, local_s: float) -> float:
    target = float(local_s)
    if target <= 0.0:
        return 0.0
    if target >= segment.arc_length_px:
        return 1.0
    if segment.linear:
        return target / segment.arc_length_px
    table_s = segment.table_s
    table_u = segment.table_u
    if table_s.size < 2:
        raise ArcLengthConvergenceError("Arc-length table is missing.")
    index = int(np.searchsorted(table_s, target, side="left"))
    index = min(max(index, 1), int(table_s.size) - 1)
    lo_u = float(table_u[index - 1])
    hi_u = float(table_u[index])
    lo_s = float(table_s[index - 1])
    hi_s = float(table_s[index])
    if abs(lo_s - target) <= _INVERT_ABS_TOL:
        return lo_u
    if abs(hi_s - target) <= _INVERT_ABS_TOL:
        return hi_u
    span = hi_s - lo_s
    guess = lo_u if span <= 0.0 else lo_u + (hi_u - lo_u) * ((target - lo_s) / span)
    u = min(max(guess, lo_u), hi_u)
    for _ in range(_MAX_INVERT_ITERS):
        current_s = _length_to_u(segment, u)
        error = current_s - target
        if abs(error) <= _INVERT_ABS_TOL or (hi_u - lo_u) <= _INVERT_U_TOL:
            return u
        if error < 0.0:
            lo_u = u
            lo_s = current_s
        else:
            hi_u = u
            hi_s = current_s
        speed = (
            _straight_speed(segment, u)
            if segment.straight
            else float(
                np.hypot(
                    *_hermite_derivative(
                        segment.p0, segment.m0, segment.p1, segment.m1, u
                    )
                )
            )
        )
        if speed > _TANGENT_EPS:
            candidate = u - error / speed
            if lo_u < candidate < hi_u:
                u = candidate
                continue
        u = 0.5 * (lo_u + hi_u)
    raise ArcLengthConvergenceError(
        "Arc-length inversion did not converge within the bounded search."
    )


def _sample_count(length_px: float, spacing_px: float, length_error_px: float) -> int:
    ratio = float(length_px) / float(spacing_px)
    nearest = int(math.floor(ratio + 0.5))
    snap_tol = max(float(length_error_px) / float(spacing_px), 1e-12)
    if nearest >= 1 and abs(ratio - nearest) <= snap_tol:
        count = nearest
    else:
        count = max(1, int(math.ceil(ratio - 1e-15)))
    if count > _MAX_SAMPLE_COUNT:
        raise SampleCountLimitError(
            f"Sample count {count} exceeds the guarded maximum {_MAX_SAMPLE_COUNT}."
        )
    return count


def _sample_positions(length_px: float, spacing_px: float, count: int) -> np.ndarray:
    indices = np.arange(count, dtype=np.float64)
    return (
        0.5 * float(length_px)
        + (indices - 0.5 * (count - 1)) * float(spacing_px)
    )


def angle_relative_to_nucleus_deg(
    local_orientation_deg: float,
    x_px: float,
    y_px: float,
    nucleus_xy_px: tuple[float, float],
) -> float:
    """Same 0–90° axial convention as orientation_research.angle_relative_to_nucleus_deg."""
    radial_x = float(x_px) - float(nucleus_xy_px[0])
    radial_y = float(y_px) - float(nucleus_xy_px[1])
    radial_norm = float(np.hypot(radial_x, radial_y))
    if radial_norm <= 1e-12:
        raise ValueError("Orientation is undefined at the nucleus center.")
    theta = np.deg2rad(float(local_orientation_deg))
    filament = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
    radial = np.array([radial_x, radial_y], dtype=np.float64) / radial_norm
    return float(np.degrees(np.arccos(np.clip(abs(float(filament @ radial)), 0.0, 1.0))))


def _local_orientation_deg(tangent: np.ndarray) -> float | None:
    dx = float(tangent[0])
    dy = float(tangent[1])
    if not math.isfinite(dx) or not math.isfinite(dy):
        return None
    if math.hypot(dx, dy) <= _TANGENT_EPS:
        return None
    return float(np.degrees(np.arctan2(dy, dx)))


def _sample_curve(
    curve: ManualFilamentCurve,
    *,
    sample_count: int,
    spacing_px: float,
    nucleus_xy_px: tuple[float, float],
    valid_mask: np.ndarray | None,
) -> tuple[ManualFilamentSample, ...]:
    positions = _sample_positions(curve.arc_length_px, spacing_px, sample_count)
    height, width = curve.image_shape
    samples: list[ManualFilamentSample] = []
    for index, s_px in enumerate(positions):
        point, tangent = curve.sample_at_arc_length(float(s_px))
        x = float(point[0])
        y = float(point[1])
        tangent_xy: tuple[float, float] | None
        local_deg = _local_orientation_deg(tangent)
        if local_deg is None:
            tangent_xy = None
        else:
            tangent_xy = (float(tangent[0]), float(tangent[1]))
        exclusion = ""
        angle = None
        if valid_mask is not None:
            ix = nearest_pixel_center(x)
            iy = nearest_pixel_center(y)
            if ix < 0 or iy < 0 or ix >= width or iy >= height:
                exclusion = REASON_MASK_CENTER_OUTSIDE
            elif not bool(valid_mask[iy, ix]):
                exclusion = REASON_MASKED
        if not exclusion:
            radial = math.hypot(x - nucleus_xy_px[0], y - nucleus_xy_px[1])
            if radial <= 1e-12:
                exclusion = REASON_ZERO_RADIAL
            elif local_deg is None:
                exclusion = REASON_UNDEFINED_TANGENT
            else:
                angle = float(
                    angle_relative_to_nucleus_deg(
                        local_deg, x, y, nucleus_xy_px
                    )
                )
        samples.append(
            ManualFilamentSample(
                sample_index=index,
                s_px=float(s_px),
                x_px=x,
                y_px=y,
                tangent_xy=tangent_xy,
                local_orientation_deg=local_deg,
                angle_relative_nucleus_deg=angle,
                included=not exclusion,
                exclusion_reason=exclusion,
            )
        )
    return tuple(samples)
