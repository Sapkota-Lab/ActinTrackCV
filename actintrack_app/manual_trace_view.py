"""Display mapping and VO-3 curve vertices for the manual trace editor.

Widget coordinates stay in canvas space. Stored geometry remains raw
pixel-center float64. This module does not measure orientation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from actintrack_app.manual_filament_geometry import (
    InvalidFilamentGeometryError,
    build_manual_filament_curve,
)
from actintrack_app.orientation import (
    OrientationState,
    oriented_point_to_raw,
    raw_point_to_oriented,
)


@dataclass(frozen=True)
class LetterboxView:
    """Fit/zoom letterbox from oriented image pixels to widget pixels."""

    image_width: int
    image_height: int
    widget_width: int
    widget_height: int
    scale: float
    offset_x: float
    offset_y: float

    @classmethod
    def fit(
        cls,
        *,
        image_width: int,
        image_height: int,
        widget_width: int,
        widget_height: int,
        zoom: float = 1.0,
        pan_x: float = 0.0,
        pan_y: float = 0.0,
    ) -> "LetterboxView":
        width = max(1, int(image_width))
        height = max(1, int(image_height))
        view_w = max(1, int(widget_width))
        view_h = max(1, int(widget_height))
        fit = min(view_w / width, view_h / height)
        scale = max(1e-6, float(fit) * max(1e-6, float(zoom)))
        disp_w = width * scale
        disp_h = height * scale
        return cls(
            image_width=width,
            image_height=height,
            widget_width=view_w,
            widget_height=view_h,
            scale=scale,
            offset_x=(view_w - disp_w) / 2.0 + float(pan_x),
            offset_y=(view_h - disp_h) / 2.0 + float(pan_y),
        )

    def widget_to_oriented(self, wx: float, wy: float) -> tuple[float, float] | None:
        """Map a widget point to an oriented pixel-center coordinate."""
        px = (float(wx) - self.offset_x) / self.scale - 0.5
        py = (float(wy) - self.offset_y) / self.scale - 0.5
        if (
            px < -0.5
            or py < -0.5
            or px > (self.image_width - 0.5)
            or py > (self.image_height - 0.5)
        ):
            return None
        return (
            min(max(px, 0.0), float(self.image_width - 1)),
            min(max(py, 0.0), float(self.image_height - 1)),
        )

    def oriented_to_widget(self, x: float, y: float) -> tuple[float, float]:
        return (
            self.offset_x + (float(x) + 0.5) * self.scale,
            self.offset_y + (float(y) + 0.5) * self.scale,
        )


def raw_to_oriented_points(
    points: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    *,
    raw_width: int,
    raw_height: int,
    orientation: OrientationState,
) -> tuple[tuple[float, float], ...]:
    mapped: list[tuple[float, float]] = []
    for x, y in points:
        mapped.append(
            raw_point_to_oriented(
                float(x),
                float(y),
                raw_width=raw_width,
                raw_height=raw_height,
                state=orientation,
            )
        )
    return tuple(mapped)


def oriented_to_raw_point(
    x: float,
    y: float,
    *,
    raw_width: int,
    raw_height: int,
    orientation: OrientationState,
) -> tuple[float, float]:
    return oriented_point_to_raw(
        float(x),
        float(y),
        raw_width=raw_width,
        raw_height=raw_height,
        state=orientation,
    )


def display_curve_vertices(
    oriented_points: tuple[tuple[float, float], ...],
    *,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Return VO-3 display vertices, or the handle polyline if the curve fails."""
    if len(oriented_points) < 2:
        return np.zeros((0, 2), dtype=np.float64)
    try:
        curve = build_manual_filament_curve(
            oriented_points,
            image_shape=image_shape,
        )
        return np.asarray(curve.polyline(), dtype=np.float64)
    except InvalidFilamentGeometryError:
        return np.asarray(oriented_points, dtype=np.float64)
