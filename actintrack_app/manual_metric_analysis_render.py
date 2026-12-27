"""Display-only Manual Filament Orientation overlay.

Draws included saved samples and short tangent ticks. Does not connect gaps
or invent curve geometry.
"""

from __future__ import annotations

import cv2
import numpy as np

from actintrack_app.manual_metric_analysis import MappedManualSample, ManualMetricFrameView

TICK_HALF_LENGTH_PX = 6.0
SAMPLE_RADIUS_PX = 3


def render_manual_metric_overlay(
    frame: np.ndarray,
    view: ManualMetricFrameView,
) -> np.ndarray:
    """Paint included samples and tangent ticks onto a copy of ``frame``."""
    if frame.ndim == 2:
        output = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        output = np.array(frame, copy=True)
    if not view.decoded:
        return output
    height, width = output.shape[:2]
    for sample in view.samples:
        _draw_sample(output, sample, width=width, height=height)
    return output


def hex_color_to_bgr(color: str) -> tuple[int, int, int]:
    text = str(color or "").strip().lstrip("#")
    if len(text) != 6:
        return (247, 195, 79)
    try:
        red = int(text[0:2], 16)
        green = int(text[2:4], 16)
        blue = int(text[4:6], 16)
    except ValueError:
        return (247, 195, 79)
    return (blue, green, red)


def _draw_sample(
    output: np.ndarray,
    sample: MappedManualSample,
    *,
    width: int,
    height: int,
) -> None:
    x = int(round(sample.x_px))
    y = int(round(sample.y_px))
    if x < 0 or y < 0 or x >= width or y >= height:
        return
    color = hex_color_to_bgr(sample.color)
    cv2.circle(output, (x, y), SAMPLE_RADIUS_PX, color, -1, cv2.LINE_AA)
    if sample.tangent_xy is None:
        return
    dx, dy = sample.tangent_xy
    x0 = int(round(sample.x_px - dx * TICK_HALF_LENGTH_PX))
    y0 = int(round(sample.y_px - dy * TICK_HALF_LENGTH_PX))
    x1 = int(round(sample.x_px + dx * TICK_HALF_LENGTH_PX))
    y1 = int(round(sample.y_px + dy * TICK_HALF_LENGTH_PX))
    cv2.line(output, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
