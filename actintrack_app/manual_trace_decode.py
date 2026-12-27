"""Verified sequential video-frame decode for manual tracing.

Seeking with ``CAP_PROP_POS_FRAMES`` can land on the wrong frame. This reader
opens the clip once, counts by sequential reads, and returns only the frame
reached by decoding from the start or from the last verified index.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from actintrack_app.utils import IMAGE_EXTENSIONS
from actintrack_app.video_processing import MediaLoadError, load_image


class ManualTraceDecodeError(MediaLoadError):
    """Raised when a requested source frame cannot be decoded exactly."""


class VerifiedVideoFrames:
    """Decode source frames by sequential reads and keep the last verified index."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._cap: cv2.VideoCapture | None = None
        self._next_index = 0
        self._frame_count = 0
        self._last_index: int | None = None
        self._last_frame: np.ndarray | None = None
        self._raw_size: tuple[int, int] | None = None
        self._open_and_count()

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def raw_size(self) -> tuple[int, int]:
        if self._raw_size is None:
            frame = self.frame(0)
            height, width = frame.shape[:2]
            self._raw_size = (int(width), int(height))
        return self._raw_size

    def frame(self, frame_index: int) -> np.ndarray:
        index = int(frame_index)
        if index < 0 or index >= self._frame_count:
            raise ManualTraceDecodeError(
                f"Frame index {index} is outside 0–{max(0, self._frame_count - 1)}."
            )
        if self._last_index == index and self._last_frame is not None:
            return self._last_frame.copy()
        if self._cap is None or index < self._next_index:
            self._reopen()
        decoded: np.ndarray | None = None
        while self._next_index <= index:
            ok, frame = self._read_one()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                raise ManualTraceDecodeError(
                    f"Could not decode source frame {self._next_index} from {self.path.name}."
                )
            decoded = np.ascontiguousarray(frame)
            self._last_index = self._next_index
            self._last_frame = decoded
            self._next_index += 1
        if decoded is None or self._last_index != index:
            raise ManualTraceDecodeError(
                f"Decoded frame {index} was not retained from {self.path.name}."
            )
        return decoded.copy()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _open_and_count(self) -> None:
        self._reopen()
        count = 0
        first: np.ndarray | None = None
        while True:
            ok, frame = self._read_one()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                break
            if first is None:
                first = np.ascontiguousarray(frame)
            count += 1
        if count == 0 or first is None:
            self.close()
            raise ManualTraceDecodeError(f"Data file has no readable frames: {self.path}")
        height, width = first.shape[:2]
        self._raw_size = (int(width), int(height))
        self._frame_count = count
        self._reopen()

    def _reopen(self) -> None:
        self.close()
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise ManualTraceDecodeError(f"Cannot open data file: {self.path}")
        self._cap = cap
        self._next_index = 0

    def _read_one(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None:
            raise ManualTraceDecodeError(f"Video reader is closed: {self.path}")
        try:
            ok, frame = self._cap.read()
        except cv2.error as exc:
            raise ManualTraceDecodeError(
                f"Failed to decode {self.path.name}: {exc}"
            ) from exc
        return bool(ok), frame


class StillImageFrame:
    """One still image as source index 0. Uses the existing image loader."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        try:
            frame = load_image(self.path)
        except MediaLoadError as exc:
            raise ManualTraceDecodeError(str(exc)) from exc
        if frame is None or getattr(frame, "size", 0) == 0:
            raise ManualTraceDecodeError(f"Data file has no readable image: {self.path}")
        stored = np.ascontiguousarray(frame)
        height, width = stored.shape[:2]
        self._frame = stored
        self._raw_size = (int(width), int(height))
        self._closed = False

    @property
    def frame_count(self) -> int:
        return 1

    @property
    def raw_size(self) -> tuple[int, int]:
        return self._raw_size

    def frame(self, frame_index: int) -> np.ndarray:
        if self._closed:
            raise ManualTraceDecodeError(f"Image reader is closed: {self.path}")
        if int(frame_index) != 0:
            raise ManualTraceDecodeError("Still images have only source index 0.")
        return self._frame.copy()

    def close(self) -> None:
        self._closed = True


def open_trace_source(path: str | Path) -> VerifiedVideoFrames | StillImageFrame:
    """Open a video decoder or a still-image loader for Trace Filaments."""
    source = Path(path)
    if source.suffix.lower() in IMAGE_EXTENSIONS:
        return StillImageFrame(source)
    return VerifiedVideoFrames(source)
