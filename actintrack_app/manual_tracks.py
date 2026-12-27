"""Pure manual filament track model for video annotation.

Stores ordered raw source-pixel points and per-frame decisions. Does not
measure orientation, draw UI, or write analysis results.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from actintrack_app.manual_filament_geometry import (
    InvalidFilamentGeometryError,
    build_manual_filament_curve,
)

STATUS_NOT_STARTED = "not_started"
STATUS_PENDING = "pending"
STATUS_CONFIRMED = "confirmed"
STATUS_MISSING = "missing"
STATUS_FINISHED = "finished"

CONFIRM_MANUAL = "manual"
CONFIRM_ACCEPT_UNCHANGED = "accept_unchanged"

STORED_STATUSES = frozenset({STATUS_PENDING, STATUS_CONFIRMED, STATUS_MISSING})
CONFIRMATION_METHODS = frozenset({CONFIRM_MANUAL, CONFIRM_ACCEPT_UNCHANGED})

Point = tuple[float, float]
Points = tuple[Point, ...]


class ManualTrackError(ValueError):
    """Raised when a manual-track edit or query is invalid."""


@dataclass(frozen=True)
class ManualTrackSourceIdentity:
    path: str
    filename: str


@dataclass(frozen=True)
class ManualTrackFrameDecision:
    frame_index: int
    status: str
    points: Points = ()
    source_frame: int | None = None
    confirmation_method: str | None = None


@dataclass(frozen=True)
class ManualTrackDraft:
    track_id: str
    frame_index: int
    points: Points


@dataclass
class ManualTrack:
    track_id: str
    name: str
    color: str
    start_frame: int
    finish_frame: int | None = None
    decisions: dict[int, ManualTrackFrameDecision] = field(default_factory=dict)


@dataclass
class ManualTrackDocument:
    sample_id: str
    source_identity: ManualTrackSourceIdentity
    raw_width: int
    raw_height: int
    tracks: list[ManualTrack] = field(default_factory=list)
    drafts: dict[str, ManualTrackDraft] = field(default_factory=dict)
    undo_stack: list[tuple[list[ManualTrack], dict[str, ManualTrackDraft]]] = field(
        default_factory=list,
        repr=False,
        compare=False,
    )


def new_manual_track_document(
    *,
    sample_id: str,
    source_path: str,
    source_filename: str,
    raw_width: int,
    raw_height: int,
) -> ManualTrackDocument:
    document = ManualTrackDocument(
        sample_id=_require_safe_id(sample_id, label="sample_id"),
        source_identity=ManualTrackSourceIdentity(
            path=_require_text(source_path, label="source_identity.path"),
            filename=_require_text(source_filename, label="source_identity.filename"),
        ),
        raw_width=_require_positive_int(raw_width, label="raw_width"),
        raw_height=_require_positive_int(raw_height, label="raw_height"),
    )
    return document


def add_track(
    document: ManualTrackDocument,
    *,
    track_id: str,
    name: str,
    color: str,
    start_frame: int,
) -> ManualTrack:
    tid = _require_safe_id(track_id, label="track_id")
    if _find_track(document, tid) is not None:
        raise ManualTrackError(f"Track id {tid!r} is already used in this sample.")
    track = ManualTrack(
        track_id=tid,
        name=_require_text(name, label="name"),
        color=_require_text(color, label="color"),
        start_frame=_require_frame_index(start_frame, label="start_frame"),
    )
    _push_undo(document)
    document.tracks.append(track)
    return track


def delete_track(document: ManualTrackDocument, track_id: str) -> ManualTrack:
    """Remove one filament and all of its frame decisions as a single undo step."""
    if document.drafts:
        raise ManualTrackError("Unfinished edits must be confirmed or cleared first.")
    track = get_track(document, track_id)
    _push_undo(document)
    document.tracks = [item for item in document.tracks if item.track_id != track_id]
    document.drafts.pop(track_id, None)
    return track


def rename_track(document: ManualTrackDocument, track_id: str, name: str) -> ManualTrack:
    track = get_track(document, track_id)
    text = _require_text(name, label="name")
    if track.name == text:
        return track
    _push_undo(document)
    track.name = text
    return track


def recolor_track(document: ManualTrackDocument, track_id: str, color: str) -> ManualTrack:
    track = get_track(document, track_id)
    text = _require_text(color, label="color")
    if track.color == text:
        return track
    _push_undo(document)
    track.color = text
    return track


def get_track(document: ManualTrackDocument, track_id: str) -> ManualTrack:
    track = _find_track(document, track_id)
    if track is None:
        raise ManualTrackError(f"Unknown track id {track_id!r}.")
    return track


def frame_status(track: ManualTrack, frame_index: int) -> str:
    frame = _require_frame_index(frame_index, label="frame_index")
    if frame < track.start_frame:
        return STATUS_NOT_STARTED
    if track.finish_frame is not None and frame >= track.finish_frame:
        return STATUS_FINISHED
    decision = track.decisions.get(frame)
    if decision is not None:
        return decision.status
    return STATUS_PENDING


def stored_decision(
    track: ManualTrack,
    frame_index: int,
) -> ManualTrackFrameDecision | None:
    return track.decisions.get(_require_frame_index(frame_index, label="frame_index"))


def reference_decision(
    track: ManualTrack,
    frame_index: int,
) -> ManualTrackFrameDecision | None:
    """Latest confirmed decision strictly before ``frame_index``, even across gaps."""
    frame = _require_frame_index(frame_index, label="frame_index")
    latest: ManualTrackFrameDecision | None = None
    for decision in track.decisions.values():
        if decision.status != STATUS_CONFIRMED:
            continue
        if decision.frame_index < track.start_frame:
            continue
        if track.finish_frame is not None and decision.frame_index >= track.finish_frame:
            continue
        if decision.frame_index >= frame:
            continue
        if latest is None or decision.frame_index > latest.frame_index:
            latest = decision
    return latest


def guide_points(track: ManualTrack, frame_index: int) -> Points | None:
    reference = reference_decision(track, frame_index)
    if reference is None:
        return None
    return _copy_points(reference.points)


def set_draft(
    document: ManualTrackDocument,
    track_id: str,
    frame_index: int,
    points: Sequence[Sequence[float]],
) -> ManualTrackDraft:
    track = get_track(document, track_id)
    frame = _require_editable_frame(track, frame_index)
    draft = ManualTrackDraft(
        track_id=track.track_id,
        frame_index=frame,
        points=_validated_filament_points(
            points,
            raw_width=document.raw_width,
            raw_height=document.raw_height,
        ),
    )
    _push_undo(document)
    document.drafts[track.track_id] = draft
    return draft


def clear_draft(document: ManualTrackDocument, track_id: str) -> None:
    get_track(document, track_id)
    if track_id not in document.drafts:
        return
    _push_undo(document)
    document.drafts.pop(track_id, None)


def confirm_frame(
    document: ManualTrackDocument,
    track_id: str,
    frame_index: int,
    points: Sequence[Sequence[float]] | None = None,
) -> ManualTrackFrameDecision:
    track = get_track(document, track_id)
    frame = _require_editable_frame(track, frame_index)
    if points is None:
        draft = document.drafts.get(track.track_id)
        if draft is None or draft.frame_index != frame:
            raise ManualTrackError("Manual confirmation requires points or a matching draft.")
        confirmed_points = _validated_filament_points(
            draft.points,
            raw_width=document.raw_width,
            raw_height=document.raw_height,
        )
    else:
        confirmed_points = _validated_filament_points(
            points,
            raw_width=document.raw_width,
            raw_height=document.raw_height,
        )
    decision = ManualTrackFrameDecision(
        frame_index=frame,
        status=STATUS_CONFIRMED,
        points=confirmed_points,
        source_frame=frame,
        confirmation_method=CONFIRM_MANUAL,
    )
    _push_undo(document)
    track.decisions[frame] = decision
    _clear_matching_draft(document, track.track_id, frame)
    return decision


def mark_missing(
    document: ManualTrackDocument,
    track_id: str,
    frame_index: int,
) -> ManualTrackFrameDecision:
    track = get_track(document, track_id)
    frame = _require_editable_frame(track, frame_index)
    decision = ManualTrackFrameDecision(
        frame_index=frame,
        status=STATUS_MISSING,
    )
    _push_undo(document)
    track.decisions[frame] = decision
    _clear_matching_draft(document, track.track_id, frame)
    return decision


def finish_track(
    document: ManualTrackDocument,
    track_id: str,
    finish_frame: int,
) -> ManualTrack:
    track = get_track(document, track_id)
    finish = _require_frame_index(finish_frame, label="finish_frame")
    if finish <= track.start_frame:
        raise ManualTrackError("Exclusive finish must be after the inclusive start frame.")
    later = sorted(
        frame for frame in track.decisions if frame >= finish
    )
    if later:
        raise ManualTrackError(
            "Finish would hide existing later decisions on frames "
            + ", ".join(str(frame) for frame in later)
            + ". Reopen or edit those frames first."
        )
    draft = document.drafts.get(track.track_id)
    if draft is not None and draft.frame_index >= finish:
        raise ManualTrackError(
            f"Finish would discard an unfinished draft on frame {draft.frame_index}."
        )
    _push_undo(document)
    track.finish_frame = finish
    return track


def reopen_track(document: ManualTrackDocument, track_id: str) -> ManualTrack:
    track = get_track(document, track_id)
    if track.finish_frame is None:
        raise ManualTrackError("Track is already open.")
    _push_undo(document)
    track.finish_frame = None
    return track


def accept_unchanged(
    document: ManualTrackDocument,
    track_id: str,
    frame_index: int,
) -> ManualTrackFrameDecision:
    track = get_track(document, track_id)
    _require_no_unfinished_edits(document, track.track_id)
    frame = _require_eligible_pending_guide(track, frame_index)
    _push_undo(document)
    return _accept_unchanged(document, track, frame)


def accept_and_next(
    document: ManualTrackDocument,
    frame_index: int,
) -> int | None:
    """Accept every eligible pending guide on ``frame_index`` as one undo unit."""
    if document.drafts:
        raise ManualTrackError("Unfinished edits must be confirmed or cleared first.")
    frame = _require_frame_index(frame_index, label="frame_index")
    eligible = [
        track
        for track in document.tracks
        if _is_eligible_pending_guide(track, frame)
    ]
    if not eligible:
        raise ManualTrackError(
            "Accept & Next requires at least one eligible pending guide "
            "and preserves missing, finished, confirmed, and no-guide tracks."
        )
    _push_undo(document)
    for track in eligible:
        _accept_unchanged(document, track, frame)
    return frame + 1


def undo(document: ManualTrackDocument) -> None:
    if not document.undo_stack:
        raise ManualTrackError("Nothing to undo.")
    tracks, drafts = document.undo_stack.pop()
    document.tracks = tracks
    document.drafts = drafts


def _accept_unchanged(
    document: ManualTrackDocument,
    track: ManualTrack,
    frame_index: int,
) -> ManualTrackFrameDecision:
    reference = reference_decision(track, frame_index)
    if reference is None:
        raise ManualTrackError("No confirmed preceding guide is available.")
    points = _validated_filament_points(
        reference.points,
        raw_width=document.raw_width,
        raw_height=document.raw_height,
    )
    decision = ManualTrackFrameDecision(
        frame_index=frame_index,
        status=STATUS_CONFIRMED,
        points=points,
        source_frame=reference.frame_index,
        confirmation_method=CONFIRM_ACCEPT_UNCHANGED,
    )
    track.decisions[frame_index] = decision
    return decision


def _require_eligible_pending_guide(track: ManualTrack, frame_index: int) -> int:
    frame = _require_editable_frame(track, frame_index)
    if not _is_eligible_pending_guide(track, frame):
        raise ManualTrackError(
            "Accept requires an eligible pending guide with no unfinished edits."
        )
    return frame


def _is_eligible_pending_guide(track: ManualTrack, frame_index: int) -> bool:
    if frame_index < track.start_frame:
        return False
    if track.finish_frame is not None and frame_index >= track.finish_frame:
        return False
    if frame_status(track, frame_index) != STATUS_PENDING:
        return False
    if reference_decision(track, frame_index) is None:
        return False
    stored = track.decisions.get(frame_index)
    return stored is None or stored.status == STATUS_PENDING


def _require_no_unfinished_edits(document: ManualTrackDocument, track_id: str) -> None:
    if track_id in document.drafts:
        raise ManualTrackError("Unfinished edits must be confirmed or cleared first.")


def _require_editable_frame(track: ManualTrack, frame_index: int) -> int:
    frame = _require_frame_index(frame_index, label="frame_index")
    status = frame_status(track, frame)
    if status == STATUS_FINISHED:
        raise ManualTrackError("Finished frames cannot be edited until the track is reopened.")
    if frame < track.start_frame:
        raise ManualTrackError("Frame is before the inclusive track start.")
    return frame


def _clear_matching_draft(
    document: ManualTrackDocument,
    track_id: str,
    frame_index: int,
) -> None:
    draft = document.drafts.get(track_id)
    if draft is not None and draft.frame_index == frame_index:
        document.drafts.pop(track_id, None)


def _push_undo(document: ManualTrackDocument) -> None:
    document.undo_stack.append(
        (copy.deepcopy(document.tracks), copy.deepcopy(document.drafts))
    )


def _find_track(document: ManualTrackDocument, track_id: str) -> ManualTrack | None:
    for track in document.tracks:
        if track.track_id == track_id:
            return track
    return None


def _copy_points(points: Iterable[Sequence[float]]) -> Points:
    return tuple((float(point[0]), float(point[1])) for point in points)


def _validated_filament_points(
    points: Sequence[Sequence[float]],
    *,
    raw_width: int,
    raw_height: int,
) -> Points:
    cleaned = _validated_points(points)
    try:
        build_manual_filament_curve(
            cleaned,
            image_shape=(int(raw_height), int(raw_width)),
        )
    except InvalidFilamentGeometryError as exc:
        raise ManualTrackError(str(exc)) from exc
    return cleaned


def _validated_points(points: Sequence[Sequence[float]]) -> Points:
    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)):
        raise ManualTrackError("Points must be an ordered sequence of [x, y] pairs.")
    if len(points) < 2:
        raise ManualTrackError("A filament needs at least two ordered points.")
    cleaned: list[Point] = []
    for index, point in enumerate(points):
        if not isinstance(point, Sequence) or isinstance(point, (str, bytes)) or len(point) != 2:
            raise ManualTrackError(f"Point {index} must be an [x, y] pair.")
        x = float(point[0])
        y = float(point[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ManualTrackError("Point coordinates must be finite float64 values.")
        cleaned.append((x, y))
    return tuple(cleaned)


def _require_safe_id(value: str, *, label: str) -> str:
    text = str(value)
    if not text or text in {".", ".."}:
        raise ManualTrackError(f"{label} must be a non-empty local identifier.")
    if "/" in text or "\\" in text or ".." in text:
        raise ManualTrackError(f"{label} must not contain path separators or parent traversal.")
    if Path(text).name != text:
        raise ManualTrackError(f"{label} must be a single path segment.")
    return text


def _require_text(value: str, *, label: str) -> str:
    text = str(value).strip()
    if not text:
        raise ManualTrackError(f"{label} must be a non-empty string.")
    return text


def _require_positive_int(value: int, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ManualTrackError(f"{label} must be a positive integer.")
    return value


def _require_frame_index(value: int, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ManualTrackError(f"{label} must be a zero-based non-negative integer.")
    return value
