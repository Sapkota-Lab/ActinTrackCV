"""Manual trace editor session over VO-4 storage.

Holds the current frame, selected track, and unfinished draft. Persists
confirmed decisions atomically. Does not measure orientation.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass
from pathlib import Path

from actintrack_app.manual_track_persistence import (
    ManualTrackDraftCorruptError,
    ManualTrackPersistenceError,
    load_manual_tracks,
    save_manual_tracks,
)
from actintrack_app.manual_tracks import (
    STATUS_CONFIRMED,
    STATUS_FINISHED,
    STATUS_MISSING,
    STATUS_PENDING,
    ManualTrackDocument,
    ManualTrackError,
    accept_and_next,
    add_track,
    confirm_frame,
    delete_track,
    finish_track,
    frame_status,
    get_track,
    guide_points,
    mark_missing,
    new_manual_track_document,
    reference_decision,
    rename_track,
    recolor_track,
    reopen_track,
    stored_decision,
    undo,
)

TRACK_COLORS = (
    "#4fc3f7",
    "#81c784",
    "#ffb74d",
    "#e57373",
    "#ba68c8",
    "#fff176",
    "#4db6ac",
    "#f06292",
)


class ManualTraceSessionError(ValueError):
    """Raised when a trace-editor action cannot be completed."""


@dataclass(frozen=True)
class TraceOverlay:
    track_id: str
    name: str
    color: str
    status: str
    points: tuple[tuple[float, float], ...]
    guide: bool
    selected: bool


class ManualTraceSession:
    """One sample's tracing session."""

    def __init__(
        self,
        *,
        root: Path,
        sample_id: str,
        source_path: str,
        source_filename: str,
        raw_width: int,
        raw_height: int,
        frame_count: int,
    ) -> None:
        self.root = Path(root)
        self.sample_id = str(sample_id)
        self.source_path = str(source_path)
        self.source_filename = str(source_filename)
        self.raw_width = int(raw_width)
        self.raw_height = int(raw_height)
        self.frame_count = int(frame_count)
        self.frame_index = 0
        self.selected_track_id: str | None = None
        self.editing = False
        self.draft_points: list[tuple[float, float]] = []
        self.document = self._load_or_create()
        self._saved = copy.deepcopy(self.document)
        if self.document.tracks:
            self.selected_track_id = self.document.tracks[0].track_id

    @property
    def unfinished(self) -> bool:
        return self.editing

    def overlays(self) -> tuple[TraceOverlay, ...]:
        items: list[TraceOverlay] = []
        for track in self.document.tracks:
            status = frame_status(track, self.frame_index)
            selected = track.track_id == self.selected_track_id
            if selected and self.editing:
                items.append(
                    TraceOverlay(
                        track_id=track.track_id,
                        name=track.name,
                        color=track.color,
                        status=status,
                        points=tuple(self.draft_points),
                        guide=False,
                        selected=True,
                    )
                )
                continue
            decision = stored_decision(track, self.frame_index)
            if decision is not None and decision.status == STATUS_CONFIRMED:
                items.append(
                    TraceOverlay(
                        track_id=track.track_id,
                        name=track.name,
                        color=track.color,
                        status=status,
                        points=decision.points,
                        guide=False,
                        selected=selected,
                    )
                )
                continue
            if status == STATUS_PENDING:
                guide = guide_points(track, self.frame_index) or ()
                items.append(
                    TraceOverlay(
                        track_id=track.track_id,
                        name=track.name,
                        color=track.color,
                        status=status,
                        points=guide,
                        guide=True,
                        selected=selected,
                    )
                )
        return tuple(items)

    def set_frame(self, frame_index: int) -> None:
        self._require_no_unfinished()
        index = int(frame_index)
        if index < 0 or index >= self.frame_count:
            raise ManualTraceSessionError(
                f"Frame {index} is outside 0–{max(0, self.frame_count - 1)}."
            )
        self.frame_index = index

    def step_frame(self, delta: int) -> None:
        self.set_frame(self.frame_index + int(delta))

    def select_track(self, track_id: str | None) -> None:
        self._require_no_unfinished()
        if track_id is None:
            self.selected_track_id = None
            return
        get_track(self.document, track_id)
        self.selected_track_id = track_id

    def add_named_track(self, name: str, color: str | None = None) -> str:
        self._require_no_unfinished()
        track_id = f"trk_{uuid.uuid4().hex[:12]}"
        chosen = color or TRACK_COLORS[len(self.document.tracks) % len(TRACK_COLORS)]
        add_track(
            self.document,
            track_id=track_id,
            name=name,
            color=chosen,
            start_frame=self.frame_index,
        )
        self.selected_track_id = track_id
        self._persist()
        return track_id

    def rename_selected(self, name: str) -> None:
        track = self._require_selected()
        rename_track(self.document, track.track_id, name)
        self._persist()

    def delete_selected(self) -> None:
        self._require_no_unfinished()
        track = self._require_selected()
        ids = [item.track_id for item in self.document.tracks]
        index = ids.index(track.track_id)
        delete_track(self.document, track.track_id)
        remaining = self.document.tracks
        if not remaining:
            self.selected_track_id = None
        elif index < len(remaining):
            self.selected_track_id = remaining[index].track_id
        else:
            self.selected_track_id = remaining[-1].track_id
        self._persist()

    def recolor_selected(self, color: str) -> None:
        track = self._require_selected()
        recolor_track(self.document, track.track_id, color)
        self._persist()

    def begin_edit(self) -> None:
        track = self._require_editable_track()
        status = frame_status(track, self.frame_index)
        if status == STATUS_FINISHED:
            raise ManualTraceSessionError("Reopen the track before editing a finished frame.")
        if status == STATUS_MISSING:
            raise ManualTraceSessionError("This frame is marked missing.")
        points: tuple[tuple[float, float], ...]
        decision = stored_decision(track, self.frame_index)
        if decision is not None and decision.status == STATUS_CONFIRMED:
            points = decision.points
        elif status == STATUS_PENDING:
            points = guide_points(track, self.frame_index) or ()
        else:
            points = ()
        self.editing = True
        self.draft_points = [(float(x), float(y)) for x, y in points]

    def add_point(self, x: float, y: float) -> None:
        self._require_editing()
        self.draft_points.append((float(x), float(y)))

    def move_handle(self, index: int, x: float, y: float) -> None:
        self._require_editing()
        self.draft_points[int(index)] = (float(x), float(y))

    def insert_after(self, index: int, x: float, y: float) -> None:
        self._require_editing()
        self.draft_points.insert(int(index) + 1, (float(x), float(y)))

    def delete_handle(self, index: int) -> None:
        self._require_editing()
        if len(self.draft_points) <= 2:
            raise ManualTraceSessionError("A confirmed filament needs at least two points.")
        del self.draft_points[int(index)]

    def drag_trace(self, dx: float, dy: float) -> None:
        self._require_editing()
        self.draft_points = [
            (float(x) + float(dx), float(y) + float(dy)) for x, y in self.draft_points
        ]

    def redraw(self) -> None:
        if not self.editing:
            track = self._require_editable_track()
            if frame_status(track, self.frame_index) != STATUS_MISSING:
                raise ManualTraceSessionError("Start an edit before redrawing.")
            self.editing = True
            self.draft_points = []
            return
        self._require_editing()
        self.draft_points = []

    def cancel_edit(self) -> None:
        self.editing = False
        self.draft_points = []

    def confirm_edit(self) -> None:
        self._require_editing()
        track = self._require_editable_track()
        if len(self.draft_points) < 2:
            raise ManualTraceSessionError("Finish a trace with at least two points.")
        confirm_frame(
            self.document,
            track.track_id,
            self.frame_index,
            tuple(self.draft_points),
        )
        self._persist()
        self.editing = False
        self.draft_points = []

    def confirm_unchanged_guide(self) -> None:
        self._require_no_unfinished()
        track = self._require_editable_track()
        if frame_status(track, self.frame_index) != STATUS_PENDING:
            raise ManualTraceSessionError("No unchanged guide is waiting for confirmation.")
        self.begin_edit()
        self.confirm_edit()

    def mark_selected_missing(self) -> None:
        self._require_no_unfinished()
        track = self._require_editable_track()
        mark_missing(self.document, track.track_id, self.frame_index)
        self._persist()

    def finish_selected_tracking(self) -> None:
        self._require_no_unfinished()
        track = self._require_selected()
        status = frame_status(track, self.frame_index)
        finish_at = (
            self.frame_index + 1 if status == STATUS_CONFIRMED else self.frame_index
        )
        if finish_at <= track.start_frame:
            finish_at = track.start_frame + 1
        finish_track(self.document, track.track_id, finish_at)
        self._persist()

    def reopen_selected_tracking(self) -> None:
        self._require_no_unfinished()
        track = self._require_selected()
        reopen_track(self.document, track.track_id)
        self._persist()

    def accept_and_next(self) -> None:
        self._require_no_unfinished()
        nxt = accept_and_next(self.document, self.frame_index)
        self._persist()
        if nxt is None or nxt >= self.frame_count:
            return
        self.frame_index = nxt

    def undo_last(self) -> None:
        self._require_no_unfinished()
        undo(self.document)
        self._persist()
        if self.selected_track_id is not None:
            ids = {track.track_id for track in self.document.tracks}
            if self.selected_track_id not in ids:
                self.selected_track_id = (
                    self.document.tracks[0].track_id if self.document.tracks else None
                )

    def has_eligible_pending(self) -> bool:
        if self.editing or self.document.drafts:
            return False
        return any(
            frame_status(track, self.frame_index) == STATUS_PENDING
            and reference_decision(track, self.frame_index) is not None
            for track in self.document.tracks
        )

    def selected_status(self) -> str | None:
        if self.selected_track_id is None:
            return None
        return frame_status(get_track(self.document, self.selected_track_id), self.frame_index)

    def reference_frame(self) -> int | None:
        if self.selected_track_id is None:
            return None
        reference = reference_decision(
            get_track(self.document, self.selected_track_id),
            self.frame_index,
        )
        return None if reference is None else reference.frame_index

    def _load_or_create(self) -> ManualTrackDocument:
        try:
            loaded = load_manual_tracks(self.root, self.sample_id)
        except (ManualTrackDraftCorruptError, ManualTrackPersistenceError) as exc:
            raise ManualTraceSessionError(str(exc)) from exc
        if loaded is None:
            return new_manual_track_document(
                sample_id=self.sample_id,
                source_path=self.source_path,
                source_filename=self.source_filename,
                raw_width=self.raw_width,
                raw_height=self.raw_height,
            )
        stored_path = Path(loaded.source_identity.path)
        current_path = Path(self.source_path)
        path_matches = stored_path == current_path or (
            stored_path.resolve() == current_path.resolve()
            if stored_path.exists() and current_path.exists()
            else False
        )
        path_missing_after_move = not stored_path.exists()
        if (
            loaded.raw_width != self.raw_width
            or loaded.raw_height != self.raw_height
            or loaded.source_identity.filename != self.source_filename
            or not (path_matches or path_missing_after_move)
        ):
            raise ManualTraceSessionError(
                "Saved traces do not match this sample's source identity or raw size."
            )
        return loaded

    def _persist(self) -> None:
        try:
            save_manual_tracks(self.root, self.document)
        except Exception as exc:
            self.document = copy.deepcopy(self._saved)
            raise ManualTraceSessionError(f"Could not save traces: {exc}") from exc
        self._saved = copy.deepcopy(self.document)

    def _require_no_unfinished(self) -> None:
        if self.editing:
            raise ManualTraceSessionError(
                "Finish or cancel the unfinished trace before continuing."
            )

    def _require_editing(self) -> None:
        if not self.editing:
            raise ManualTraceSessionError("Start editing a trace first.")

    def _require_selected(self):
        if self.selected_track_id is None:
            raise ManualTraceSessionError("Select a track first.")
        return get_track(self.document, self.selected_track_id)

    def _require_editable_track(self):
        track = self._require_selected()
        if self.frame_index < track.start_frame:
            raise ManualTraceSessionError("This track has not started on the current frame.")
        if frame_status(track, self.frame_index) == STATUS_FINISHED:
            raise ManualTraceSessionError("Reopen the track before editing a finished frame.")
        return track
