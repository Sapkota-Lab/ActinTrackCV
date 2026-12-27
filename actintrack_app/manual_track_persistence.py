"""Atomic per-sample storage for manual filament tracks.

Independent of analysis results. Uses the project metadata draft-path
convention and same-directory temp-file replacement.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from actintrack_app.manual_tracks import (
    CONFIRMATION_METHODS,
    STATUS_CONFIRMED,
    STATUS_MISSING,
    STATUS_PENDING,
    STORED_STATUSES,
    ManualTrack,
    ManualTrackDocument,
    ManualTrackDraft,
    ManualTrackError,
    ManualTrackFrameDecision,
    _require_safe_id,
    _validated_filament_points,
    _validated_points,
    new_manual_track_document,
)
from actintrack_app.sample_load_reads import (
    cached_sample_load_read,
    file_identity,
    invalidate_sample_load_read,
    store_sample_load_read,
)
from actintrack_app.schema_compat import (
    MANUAL_TRACKS_DIR,
    manual_tracks_archive_dir,
    manual_tracks_path,
)
from actintrack_app.utils import METADATA_DIR

SNAPSHOT_SCHEMA_VERSION = 1
SNAPSHOT_KIND = "manual_tracks"

_DOCUMENT_KEYS = frozenset(
    {
        "schema_version",
        "kind",
        "sample_id",
        "source_identity",
        "raw_width",
        "raw_height",
        "tracks",
        "drafts",
    }
)
_SOURCE_KEYS = frozenset({"path", "filename"})
_TRACK_KEYS = frozenset(
    {"track_id", "name", "color", "start_frame", "finish_frame", "frames"}
)
_FRAME_KEYS = frozenset(
    {"frame_index", "status", "points", "source_frame", "confirmation_method"}
)
_DRAFT_KEYS = frozenset({"track_id", "frame_index", "points"})


class ManualTrackPersistenceError(ValueError):
    """Raised when a manual-track file cannot be saved or loaded."""


class ManualTrackDraftCorruptError(ManualTrackPersistenceError):
    """Raised when a track file exists but cannot be trusted."""


def save_manual_tracks(root: Path, document: ManualTrackDocument) -> Path:
    """Atomically persist one sample's manual tracks."""
    sid = _validated_sample_id(document.sample_id)
    payload = _document_to_dict(document)
    parsed = _document_from_dict(payload, expected_sample_id=sid)
    path = _resolved_track_path(root, sid)
    _atomic_write_json(path, _document_to_dict(parsed))
    invalidate_sample_load_read("manual_tracks", path)
    return path


def load_manual_tracks(root: Path, sample_id: str) -> ManualTrackDocument | None:
    """Load a sample's manual tracks.

    Returns ``None`` when no file exists. Raises
    ``ManualTrackDraftCorruptError`` when a file is present but untrusted.
    """
    sid = _validated_sample_id(sample_id)
    path = _resolved_track_path(root, sid)
    hit, cached = cached_sample_load_read("manual_tracks", path)
    if hit:
        return cached
    expected_identity = file_identity(path)
    if not path.is_file():
        store_sample_load_read(
            "manual_tracks",
            path,
            None,
            expected_identity=expected_identity,
        )
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ManualTrackDraftCorruptError(
            f"Manual track file could not be read: {path}"
        ) from exc
    try:
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ManualTrackDraftCorruptError(
            "Manual track file is not valid JSON."
        ) from exc
    try:
        document = _document_from_dict(payload, expected_sample_id=sid)
    except ManualTrackDraftCorruptError:
        raise
    except (ManualTrackError, TypeError, ValueError, KeyError) as exc:
        raise ManualTrackDraftCorruptError(str(exc)) from exc
    store_sample_load_read(
        "manual_tracks",
        path,
        document,
        expected_identity=expected_identity,
    )
    return document


def _validated_sample_id(sample_id: str) -> str:
    try:
        return _require_safe_id(sample_id, label="sample_id")
    except ManualTrackError as exc:
        raise ManualTrackPersistenceError(str(exc)) from exc


def _resolved_track_path(root: Path, sample_id: str) -> Path:
    root_resolved = Path(root).resolve()
    track_dir = (root_resolved / METADATA_DIR / MANUAL_TRACKS_DIR).resolve()
    path = manual_tracks_path(root_resolved, sample_id).resolve()
    try:
        path.relative_to(track_dir)
    except ValueError as exc:
        raise ManualTrackPersistenceError(
            "Manual track path escaped the sample track directory."
        ) from exc
    if path.parent != track_dir:
        raise ManualTrackPersistenceError(
            "Manual track path escaped the sample track directory."
        )
    return path


def _reject_json_constant(value: str) -> None:
    raise ManualTrackDraftCorruptError(
        f"Manual track file contains non-finite JSON constant {value}."
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8")
        fd_owned = False
        with handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _document_to_dict(document: ManualTrackDocument) -> dict[str, Any]:
    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "kind": SNAPSHOT_KIND,
        "sample_id": document.sample_id,
        "source_identity": {
            "path": document.source_identity.path,
            "filename": document.source_identity.filename,
        },
        "raw_width": int(document.raw_width),
        "raw_height": int(document.raw_height),
        "tracks": [_track_to_dict(track) for track in document.tracks],
        "drafts": [
            {
                "track_id": draft.track_id,
                "frame_index": int(draft.frame_index),
                "points": _points_to_json(draft.points),
            }
            for draft in document.drafts.values()
        ],
    }


def _track_to_dict(track: ManualTrack) -> dict[str, Any]:
    frames = [
        {
            "frame_index": int(decision.frame_index),
            "status": decision.status,
            "points": _points_to_json(decision.points),
            "source_frame": decision.source_frame,
            "confirmation_method": decision.confirmation_method,
        }
        for decision in sorted(track.decisions.values(), key=lambda item: item.frame_index)
    ]
    return {
        "track_id": track.track_id,
        "name": track.name,
        "color": track.color,
        "start_frame": int(track.start_frame),
        "finish_frame": track.finish_frame,
        "frames": frames,
    }


def _points_to_json(points: tuple[tuple[float, float], ...]) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in points]


def _document_from_dict(
    payload: Any,
    *,
    expected_sample_id: str,
) -> ManualTrackDocument:
    data = _require_mapping(payload, label="document")
    _require_exact_keys(data, _DOCUMENT_KEYS, label="document")
    version = _require_int(data["schema_version"], label="schema_version")
    if version != SNAPSHOT_SCHEMA_VERSION:
        raise ManualTrackDraftCorruptError(
            f"Unsupported manual track schema_version {version}."
        )
    if data["kind"] != SNAPSHOT_KIND:
        raise ManualTrackDraftCorruptError("Manual track file kind is invalid.")
    sample_id = _require_text(data["sample_id"], label="sample_id")
    if sample_id != expected_sample_id:
        raise ManualTrackDraftCorruptError(
            "Manual track sample_id does not match the requested sample."
        )
    source = _require_mapping(data["source_identity"], label="source_identity")
    _require_exact_keys(source, _SOURCE_KEYS, label="source_identity")
    document = new_manual_track_document(
        sample_id=sample_id,
        source_path=_require_text(source["path"], label="source_identity.path"),
        source_filename=_require_text(
            source["filename"], label="source_identity.filename"
        ),
        raw_width=_require_int(data["raw_width"], label="raw_width"),
        raw_height=_require_int(data["raw_height"], label="raw_height"),
    )
    tracks_data = data["tracks"]
    if not isinstance(tracks_data, list):
        raise ManualTrackDraftCorruptError("tracks must be a list.")
    seen_ids: set[str] = set()
    for item in tracks_data:
        track = _track_from_dict(item)
        if track.track_id in seen_ids:
            raise ManualTrackDraftCorruptError(
                f"Duplicate track id {track.track_id!r}."
            )
        seen_ids.add(track.track_id)
        document.tracks.append(track)
    drafts_data = data["drafts"]
    if not isinstance(drafts_data, list):
        raise ManualTrackDraftCorruptError("drafts must be a list.")
    for item in drafts_data:
        draft = _draft_from_dict(item, known_tracks=seen_ids)
        if draft.track_id in document.drafts:
            raise ManualTrackDraftCorruptError(
                f"Duplicate draft for track {draft.track_id!r}."
            )
        document.drafts[draft.track_id] = draft
    _validate_document_geometry(document)
    return document


def archive_manual_tracks(root: Path, sample_id: str) -> Path | None:
    """Atomically archive a sample's live track file before media replacement.

    Returns the archive path, or ``None`` when no live file exists. The live
    file is removed only after the archive write succeeds.
    """
    sid = _validated_sample_id(sample_id)
    live = _resolved_track_path(root, sid)
    if not live.is_file():
        return None
    archive_dir = manual_tracks_archive_dir(root)
    archive_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = archive_dir / f"{sid}.{stamp}.{uuid.uuid4().hex}.json"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(archive_dir),
    )
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        with os.fdopen(fd, "wb") as outgoing, open(live, "rb") as source:
            fd_owned = False
            outgoing.write(source.read())
            outgoing.flush()
            os.fsync(outgoing.fileno())
        os.replace(tmp_path, dest)
        live.unlink()
        invalidate_sample_load_read("manual_tracks", live)
    except Exception:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dest


def _validate_document_geometry(document: ManualTrackDocument) -> None:
    for track in document.tracks:
        for decision in track.decisions.values():
            if decision.status not in {STATUS_CONFIRMED, STATUS_PENDING}:
                continue
            try:
                _validated_filament_points(
                    decision.points,
                    raw_width=document.raw_width,
                    raw_height=document.raw_height,
                )
            except ManualTrackError as exc:
                raise ManualTrackDraftCorruptError(str(exc)) from exc
    for draft in document.drafts.values():
        try:
            _validated_filament_points(
                draft.points,
                raw_width=document.raw_width,
                raw_height=document.raw_height,
            )
        except ManualTrackError as exc:
            raise ManualTrackDraftCorruptError(str(exc)) from exc


def _track_from_dict(payload: Any) -> ManualTrack:
    data = _require_mapping(payload, label="track")
    _require_exact_keys(data, _TRACK_KEYS, label="track")
    finish_raw = data["finish_frame"]
    finish_frame = None if finish_raw is None else _require_int(finish_raw, label="finish_frame")
    track = ManualTrack(
        track_id=_require_safe_id(
            _require_text(data["track_id"], label="track_id"),
            label="track_id",
        ),
        name=_require_text(data["name"], label="name"),
        color=_require_text(data["color"], label="color"),
        start_frame=_require_int(data["start_frame"], label="start_frame"),
        finish_frame=finish_frame,
    )
    if track.start_frame < 0:
        raise ManualTrackDraftCorruptError("start_frame must be zero-based.")
    if track.finish_frame is not None and track.finish_frame <= track.start_frame:
        raise ManualTrackDraftCorruptError(
            "Exclusive finish must be after the inclusive start frame."
        )
    frames_data = data["frames"]
    if not isinstance(frames_data, list):
        raise ManualTrackDraftCorruptError("track.frames must be a list.")
    for item in frames_data:
        decision = _decision_from_dict(item)
        if decision.frame_index in track.decisions:
            raise ManualTrackDraftCorruptError(
                f"Duplicate frame {decision.frame_index} on track {track.track_id!r}."
            )
        if decision.frame_index < track.start_frame:
            raise ManualTrackDraftCorruptError(
                "Stored frame decisions cannot precede the inclusive start."
            )
        track.decisions[decision.frame_index] = decision
    return track


def _decision_from_dict(payload: Any) -> ManualTrackFrameDecision:
    data = _require_mapping(payload, label="frame")
    _require_exact_keys(data, _FRAME_KEYS, label="frame")
    status = _require_text(data["status"], label="status")
    if status not in STORED_STATUSES:
        raise ManualTrackDraftCorruptError(f"Unsupported stored frame status {status!r}.")
    frame_index = _require_int(data["frame_index"], label="frame_index")
    if frame_index < 0:
        raise ManualTrackDraftCorruptError("frame_index must be zero-based.")
    points = _points_from_json(data["points"], label="points")
    source_raw = data["source_frame"]
    method_raw = data["confirmation_method"]
    source_frame = None if source_raw is None else _require_int(source_raw, label="source_frame")
    method = None if method_raw is None else _require_text(method_raw, label="confirmation_method")
    if status == STATUS_CONFIRMED:
        if len(points) < 2:
            raise ManualTrackDraftCorruptError("Confirmed frames need at least two points.")
        if source_frame is None or source_frame < 0:
            raise ManualTrackDraftCorruptError("Confirmed frames need a source frame.")
        if method not in CONFIRMATION_METHODS:
            raise ManualTrackDraftCorruptError("Confirmed frames need a confirmation method.")
    elif status == STATUS_MISSING:
        if points or source_frame is not None or method is not None:
            raise ManualTrackDraftCorruptError("Missing frames cannot carry geometry.")
    elif status == STATUS_PENDING:
        if len(points) < 2:
            raise ManualTrackDraftCorruptError("Pending frames need guide points.")
    return ManualTrackFrameDecision(
        frame_index=frame_index,
        status=status,
        points=points,
        source_frame=source_frame,
        confirmation_method=method,
    )


def _draft_from_dict(payload: Any, *, known_tracks: set[str]) -> ManualTrackDraft:
    data = _require_mapping(payload, label="draft")
    _require_exact_keys(data, _DRAFT_KEYS, label="draft")
    track_id = _require_safe_id(
        _require_text(data["track_id"], label="draft.track_id"),
        label="draft.track_id",
    )
    if track_id not in known_tracks:
        raise ManualTrackDraftCorruptError(
            f"Draft refers to unknown track {track_id!r}."
        )
    frame_index = _require_int(data["frame_index"], label="draft.frame_index")
    if frame_index < 0:
        raise ManualTrackDraftCorruptError("draft.frame_index must be zero-based.")
    points = _points_from_json(data["points"], label="draft.points")
    if len(points) < 2:
        raise ManualTrackDraftCorruptError("Drafts need at least two points.")
    return ManualTrackDraft(track_id=track_id, frame_index=frame_index, points=points)


def _points_from_json(payload: Any, *, label: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(payload, list):
        raise ManualTrackDraftCorruptError(f"{label} must be a list.")
    if not payload:
        return ()
    try:
        return _validated_points(payload)
    except ManualTrackError as exc:
        raise ManualTrackDraftCorruptError(str(exc)) from exc


def _require_mapping(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ManualTrackDraftCorruptError(f"{label} must be an object.")
    return value


def _require_exact_keys(data: dict[str, Any], keys: frozenset[str], *, label: str) -> None:
    extra = set(data) - keys
    missing = keys - set(data)
    if extra or missing:
        raise ManualTrackDraftCorruptError(
            f"{label} keys are invalid; missing={sorted(missing)}, extra={sorted(extra)}."
        )


def _require_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManualTrackDraftCorruptError(f"{label} must be a non-empty string.")
    return value


def _require_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManualTrackDraftCorruptError(f"{label} must be an integer.")
    return value
