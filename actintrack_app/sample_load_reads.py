"""Call-scoped reuse of expensive sample-load reads.

Active only inside ``sample_load_read_scope``. Entries are keyed by resolved
path plus file identity, so replacements and deletions miss the cache. Saves
and archives invalidate the matching path. Nothing is retained after the
scope exits.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class _FileIdentity:
    path: str
    mtime_ns: int | None
    size: int | None
    ctime_ns: int | None
    dev: int | None
    ino: int | None


@dataclass
class _CachedRead:
    identity: _FileIdentity
    value: Any


_ACTIVE_SCOPE: ContextVar["_SampleLoadReadScope | None"] = ContextVar(
    "sample_load_read_scope",
    default=None,
)


def file_identity(path: Path) -> _FileIdentity:
    resolved = str(Path(path).resolve())
    try:
        stat = Path(path).stat()
    except OSError:
        return _FileIdentity(resolved, None, None, None, None, None)
    ctime_ns = getattr(stat, "st_ctime_ns", None)
    return _FileIdentity(
        resolved,
        int(stat.st_mtime_ns),
        int(stat.st_size),
        None if ctime_ns is None else int(ctime_ns),
        int(stat.st_dev),
        int(stat.st_ino),
    )


class _SampleLoadReadScope:
    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _CachedRead] = {}
        self._computed: dict[tuple[Any, ...], Any] = {}

    def get(self, kind: str, path: Path) -> tuple[bool, Any]:
        identity = file_identity(path)
        cached = self._entries.get((kind, identity.path))
        if cached is None or cached.identity != identity:
            return False, None
        value = cached.value
        if kind == "manual_tracks" and value is not None:
            return True, copy.deepcopy(value)
        return True, value

    def put(self, kind: str, identity: _FileIdentity, value: Any) -> None:
        stored = copy.deepcopy(value) if kind == "manual_tracks" and value is not None else value
        self._entries[(kind, identity.path)] = _CachedRead(identity, stored)

    def invalidate(self, kind: str, path: Path) -> None:
        resolved = str(Path(path).resolve())
        self._entries.pop((kind, resolved), None)


def current_sample_load_read_scope() -> _SampleLoadReadScope | None:
    return _ACTIVE_SCOPE.get()


def cached_sample_load_read(kind: str, path: Path) -> tuple[bool, Any]:
    scope = current_sample_load_read_scope()
    if scope is None:
        return False, None
    return scope.get(kind, path)


def store_sample_load_read(
    kind: str,
    path: Path,
    value: Any,
    *,
    expected_identity: _FileIdentity | None = None,
) -> None:
    scope = current_sample_load_read_scope()
    if scope is None:
        return
    verified_identity = file_identity(path)
    if expected_identity is not None and verified_identity != expected_identity:
        return
    scope.put(kind, verified_identity, value)


def invalidate_sample_load_read(kind: str, path: Path) -> None:
    scope = current_sample_load_read_scope()
    if scope is None:
        return
    scope.invalidate(kind, path)
    scope._computed.clear()


def cached_transition_value(key: tuple[Any, ...], factory):
    """Reuse one computed value inside the active transition scope."""
    scope = current_sample_load_read_scope()
    if scope is None:
        return factory()
    if key in scope._computed:
        return scope._computed[key]
    value = factory()
    scope._computed[key] = value
    return value


@contextmanager
def sample_load_read_scope() -> Iterator[None]:
    """Reuse validated reads for one synchronous transition.

    Nested calls reuse the outer scope so a load, freshness pass, and view
    switch share one cache. The cache is discarded when the outermost scope
    exits.
    """
    existing = _ACTIVE_SCOPE.get()
    if existing is not None:
        yield
        return
    scope = _SampleLoadReadScope()
    token = _ACTIVE_SCOPE.set(scope)
    try:
        yield
    finally:
        _ACTIVE_SCOPE.reset(token)
        scope._entries.clear()
        scope._computed.clear()
