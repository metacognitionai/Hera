"""Magic Grasp backend registry and action protocol.

Every action returns a `BackendActionResult` (``ok``, a ``status`` from `ACTION_STATUSES`, a ``reason``),
whatever the underlying manager returned.

Pure Python: this module imports only the standard library. In particular it must not import
`manipulation_mode` / `operable_area` at load time: `operable_area` reads ``HERA_REACH_M`` when it is first
imported, and importing it before the session has set that variable would freeze the wrong reach.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple, runtime_checkable

ALL_MAGIC = 'all_magic'

#: ``BackendActionResult.status`` values. ``completed``: the action took effect; ``rejected``: refused before
#: anything moved (a precondition failed); ``in_progress``: accepted and still executing; ``failed``: attempted and did not succeed, or broke.
ACTION_STATUSES = ('completed', 'rejected', 'in_progress', 'failed')

# ==================================================================================================
# results
# ==================================================================================================

@dataclass(frozen=True)
class BackendActionResult:
    """What one backend action did. ``ok`` is True exactly for ``status`` ``completed`` or ``in_progress``."""

    ok: bool
    status: str
    reason: Optional[str] = None
    object_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.ok, bool):
            raise TypeError(f'ok must be a bool, got {type(self.ok).__name__}')
        if self.status not in ACTION_STATUSES:
            raise ValueError(f'status must be one of {ACTION_STATUSES}, got {self.status!r}')
        if self.ok != (self.status in ('completed', 'in_progress')):
            raise ValueError(f'ok={self.ok} contradicts status {self.status!r}')
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError('reason must be a str or None')
        if self.object_id is not None and not isinstance(self.object_id, str):
            raise TypeError('object_id must be a str or None')
        object.__setattr__(self, 'details', dict(self.details or {}))   # a private copy

    # -- constructors --------------------------------------------------------------------------
    @classmethod
    def completed(cls, reason: Optional[str] = None, object_id: Optional[str] = None,
                  **details: Any) -> 'BackendActionResult':
        return cls(True, 'completed', reason, object_id, details)

    @classmethod
    def rejected(cls, reason: str, object_id: Optional[str] = None, **details: Any) -> 'BackendActionResult':
        return cls(False, 'rejected', reason, object_id, details)

    @classmethod
    def failed(cls, reason: str, object_id: Optional[str] = None, **details: Any) -> 'BackendActionResult':
        return cls(False, 'failed', reason, object_id, details)

    # -- conversions ---------------------------------------------------------------------------
    def to_grasp_result(self):
        """The runtime's `grasp.GraspResult` (imported lazily), for callers that still expect one."""
        from .grasp import GraspResult

        return GraspResult(self.ok, self.reason or '', self.object_id, status=self.status,
                           destination=self.details.get('destination'))

    def to_dict(self) -> Dict[str, Any]:
        return {'ok': self.ok, 'status': self.status, 'reason': self.reason, 'object_id': self.object_id,
                'details': dict(self.details)}


# ==================================================================================================
# Backend interface

@runtime_checkable
class ManipulationBackend(Protocol):
    """One way of manipulating: grasp, release, place and operate, each returning a `BackendActionResult`."""

    mode: str
    supports_soft_objects: bool

    def prepare_bodies(self) -> List[Any]:
        """Boot-time preparation of the manipulable bodies; returns what was prepared."""
        ...

    def grasp(self, object_id: Optional[str] = None, **kwargs: Any) -> BackendActionResult:
        """Take `object_id` (None: the backend's choice, e.g. the nearest pickable object)."""
        ...

    def release(self, **kwargs: Any) -> BackendActionResult:
        """Let go of the held object where it is."""
        ...

    def place(self, target: str, position: Any = None, **kwargs: Any) -> BackendActionResult:
        """Set the held object down on / in / near `target` (at `position` when given)."""
        ...

    def operate(self, appliance_id: str, action: str, **kwargs: Any) -> BackendActionResult:
        """Work an appliance: ``open`` / ``close`` / ``toggle``."""
        ...

    def get_state(self) -> Dict[str, Any]:
        """The backend's observable state (at least ``manipulation_mode`` and ``held_object``)."""
        ...

    def reset(self) -> None:
        """Drop any hold and return to the episode's initial manipulation state."""
        ...


BackendFactory = Callable[..., ManipulationBackend]

class BackendRegistry:
    """Mode name -> backend factory. Names are case-insensitive. Thread-safe."""

    def __init__(self) -> None:
        self._factories: Dict[str, BackendFactory] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(mode: str) -> str:
        if not isinstance(mode, str) or not mode.strip():
            raise ValueError(f'a backend mode is a non-empty string, got {mode!r}')
        return mode.strip().lower()

    def register(self, mode: str, factory: BackendFactory, *, overwrite: bool = False) -> None:
        """Install `factory` under `mode`. An existing entry is replaced
        only with ``overwrite=True``."""
        key = self._key(mode)
        if not callable(factory):
            raise TypeError(f'backend factory for {key!r} must be callable')
        with self._lock:
            if key in self._factories and not overwrite:
                raise ValueError(f'a backend is already registered for {key!r}; '
                                 'pass overwrite=True to replace it')
            self._factories[key] = factory

    def unregister(self, mode: str) -> None:
        with self._lock:
            self._factories.pop(self._key(mode), None)

    def factory(self, mode: str) -> BackendFactory:
        key = self._key(mode)
        with self._lock:
            factory = self._factories.get(key)
        if factory is None:
            raise KeyError(f'no manipulation backend registered for {key!r}; available: {self.available()}')
        return factory

    def create(self, mode: str, **kwargs: Any) -> ManipulationBackend:
        """A backend from the factory of `mode`, called with `kwargs`; it must satisfy `ManipulationBackend`."""
        backend = self.factory(mode)(**kwargs)
        if not isinstance(backend, ManipulationBackend):
            raise TypeError(f'the {self._key(mode)!r} factory returned {type(backend).__name__}, '
                            'which does not satisfy ManipulationBackend')
        return backend

    def available(self) -> Tuple[str, ...]:
        """Every registered mode name, sorted."""
        with self._lock:
            return tuple(sorted(self._factories))

    def is_registered(self, mode: str) -> bool:
        with self._lock:
            return self._key(mode) in self._factories

    def __contains__(self, mode: object) -> bool:
        return isinstance(mode, str) and bool(mode.strip()) and self.is_registered(mode)

    def __repr__(self) -> str:
        return f'BackendRegistry({list(self.available())})'


#: The process-wide registry. ``'all_magic'`` / ``'magic'`` are added by `magic_backend`.
BACKENDS = BackendRegistry()


def normalize_result(raw: Any, *, object_id: Optional[str] = None,
                     empty_reason: str = 'no_result') -> BackendActionResult:
    """Any manager's return value as a `BackendActionResult`.

    Accepts a `BackendActionResult` (returned unchanged), a result object with ``ok`` / ``reason`` /
    ``object_id`` / optional ``status`` / ``destination`` (`grasp.GraspResult`, the legacy managers'
    results), a mapping with the same keys, a bool, or None (a rejection with `empty_reason`). A status outside
    `ACTION_STATUSES` (``'observed'``, ``'placed'`` ...) is kept in ``details['raw_status']`` and the result's
    status follows ``ok``: ``completed`` or ``rejected``.
    """
    if isinstance(raw, BackendActionResult):
        return raw
    if raw is None:
        return BackendActionResult.rejected(empty_reason, object_id)
    if isinstance(raw, bool):
        return BackendActionResult(raw, 'completed' if raw else 'rejected', None, object_id)
    get = raw.get if isinstance(raw, Mapping) else (lambda name, default=None: getattr(raw, name, default))
    ok = bool(get('ok', False))
    reason = get('reason')
    reason = None if reason is None else str(reason)
    oid = get('object_id')
    oid = object_id if oid is None else str(oid)
    details: Dict[str, Any] = {}
    destination = get('destination')
    if destination is not None:
        details['destination'] = destination
    raw_status = get('status')
    if raw_status in ACTION_STATUSES and (raw_status in ('completed', 'in_progress')) == ok:
        status = raw_status
    else:
        status = 'completed' if ok else 'rejected'
        if raw_status is not None:
            details['raw_status'] = raw_status
            if not ok and raw_status in ('failed', 'error'):
                status = 'failed'
    return BackendActionResult(ok, status, reason, oid, details)


__all__ = [
    'ACTION_STATUSES', 'ALL_MAGIC', 'BACKENDS', 'BackendActionResult', 'BackendFactory', 'BackendRegistry',
    'ManipulationBackend', 'normalize_result',
]
