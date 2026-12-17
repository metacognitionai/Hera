"""Standalone client for a HERA env server (`scripts/serve_hera_env.py`): drive a HERA episode from
your model process.

Copy this one file into your model environment; it needs only ``websockets`` (>= 11, the sync API),
``msgpack`` and ``numpy`` (no HERA, Isaac Sim or gymnasium imports)::

    from hera_env_client import HeraEnvClient      # this file, renamed or on sys.path

    with HeraEnvClient('ws://sim-host:8765') as env:
        spec = env.spec()                           # observation / action layout (names, shapes, units)
        obs, info = env.reset(seed=0)
        while True:
            chunk = my_policy(obs)                  # one action or a list / (T, D) array of actions
            obs, reward, terminated, truncated, info = env.step(chunk)
            if terminated or truncated:
                break

``reset`` / ``step`` / ``spec`` / ``close`` mirror ``evaluation_benchmarks.vla.env.HeraEnv`` (gymnasium
API; ``step`` takes a single action or an action chunk that the server executes in order at the env's
control rate and returns the observation after the last one). Observations arrive as numpy arrays
(``obs['images'][cam]`` uint8 HxWx3, ``obs['depth'][cam]`` float32 HxW metres, ``obs['proprio']``
float32 with ``obs['proprio_names']``, ``obs['instruction']``, ...; ``spec()`` is authoritative).

Wire format (examples/vla/README.md): one msgpack frame per request / reply, numpy arrays encoded
exactly as OpenPI's ``openpi_client.msgpack_numpy``; on connect the server sends a metadata frame
(`HeraEnvClient.metadata`). An error on the server side comes back as an error reply and is raised
here as `HeraEnvError` (``.type``, ``.message``, ``.remote_traceback`` when the server runs with
``--debug-errors``); the connection stays usable. A ``step`` after the episode terminated / was
truncated is refused with type ``EpisodeOver``: call ``reset()``. The spec is cached per client and
dropped when a reset changes it (reset options, or a new ``info['spec_revision']``).
A lost connection raises `HeraEnvConnectionError`; `reconnect()` opens a new session (the server keeps
its env: call ``reset()`` before stepping again, since the last step's outcome is unknown).
Only one client drives a server at a time: a busy server is retried until ``connect_timeout``.

This file keeps its own copy of the codec (identical to ``evaluation_benchmarks.vla.protocol``; the
HERA test suite checks that the two stay byte-identical).
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import inspect
import logging
import pathlib
import time
from typing import Any, Dict, Mapping, Optional, Tuple

import msgpack
import numpy as np
import websockets
import websockets.sync.client

__all__ = ['HeraEnvClient', 'HeraEnvError', 'HeraEnvConnectionError', 'HeraEnvBusyError', 'packb', 'unpackb',
           'PROTOCOL', 'PROTOCOL_VERSION']

logger = logging.getLogger(__name__)

PROTOCOL = 'hera-env'
PROTOCOL_VERSION = 1
DEFAULT_URI = 'ws://localhost:8765'
SERVER_BUSY = 'ServerBusy'
CLOSE_BUSY = 1013


# ----------------------------------------------------------------------
# codec: OpenPI-compatible msgpack + numpy (same bytes as evaluation_benchmarks.vla.protocol)
# ----------------------------------------------------------------------

def pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ('V', 'O', 'c'):
        raise ValueError(f'Unsupported dtype: {obj.dtype}')
    if isinstance(obj, np.ndarray):
        return {
            b'__ndarray__': True,
            b'data': obj.tobytes(),
            b'dtype': obj.dtype.str,
            b'shape': obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b'__npgeneric__': True,
            b'data': obj.item(),
            b'dtype': obj.dtype.str,
        }
    return obj


def _default(obj):
    packed = pack_array(obj)
    if packed is not obj:
        return packed
    if isinstance(obj, (set, frozenset)):
        items = list(obj)
        try:
            return sorted(items)
        except TypeError:
            return items
    if isinstance(obj, pathlib.PurePath):
        return str(obj)
    if isinstance(obj, enum.Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    return obj


def unpack_array(obj, copy: bool = True):
    if b'__ndarray__' in obj:
        array = np.ndarray(buffer=obj[b'data'], dtype=np.dtype(obj[b'dtype']), shape=obj[b'shape'])
        return array.copy() if copy else array
    if b'__npgeneric__' in obj:
        return np.dtype(obj[b'dtype']).type(obj[b'data'])
    return obj


def packb(obj, **kwargs) -> bytes:
    kwargs.setdefault('default', _default)
    return msgpack.packb(obj, **kwargs)


def unpackb(data, copy: bool = True, **kwargs):
    kwargs.setdefault('object_hook', functools.partial(unpack_array, copy=copy))
    kwargs.setdefault('strict_map_key', False)
    return msgpack.unpackb(data, **kwargs)


# ----------------------------------------------------------------------
# errors
# ----------------------------------------------------------------------

class HeraEnvError(RuntimeError):
    """The server answered a request with an error reply."""

    def __init__(self, error_type: str, message: str, remote_traceback: Optional[str] = None,
                 cmd: Optional[str] = None):
        self.type = str(error_type)
        self.message = str(message)
        self.remote_traceback = remote_traceback
        self.cmd = cmd
        super().__init__(f'{self.type}: {self.message}' + (f' (cmd {cmd!r})' if cmd else ''))


class HeraEnvConnectionError(ConnectionError):
    """No connection to the server (refused, timed out, busy or lost)."""


class HeraEnvBusyError(HeraEnvConnectionError):
    """The server already has a client."""


# ----------------------------------------------------------------------
# connection helpers (websockets 11 .. 15 sync API)
# ----------------------------------------------------------------------

def _normalize_uri(uri: str) -> str:
    uri = str(uri)
    return uri if uri.startswith(('ws://', 'wss://')) else f'ws://{uri}'


def _connect_kwargs(api_key: Optional[str], open_timeout: Optional[float], ping_interval: Optional[float] = 20.0,
                    ping_timeout: Optional[float] = None) -> Dict[str, Any]:
    # keepalive options exist in the sync API from websockets 15 on (dropped below when not accepted):
    # ping, but never close on a slow pong (the server may be busy booting Isaac Sim for minutes)
    wanted: Dict[str, Any] = {'compression': None, 'max_size': None, 'open_timeout': open_timeout,
                              'ping_interval': ping_interval, 'ping_timeout': ping_timeout}
    if api_key:
        wanted['additional_headers'] = {'Authorization': f'Api-Key {api_key}'}
    try:
        accepted = inspect.signature(websockets.sync.client.connect).parameters
    except (TypeError, ValueError):  # pragma: no cover - C-implemented connect
        return wanted
    return {k: v for k, v in wanted.items() if k in accepted}


_CONNECT_ERRORS = (ConnectionRefusedError, ConnectionResetError, TimeoutError, OSError,
                   websockets.exceptions.InvalidHandshake)


class HeraEnvClient:
    """Websocket client of `HeraEnvServer` with the HeraEnv methods (module docstring).

    ``connect_timeout``: seconds to keep retrying a refused / busy server (None: forever, like
    OpenPI's client). ``request_timeout``: seconds to wait for one reply (None: forever; the first
    ``reset`` boots Isaac Sim and can take minutes). A timed-out request raises `TimeoutError` and
    its late reply is discarded when it arrives. ``copy_arrays=False`` returns read-only arrays that
    view the received frame (no copy; OpenPI's behaviour). ``ping_interval`` / ``ping_timeout``: the
    websockets >= 15 keepalive (ignored by older versions); by default it pings every 20 s and never
    drops the connection for a late pong."""

    def __init__(self, uri: str = DEFAULT_URI, *, api_key: Optional[str] = None,
                 connect_timeout: Optional[float] = 300.0, retry_interval: float = 2.0,
                 request_timeout: Optional[float] = None, copy_arrays: bool = True, connect: bool = True,
                 ping_interval: Optional[float] = 20.0, ping_timeout: Optional[float] = None):
        self.uri = _normalize_uri(uri)
        self.api_key = api_key
        self.ping_interval = ping_interval
        self.ping_timeout = ping_timeout
        self.connect_timeout = connect_timeout
        self.retry_interval = float(retry_interval)
        self.request_timeout = request_timeout
        self.copy_arrays = bool(copy_arrays)
        self._ws = None
        self._metadata: Dict[str, Any] = {}
        self._next_id = 0
        self._spec: Optional[Dict[str, Any]] = None
        self.last_reply: Optional[Dict[str, Any]] = None
        if connect:
            self.connect()

    # ------------------------------------------------------------------ connection
    @property
    def metadata(self) -> Dict[str, Any]:
        """The server's metadata frame of the current session."""
        return dict(self._metadata)

    def get_server_metadata(self) -> Dict[str, Any]:  # OpenPI's name
        return self.metadata

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def connect(self) -> Dict[str, Any]:
        """Open a session (retrying until ``connect_timeout``); returns the server metadata."""
        if self._ws is not None:
            return self.metadata
        deadline = None if self.connect_timeout is None else time.monotonic() + float(self.connect_timeout)
        last_error: Optional[BaseException] = None
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                if isinstance(last_error, HeraEnvBusyError):
                    raise last_error
                raise HeraEnvConnectionError(f'could not connect to {self.uri}: {last_error!r}') from last_error
            open_timeout = 10.0 if remaining is None else max(0.1, min(10.0, remaining))
            try:
                ws = websockets.sync.client.connect(self.uri, **_connect_kwargs(
                    self.api_key, open_timeout, self.ping_interval, self.ping_timeout))
            except _CONNECT_ERRORS as exc:
                if _http_status(exc) in (401, 403):
                    raise HeraEnvConnectionError(f'{self.uri} refused the API key (HTTP {_http_status(exc)})') from exc
                last_error = exc
                logger.info('waiting for HERA env server at %s (%r)', self.uri, exc)
            else:
                try:
                    first = ws.recv(timeout=open_timeout) if _recv_accepts_timeout(ws) else ws.recv()
                    metadata = self._decode(first)
                except Exception as exc:  # noqa: BLE001 - dropped during the handshake: retry
                    _close_quietly(ws)
                    last_error = HeraEnvBusyError(f'{self.uri}: {SERVER_BUSY} (closed with 1013)') \
                        if _close_code(exc) == CLOSE_BUSY else exc
                else:
                    if isinstance(metadata, Mapping) and metadata.get('ok') is False:
                        _close_quietly(ws)
                        error = dict(metadata.get('error') or {})
                        last_error = HeraEnvBusyError(f"{self.uri}: {error.get('type')}: {error.get('message')}")
                        if error.get('type') != SERVER_BUSY:
                            raise HeraEnvConnectionError(str(last_error))
                    else:
                        if not isinstance(metadata, Mapping) or metadata.get('protocol') != PROTOCOL:
                            _close_quietly(ws)
                            raise HeraEnvConnectionError(
                                f'{self.uri} is not a HERA env server (metadata {metadata!r:.200})')
                        if int(metadata.get('protocol_version', 0)) != PROTOCOL_VERSION:
                            logger.warning('server protocol version %s, client %s', metadata.get('protocol_version'),
                                           PROTOCOL_VERSION)
                        self._ws = ws
                        self._metadata = dict(metadata)
                        return self.metadata
            time.sleep(self.retry_interval if remaining is None else max(0.0, min(self.retry_interval, remaining)))

    def reconnect(self) -> Dict[str, Any]:
        """Drop the current session (if any) and open a new one."""
        self._drop()
        return self.connect()

    def _drop(self):
        ws, self._ws = self._ws, None
        if ws is not None:
            _close_quietly(ws)

    # ------------------------------------------------------------------ requests
    def _decode(self, frame):
        if isinstance(frame, str):
            raise HeraEnvConnectionError(f'server sent a text frame: {frame[:2000]}')
        return unpackb(frame, copy=self.copy_arrays)

    def request(self, cmd: str, timeout: Optional[float] = None, **fields) -> Dict[str, Any]:
        """Send one request and return its (successful) reply; raises `HeraEnvError` on an error reply."""
        if self._ws is None:
            raise HeraEnvConnectionError(f'not connected to {self.uri} (call connect() / reconnect())')
        self._next_id += 1
        request_id = self._next_id
        timeout = self.request_timeout if timeout is None else timeout
        try:
            self._ws.send(packb({'cmd': cmd, 'id': request_id, **fields}))
            deadline = None if timeout is None else time.monotonic() + float(timeout)
            while True:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                frame = self._ws.recv(timeout=remaining) if remaining is not None else self._ws.recv()
                reply = self._decode(frame)
                if isinstance(reply, Mapping) and reply.get('id') is not None and reply.get('id') != request_id:
                    logger.debug('discarding stale reply %s (waiting for %s)', reply.get('id'), request_id)
                    continue
                break
        except TimeoutError:
            raise
        except websockets.exceptions.ConnectionClosed as exc:
            self._drop()
            raise HeraEnvConnectionError(f'connection to {self.uri} lost during {cmd!r}: {exc}') from exc
        except OSError as exc:
            self._drop()
            raise HeraEnvConnectionError(f'connection to {self.uri} failed during {cmd!r}: {exc!r}') from exc
        if not isinstance(reply, Mapping):
            raise HeraEnvConnectionError(f'malformed reply to {cmd!r}: {reply!r:.200}')
        self.last_reply = dict(reply)
        if not reply.get('ok', False):
            error = reply.get('error') or {}
            if not isinstance(error, Mapping):
                error = {'type': 'Error', 'message': str(error)}
            raise HeraEnvError(error.get('type', 'Error'), error.get('message', ''), error.get('traceback'), cmd)
        return dict(reply)

    # ------------------------------------------------------------------ HeraEnv API
    def spec(self, refresh: bool = False) -> Dict[str, Any]:
        """Observation / action space description (``HeraEnv.spec()``), cached per client (see `reset`)."""
        if self._spec is None or refresh:
            self._spec = self.request('spec')['spec']
        return self._spec

    def reset(self, seed: Optional[int] = None, options: Optional[Mapping] = None,
              timeout: Optional[float] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """``(obs, info)``. Drops the cached spec when `options` are given or the reply's
        ``info['spec_revision']`` differs from the cached spec's (e.g. the first reset bound the robot)."""
        reply = self.request('reset', timeout=timeout, seed=seed, options=dict(options) if options else None)
        info = reply.get('info') or {}
        if self._spec is not None and (options or (isinstance(info, Mapping) and 'spec_revision' in info
                                                   and info.get('spec_revision') != self._spec.get('spec_revision'))):
            self._spec = None
        return reply.get('obs') or {}, info

    def step(self, action, timeout: Optional[float] = None):
        """One action or an action chunk -> ``(obs, reward, terminated, truncated, info)``."""
        reply = self.request('step', timeout=timeout, action=action)
        return (reply.get('obs') or {}, float(reply.get('reward', 0.0)), bool(reply.get('terminated', False)),
                bool(reply.get('truncated', False)), reply.get('info') or {})

    def navigate(self, x=None, y=None, theta=None, *, navigation_id=None, max_steps=8,
                 timeout: Optional[float] = None):
        """Start a relative SE(2) target or continue its fixed navigation_id (<=8 rows)."""
        fields = {'max_steps': max_steps}
        if navigation_id is None:
            fields.update(x=x, y=y, theta=theta)
        else:
            if any(v is not None for v in (x, y, theta)):
                raise ValueError('continuation cannot replace its fixed target')
            fields['navigation_id'] = navigation_id
        return self.request('navigate', timeout=timeout, **fields)

    def cancel_navigation(self, navigation_id, timeout: Optional[float] = None):
        """Zero-tick cancellation; does not claim the robot has physically stopped."""
        return self.request('cancel_navigation', timeout=timeout, navigation_id=navigation_id)

    def ping(self, timeout: Optional[float] = 10.0) -> Dict[str, Any]:
        return self.request('ping', timeout=timeout)

    def close(self, shutdown: bool = False, timeout: Optional[float] = 30.0) -> None:
        """End the session. ``shutdown=True`` also asks the server to close its env and exit."""
        if self._ws is None:
            return
        try:
            self.request('close', timeout=timeout, shutdown=bool(shutdown))
        except (HeraEnvConnectionError, HeraEnvError, TimeoutError) as exc:
            logger.info('close: %r', exc)
        finally:
            self._drop()

    def __enter__(self) -> 'HeraEnvClient':
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):  # pragma: no cover - best effort
        try:
            self._drop()
        except Exception:  # noqa: BLE001
            pass


def _close_code(exc) -> Optional[int]:
    """Close code the peer sent with a ConnectionClosed (websockets >= 10 ``rcvd``, older ``code``)."""
    rcvd = getattr(exc, 'rcvd', None)
    code = getattr(rcvd, 'code', None) if rcvd is not None else getattr(exc, 'code', None)
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _http_status(exc) -> Optional[int]:
    """HTTP status of a rejected handshake (websockets' legacy and new exception shapes)."""
    status = getattr(exc, 'status_code', None)
    if status is None:
        status = getattr(getattr(exc, 'response', None), 'status_code', None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _recv_accepts_timeout(ws) -> bool:
    try:
        return 'timeout' in inspect.signature(ws.recv).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False


def _close_quietly(ws) -> None:
    try:
        ws.close()
    except Exception:  # noqa: BLE001
        pass
