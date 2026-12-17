"""HERA VLA bridge wire protocol: msgpack + numpy frames over websockets.

Two bridges share this codec (examples/vla/README.md has the walk-through):

(a) **Env server** (`vla.server.HeraEnvServer`, `vla.client.HeraEnvClient`): HERA serves a `HeraEnv`,
    the MODEL process is the websocket client and drives the loop. One binary frame per request and
    per reply.

    * on connect the server sends one metadata frame (OpenPI convention) ::

          {'protocol': 'hera-env', 'protocol_version': 1, 'commands': [...], 'env': <class name>,
           'session': <n>, 'episode_active': bool, ...server-specific keys}

      A server that already has a client sends ``{'ok': False, 'protocol': 'hera-env',
      'error': {'type': 'ServerBusy', ...}}`` instead and closes the connection (code 1013).
    * requests ``{'cmd': <command>, 'id': <int, echoed>, ...}``; ``cmd`` is one of `ENV_COMMANDS`:

      ======== ======================================= =================================================
      cmd      request fields                          reply fields (besides ok/cmd/id/server_timing)
      ======== ======================================= =================================================
      spec     -                                       spec: HeraEnv.spec() (JSON-serialisable)
      reset    seed: int|None, options: dict|None      obs, info
      step     action: one action or a chunk (list /   obs, reward: float, terminated: bool,
               2-D array, executed in order)           truncated: bool, info
      observe  -                                       obs, info (zero physics)
      navigate x,y,theta (start-frame m,m,rad), or       navigation receipt, rows: every completed
               navigation_id for continuation;         control reply with action/obs/reward/
               max_steps: 1..8                         terminated/truncated/info
      cancel_navigation navigation_id                  receipt, rows:[] (zero physics)
      close    shutdown: bool (stop the server and     shutdown: bool; the server then closes the
               close the env, if the server allows)    connection (the env stays up unless shutdown)
               end_reason: 'agent_stop' (optional;     end_reason, already_ended, termination
               requires shutdown; seals at native      (only when explicit finalization requested)
               clock without stepping or rendering)
      ping     -                                       episode_active, resets, steps, busy
      ======== ======================================= =================================================

    * every reply has ``ok``; a failed request is ``{'ok': False, 'cmd', 'id', 'error': {'type',
      'message', 'traceback'}}`` and the connection stays usable (`ERROR_TYPES` are the server's own
      error types, e.g. ``EpisodeOver`` for a ``step`` after the episode terminated / was truncated;
      an exception raised by the env is reported with its class name). ``traceback`` is None unless
      the server runs with ``debug_errors`` (it would disclose server paths).

(b) **Policy client** (`vla.policy_client.WebsocketPolicyClient`): the MODEL runs an OpenPI policy
    server (``openpi.serving.websocket_policy_server``); HERA connects as the client. OpenPI's
    protocol: metadata frame on connect, then ``packb(obs)`` -> ``packb(action dict)`` (``'actions'``
    = the chunk); a text frame from the server is a traceback, after which the server closes.

Codec: byte-compatible with OpenPI's ``openpi_client.msgpack_numpy`` (itself adapted from
msgpack-numpy, without the pickle fallback). An ``np.ndarray`` travels as the map
``{b'__ndarray__': True, b'data': arr.tobytes(), b'dtype': arr.dtype.str, b'shape': arr.shape}``, a
numpy scalar as ``{b'__npgeneric__': True, b'data': x.item(), b'dtype': x.dtype.str}``; object, void
and complex dtypes are refused. For every input OpenPI's ``packb`` accepts, `packb` here produces the
same bytes (tests/test_vla_bridge.py cross-checks against a copy of their functions); on top of it
`packb` also accepts sets (sorted when possible), ``pathlib`` paths, enums and dataclasses, which it
lowers to plain msgpack types, so the output always decodes with OpenPI's ``unpackb``. `unpackb`
returns writable copies by default (``copy=False``: read-only views of the frame, OpenPI's behaviour).
Frames carry map keys as strings: `to_wire` stringifies other keys (OpenPI's unpacker refuses them).

`vla.client` carries its own copy of the codec so it runs with websockets + msgpack + numpy only; the
test suite checks that both copies stay byte-identical.

Pure Python (msgpack + numpy); importable before SimulationApp.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import math
import pathlib
import traceback as _traceback
from typing import Any, Dict, Mapping, Optional

import msgpack
import numpy as np

PROTOCOL = 'hera-env'
PROTOCOL_VERSION = 1
DEFAULT_ENV_PORT = 8765          # HeraEnvServer (serve_hera_env.py)
DEFAULT_POLICY_PORT = 8000       # OpenPI's scripts/serve_policy.py default
ENV_COMMANDS = ('spec', 'reset', 'step', 'observe', 'navigate', 'cancel_navigation', 'close', 'ping')
HEALTH_PATH = '/healthz'         # plain HTTP GET -> 200 "OK\n" (OpenPI's health check)

# error types the server itself raises (env exceptions keep their own class name)
BAD_REQUEST = 'BadRequest'
UNKNOWN_COMMAND = 'UnknownCommand'
RESET_REQUIRED = 'ResetRequired'
EPISODE_OVER = 'EpisodeOver'
SERVER_BUSY = 'ServerBusy'
SHUTTING_DOWN = 'ServerShuttingDown'
UNAUTHORIZED = 'Unauthorized'
ENCODE_ERROR = 'EncodeError'
ERROR_TYPES = (BAD_REQUEST, UNKNOWN_COMMAND, RESET_REQUIRED, EPISODE_OVER, SERVER_BUSY, SHUTTING_DOWN, UNAUTHORIZED,
               ENCODE_ERROR)

CLOSE_BUSY = 1013                # websocket close code "try again later"
CLOSE_INTERNAL_ERROR = 1011


# ----------------------------------------------------------------------
# codec (keep in sync with vla/client.py; tests/test_vla_bridge.py compares them)
# ----------------------------------------------------------------------

def pack_array(obj):
    """msgpack ``default`` hook: numpy arrays / scalars as OpenPI encodes them; other objects unchanged."""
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
    """`pack_array` plus lowering of a few Python types msgpack does not know (never numpy-related)."""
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
    return obj  # msgpack raises TypeError: can not serialize


def unpack_array(obj, copy: bool = True):
    """msgpack ``object_hook``: the inverse of `pack_array`."""
    if b'__ndarray__' in obj:
        array = np.ndarray(buffer=obj[b'data'], dtype=np.dtype(obj[b'dtype']), shape=obj[b'shape'])
        return array.copy() if copy else array
    if b'__npgeneric__' in obj:
        return np.dtype(obj[b'dtype']).type(obj[b'data'])
    return obj


def Packer(**kwargs) -> msgpack.Packer:  # noqa: N802 (OpenPI's name)
    kwargs.setdefault('default', _default)
    return msgpack.Packer(**kwargs)


def packb(obj, **kwargs) -> bytes:
    kwargs.setdefault('default', _default)
    return msgpack.packb(obj, **kwargs)


def unpackb(data, copy: bool = True, **kwargs):
    kwargs.setdefault('object_hook', functools.partial(unpack_array, copy=copy))
    kwargs.setdefault('strict_map_key', False)
    return msgpack.unpackb(data, **kwargs)


# ----------------------------------------------------------------------
# sanitising env outputs for the wire / for JSON result files
# ----------------------------------------------------------------------

_MAX_DEPTH = 64


def to_wire(obj, _depth: int = 0):
    """`obj` as plain msgpack-able data: dict keys as strings, tuples/sets as lists, unknown objects as
    their ``repr``; numpy arrays and scalars are kept (the codec carries them), object arrays become
    lists. Used on everything the env returns, so a stray Python object in ``info`` never breaks a
    reply."""
    if _depth > _MAX_DEPTH:
        return repr(obj)
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ('O', 'V'):
            return [to_wire(x, _depth + 1) for x in obj.tolist()] if obj.dtype.kind == 'O' else repr(obj)
        if obj.dtype.kind == 'c':
            return to_wire(np.stack([obj.real, obj.imag], axis=-1), _depth + 1)
        return obj
    if isinstance(obj, np.generic):
        if obj.dtype.kind in ('O', 'V', 'c'):
            return repr(obj)
        return obj
    if isinstance(obj, Mapping):
        return {(k if isinstance(k, str) else str(k)): to_wire(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_wire(x, _depth + 1) for x in obj]
    if isinstance(obj, (set, frozenset)):
        items = [to_wire(x, _depth + 1) for x in obj]
        try:
            return sorted(items)
        except TypeError:
            return items
    if isinstance(obj, (bytearray, memoryview)):
        return bytes(obj)
    if isinstance(obj, pathlib.PurePath):
        return str(obj)
    if isinstance(obj, enum.Enum):
        return to_wire(obj.value, _depth + 1)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_wire(dataclasses.asdict(obj), _depth + 1)
    for name in ('to_dict', '_asdict'):
        function = getattr(obj, name, None)
        if callable(function):
            try:
                return to_wire(function(), _depth + 1)
            except Exception:  # noqa: BLE001 - fall back to repr
                break
    return repr(obj)


def to_jsonable(obj, _depth: int = 0):
    """`obj` as JSON-serialisable data (arrays -> nested lists, non-finite floats -> None, bytes ->
    a length note): for result files."""
    obj = to_wire(obj, _depth)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist(), _depth + 1)
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item(), _depth + 1)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, bytes):
        return f'<{len(obj)} bytes>'
    if isinstance(obj, dict):
        return {k: to_jsonable(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(x, _depth + 1) for x in obj]
    return obj


# ----------------------------------------------------------------------
# requests / replies
# ----------------------------------------------------------------------

class ProtocolError(RuntimeError):
    """A frame that does not follow this protocol."""


class RemoteError(RuntimeError):
    """An error reply (``ok: False``) from the other side."""

    def __init__(self, error_type: str, message: str, remote_traceback: Optional[str] = None,
                 cmd: Optional[str] = None):
        self.type = str(error_type)
        self.message = str(message)
        self.remote_traceback = remote_traceback
        self.cmd = cmd
        super().__init__(f'{self.type}: {self.message}' + (f' (cmd {cmd!r})' if cmd else ''))


def make_request(cmd: str, request_id: Optional[int] = None, **fields) -> Dict[str, Any]:
    request = {'cmd': str(cmd), **fields}
    if request_id is not None:
        request['id'] = int(request_id)
    return request


def _echo(request: Optional[Mapping]) -> Dict[str, Any]:
    request = request if isinstance(request, Mapping) else {}
    cmd = request.get('cmd')
    return {'cmd': cmd if isinstance(cmd, str) else None, 'id': request.get('id')}


def make_reply(request: Optional[Mapping], **fields) -> Dict[str, Any]:
    return {'ok': True, **_echo(request), **fields}


def make_error(request: Optional[Mapping], error_type: str, message: str,
               traceback: Optional[str] = None) -> Dict[str, Any]:
    return {'ok': False, **_echo(request),
            'error': {'type': str(error_type), 'message': str(message), 'traceback': traceback}}


def error_from_exception(request: Optional[Mapping], exc: BaseException, include_traceback: bool = True) -> Dict[str, Any]:
    tb = ''.join(_traceback.format_exception(type(exc), exc, exc.__traceback__)) if include_traceback else None
    return make_error(request, type(exc).__name__, str(exc) or repr(exc), tb)


def raise_for_error(reply: Mapping) -> Mapping:
    """`reply` itself when ``ok``; otherwise raise `RemoteError` with the reply's error."""
    if not isinstance(reply, Mapping):
        raise ProtocolError(f'expected a map reply, got {type(reply).__name__}')
    if reply.get('ok', False):
        return reply
    error = reply.get('error') or {}
    if not isinstance(error, Mapping):
        error = {'type': 'Error', 'message': str(error)}
    raise RemoteError(error.get('type', 'Error'), error.get('message', ''), error.get('traceback'), reply.get('cmd'))


def validate_request(request) -> Optional[Dict[str, Any]]:
    """None when `request` is a well-formed env request, else the error reply to send."""
    if not isinstance(request, Mapping):
        return make_error(None, BAD_REQUEST, f'a request must be a map, got {type(request).__name__}')
    cmd = request.get('cmd')
    if not isinstance(cmd, str):
        return make_error(request, BAD_REQUEST, "a request needs a string 'cmd'")
    if cmd not in ENV_COMMANDS:
        return make_error(request, UNKNOWN_COMMAND, f'unknown cmd {cmd!r}; expected one of {list(ENV_COMMANDS)}')
    if request.get('id') is not None and not isinstance(request.get('id'), (int, np.integer)):
        return make_error(request, BAD_REQUEST, "'id' must be an integer")
    if cmd == 'step' and 'action' not in request:
        return make_error(request, BAD_REQUEST, "a step request needs an 'action' (one action or a chunk)")
    if cmd == 'step' and request.get('capture', 'full') not in ('full', 'state'):
        return make_error(request, BAD_REQUEST, "capture must be 'full' or 'state'")
    if cmd in ('navigate', 'cancel_navigation'):
        allowed = {'cmd', 'id', 'navigation_id'}
        if cmd == 'navigate':
            allowed.update(('x', 'y', 'theta', 'max_steps'))
            steps = request.get('max_steps', 8)
            if type(steps) is not int or not 1 <= steps <= 8:
                return make_error(request, BAD_REQUEST, "max_steps must be an integer in [1,8]")
            if request.get('navigation_id') is None:
                from .navigation import validate_goal
                try:
                    validate_goal(request.get('x'), request.get('y'), request.get('theta'))
                except ValueError as exc:
                    return make_error(request, BAD_REQUEST, str(exc))
            elif any(k in request for k in ('x', 'y', 'theta')):
                return make_error(request, BAD_REQUEST, "continuation cannot replace its fixed target")
        if cmd == 'cancel_navigation' or request.get('navigation_id') is not None:
            nid = request.get('navigation_id')
            if not isinstance(nid, str) or not 1 <= len(nid) <= 80:
                return make_error(request, BAD_REQUEST, "navigation_id must be a nonempty string")
        if set(request)-allowed:
            return make_error(request, BAD_REQUEST, "unknown navigation request fields")
    if cmd == 'reset':
        seed, options = request.get('seed'), request.get('options')
        if seed is not None and not isinstance(seed, (int, np.integer)):
            return make_error(request, BAD_REQUEST, "'seed' must be an integer or None")
        if options is not None and not isinstance(options, Mapping):
            return make_error(request, BAD_REQUEST, "'options' must be a map or None")
    return None


def normalize_uri(uri_or_host: str, port: Optional[int] = None, default_port: Optional[int] = None) -> str:
    """OpenPI's rule: ``'host'`` / ``'host:port'`` get ``ws://``; ``port`` is appended when given."""
    uri = str(uri_or_host)
    if not uri.startswith(('ws://', 'wss://')):
        uri = f'ws://{uri}'
    if port is not None:
        uri += f':{int(port)}'
    elif default_port is not None and ':' not in uri.split('://', 1)[1].split('/', 1)[0]:
        uri += f':{int(default_port)}'
    return uri


def api_key_header(api_key: Optional[str]) -> Optional[Dict[str, str]]:
    """The header OpenPI's client sends (``Authorization: Api-Key <key>``)."""
    return {'Authorization': f'Api-Key {api_key}'} if api_key else None
