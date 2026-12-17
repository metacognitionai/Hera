"""Evaluate an OpenPI-style policy server on HERA episodes: HERA is the websocket CLIENT.

The model runs an OpenPI-compatible policy server (``openpi.serving.websocket_policy_server``, or any
server speaking its protocol: metadata frame on connect, then ``packb(obs) -> packb({'actions': chunk,
...})``; see `vla.protocol`). HERA connects with `WebsocketPolicyClient` (wire-compatible with
``openpi_client.websocket_client_policy.WebsocketClientPolicy``) and `run_policy_episodes` closes the loop:

    obs, info = env.reset()                              # a HeraEnv (or anything with its interface)
    request   = mapping.obs_to_policy(obs)               # HERA obs -> the policy's expected keys
    response  = policy.infer(request)                    # {'actions': (T, D) chunk, ...}
    actions   = mapping.policy_to_actions(response)      # chunk -> list of HeraEnv actions
    obs, reward, terminated, truncated, info = env.step(actions)   # executed in order at control_hz

`ObsActionMapping` is the configurable glue (JSON or Python config; `DEFAULT_MAPPING`, also shipped as
examples/vla/mapping_default.json):

``images``      ``{policy_key: {source: camera, size: [H, W] | null, resize: 'pad'|'stretch'|'none',
                layout: 'HWC'|'CHW', optional: bool}}`` from ``obs['images']`` (uint8 RGB; 'pad' is
                OpenPI's ``image_tools.resize_with_pad``: aspect kept, zero padding, bilinear).
``depth``       ``{policy_key: {source: camera, size, resize, clip: [lo, hi], nan_to: 0.0, channel: bool}}``
                from ``obs['depth']`` (float32 metres; nearest-neighbour resize).
``state``       ``{policy_key: {source: 'proprio', names: [..] | null, indices: [..] | null, parts: [..],
                pad_to: int, dtype}}``: a flat vector; ``names`` pick entries of ``obs['proprio']`` by
                ``obs['proprio_names']``; ``parts`` concatenates several such specs; ``source`` is a
                dotted path into the observation (e.g. ``'imu.linear_acceleration'``).
``prompt``      ``{key: 'prompt', source: 'transcript', default: ''}`` (null: no prompt). ``transcript``
                is every message delivered this episode (requests and replies, never cleared), the
                right prompt for a memoryless policy; ``instruction`` is only the unacknowledged
                requests.
``passthrough`` ``{policy_key: obs_path}`` (renames, e.g. ``{'observation/sim_time': 'sim_time'}``).
``constants``   ``{policy_key: value}``.  ``nest_keys``: split policy keys on '.' into nested dicts.
``action``      ``key`` ('actions'), ``execute_steps`` (rows of the chunk to execute before re-querying;
                null = all: OpenPI's open-loop horizon), ``format``:

                * ``'fields'``: HeraEnv dict actions built from columns: ``fields`` maps an action
                  field to a column (int), a column range ``[start, stop]`` or a nested map (e.g.
                  ``{'joints': {'lift': 2, 'arm_extension': 3}}``); ``transforms`` ``{field path:
                  {scale, offset, clip}}`` (dotted paths for nested fields);
                * ``'flat'``: each row (``columns: [start, stop]`` or all) is passed as the env's flat
                  vector action (``spec()['action']`` gives its index order for the env's action mode);

                NaN elements pass through (HERA: "no command" for that element), infinities are refused;

                ``command``: optional discrete head ``{key: 'command_id', noop: 0, table: null | [...]}``:
                the response's per-row (or scalar: first row only) integer id. With ``table: null`` the
                id goes to the env as the action's ``command_id`` (HERA's documented enum,
                ``vla.adapters.COMMANDS``, published in ``spec()``); a ``table`` list maps the policy's
                own ids to command dicts instead (strings such as ``'say:ask_entry'`` are expanded),
                sent as the action's ``command`` (DemoContext.act); ``text_key`` names a response key
                holding the text of a ``say``. ``noop`` (and negative ids / NaN) = no command.
``env``         the HeraEnvConfig settings the mapping was written for (``action_mode``, ``cameras``,
                ``gripper_grasp``, ``control_hz``, ...): scripts/run_vla_policy.py applies every key that
                is a HeraEnvConfig field as a default (an explicit command-line flag wins; unknown keys
                are reported) and `check_against_spec` checks them against the env.

The default mapping speaks the LIBERO/DROID-style OpenPI keys (``observation/image``,
``observation/wrist_image``, ``observation/state``, ``prompt`` = the transcript) and expects a (T, 9)
chunk in the env's ``ee_delta`` mode: ``[v_forward, yaw_rate, dx, dy, dz, dyaw, dpitch, droll,
gripper]`` (dict-form fields, so it does not depend on the embodiment's flat layout) plus an optional
per-row ``command_id`` head passed through to the env's enum. Its env block turns on
``gripper_grasp``, so a policy with only a continuous gripper output can pick things up (closing the
gripper grasps, opening releases). ``execute_steps: null`` executes the whole chunk open-loop before the
next query (the policy is queried once per chunk); set it lower (OpenPI's LIBERO example replans every
5 steps) for closed-loop behaviour at the cost of more queries.

Privileged data never reaches the policy: the mapping reads only the observation (never ``info``); the
evaluator summary is written to the result files (`vla.results`).
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import websockets
import websockets.sync.client

from . import protocol as P
from .imaging import resize_image as _resize_image
from .results import EpisodeRecorder, env_outbox, evaluator_summary, write_json

logger = logging.getLogger(__name__)

from ..core.assets import REPO_ROOT as ROOT

DEFAULT_MAPPING_PATH = ROOT / 'examples' / 'vla' / 'mapping_default.json'

DEFAULT_MAPPING: Dict[str, Any] = {
    'name': 'hera_openpi_default',
    'description': ('LIBERO/DROID-style OpenPI keys; prompt = the transcript (every delivered message); (T, 9) '
                    'ee_delta chunk [v_forward m/s, yaw_rate rad/s, dx, dy, dz (m, robot base frame), dyaw, dpitch, '
                    'droll (rad), gripper 0 closed..1 open] plus an optional per-row integer command_id head. '
                    'gripper_grasp: closing the gripper grasps, opening releases. execute_steps null: the whole '
                    'chunk runs open-loop before the next query.'),
    'env': {'action_mode': 'ee_delta', 'cameras': ['head_rgbd', 'gripper_rgbd'], 'gripper_grasp': True},
    'images': {
        'observation/image': {'source': 'head_rgbd', 'size': [224, 224], 'resize': 'pad', 'layout': 'HWC'},
        'observation/wrist_image': {'source': 'gripper_rgbd', 'size': [224, 224], 'resize': 'pad', 'layout': 'HWC'},
    },
    'depth': {},
    'state': {'observation/state': {'source': 'proprio', 'names': None}},
    'prompt': {'key': 'prompt', 'source': 'transcript', 'default': ''},
    'passthrough': {},
    'constants': {},
    'nest_keys': False,
    'action': {
        'key': 'actions',
        'execute_steps': None,
        'format': 'fields',
        'fields': {'base': [0, 2], 'ee_delta': [2, 5], 'wrist_delta': [5, 8], 'gripper': 8},
        'transforms': {'gripper': {'clip': [0.0, 1.0]}},
        'columns': None,
        'command': {'key': 'command_id', 'noop': 0, 'table': None, 'text_key': None},
    },
}


class MappingError(ValueError):
    """The observation or the policy response does not fit the mapping."""


class PolicyServerError(RuntimeError):
    """The policy server reported an error (OpenPI: a text frame with the traceback)."""


class PolicyConnectionError(ConnectionError):
    """No connection to the policy server (refused, timed out or lost)."""


# ----------------------------------------------------------------------
# OpenPI-compatible websocket policy client
# ----------------------------------------------------------------------

def is_server_error_close(exc) -> bool:
    """True when a ConnectionClosed is the policy server reporting an error (close code 1011 received,
    OpenPI's "Internal server error"), False for a lost connection, including a keepalive timeout (which
    websockets also closes with 1011, reason "keepalive ping timeout")."""
    rcvd = getattr(exc, 'rcvd', None)
    sent = getattr(exc, 'sent', None)
    if getattr(rcvd, 'code', None) != P.CLOSE_INTERNAL_ERROR:
        return False
    reasons = ' '.join(str(getattr(frame, 'reason', '') or '') for frame in (rcvd, sent)).lower()
    return 'keepalive' not in reasons and 'ping timeout' not in reasons

def _connect_kwargs(api_key: Optional[str], open_timeout: Optional[float], ping_interval: Optional[float] = 20.0,
                    ping_timeout: Optional[float] = None) -> Dict[str, Any]:
    """Keyword arguments for ``websockets.sync.client.connect``, restricted to what the installed version
    accepts (the keepalive options exist in the sync API from websockets 15 on)."""
    wanted: Dict[str, Any] = {'compression': None, 'max_size': None, 'open_timeout': open_timeout,
                              'ping_interval': ping_interval, 'ping_timeout': ping_timeout}
    headers = P.api_key_header(api_key)
    if headers:
        wanted['additional_headers'] = headers
    try:
        accepted = inspect.signature(websockets.sync.client.connect).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return wanted
    return {k: v for k, v in wanted.items() if k in accepted}


class WebsocketPolicyClient:
    """Client of an OpenPI policy server (same wire as ``openpi_client.WebsocketClientPolicy``).

    ``WebsocketPolicyClient('ws://gpu-host:8000')`` or ``('gpu-host', 8000)``. Unlike OpenPI's client
    (which waits forever) the constructor gives up after ``connect_timeout`` s (None: forever) and a
    lost connection raises `PolicyConnectionError` (`reconnect()` opens a new one); ``request_timeout``
    bounds one ``infer`` (None: forever). A close with code 1011 is a server error (OpenPI sends its
    traceback, then closes with 1011) unless its reason is a keepalive timeout, which is a lost
    connection (reconnected by `run_policy_episodes`). ``ping_interval`` / ``ping_timeout`` are this
    client's own keepalive, passed on only where the installed websockets supports it in the sync API
    (>= 15); the default pings every 20 s and never gives up on a slow pong (a busy peer is not dead)."""

    def __init__(self, uri: str = f'ws://localhost:{P.DEFAULT_POLICY_PORT}', port: Optional[int] = None, *,
                 api_key: Optional[str] = None, connect_timeout: Optional[float] = 300.0,
                 retry_interval: float = 2.0, request_timeout: Optional[float] = None, connect: bool = True,
                 ping_interval: Optional[float] = 20.0, ping_timeout: Optional[float] = None):
        self.uri = P.normalize_uri(uri, port)
        self.api_key = api_key
        self.connect_timeout = connect_timeout
        self.retry_interval = float(retry_interval)
        self.request_timeout = request_timeout
        self.ping_interval = ping_interval
        self.ping_timeout = ping_timeout
        self._ws = None
        self._metadata: Dict[str, Any] = {}
        self._packer = P.Packer()
        if connect:
            self.connect()

    def get_server_metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    @property
    def metadata(self) -> Dict[str, Any]:
        return self.get_server_metadata()

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def connect(self) -> Dict[str, Any]:
        if self._ws is not None:
            return self.get_server_metadata()
        deadline = None if self.connect_timeout is None else time.monotonic() + float(self.connect_timeout)
        last_error: Optional[BaseException] = None
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise PolicyConnectionError(f'could not connect to the policy server {self.uri}: {last_error!r}') \
                    from last_error
            open_timeout = 10.0 if remaining is None else max(0.1, min(10.0, remaining))
            try:
                ws = websockets.sync.client.connect(self.uri, **_connect_kwargs(
                    self.api_key, open_timeout, self.ping_interval, self.ping_timeout))
                frame = ws.recv(timeout=open_timeout)
            except (OSError, TimeoutError, websockets.exceptions.InvalidHandshake,
                    websockets.exceptions.ConnectionClosed) as exc:
                status = getattr(exc, 'status_code', None) or getattr(getattr(exc, 'response', None), 'status_code', None)
                if status in (401, 403):
                    raise PolicyConnectionError(f'{self.uri} refused the API key (HTTP {status})') from exc
                last_error = exc
                logger.info('waiting for the policy server at %s (%r)', self.uri, exc)
            else:
                if isinstance(frame, str):
                    try:
                        ws.close()
                    except Exception:  # noqa: BLE001
                        pass
                    raise PolicyServerError(f'policy server {self.uri} sent text instead of metadata:\n{frame}')
                self._ws = ws
                self._metadata = dict(P.unpackb(frame) or {})
                return self.get_server_metadata()
            time.sleep(self.retry_interval if remaining is None else max(0.0, min(self.retry_interval, remaining)))

    def reconnect(self) -> Dict[str, Any]:
        self.close()
        return self.connect()

    def infer(self, obs: Mapping[str, Any]) -> Dict[str, Any]:
        if self._ws is None:
            raise PolicyConnectionError(f'not connected to {self.uri}')
        try:
            self._ws.send(self._packer.pack(obs))
            response = self._ws.recv(timeout=self.request_timeout)
        except TimeoutError as exc:
            self.close()  # the late reply would desynchronise the stream
            raise PolicyConnectionError(f'no reply from {self.uri} within {self.request_timeout} s') from exc
        except websockets.exceptions.ConnectionClosed as exc:
            self._ws = None
            if is_server_error_close(exc):
                # OpenPI sends the traceback, then closes with 1011; a websockets-12 client can lose the text
                rcvd = getattr(exc, 'rcvd', None)
                raise PolicyServerError(f'Error in inference server (closed with 1011: {rcvd.reason})') from exc
            raise PolicyConnectionError(f'connection to the policy server {self.uri} lost: {exc}') from exc
        except OSError as exc:
            self._ws = None
            raise PolicyConnectionError(f'connection to the policy server {self.uri} failed: {exc!r}') from exc
        if isinstance(response, str):
            # OpenPI: the server sends the traceback as text, then closes the connection
            self.close()
            raise PolicyServerError(f'Error in inference server:\n{response}')
        result = P.unpackb(response)
        if not isinstance(result, Mapping):
            raise PolicyServerError(f'policy server replied with {type(result).__name__}, expected a map')
        return dict(result)

    def reset(self) -> None:
        """OpenPI's BasePolicy.reset (the wire protocol has no reset message)."""
        return None

    def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ----------------------------------------------------------------------
# observation / action mapping
# ----------------------------------------------------------------------

def _get_path(data: Any, path: str):
    """``obs['a']['b']`` for ``'a.b'`` (the whole key first, so keys containing dots still work)."""
    if isinstance(data, Mapping) and path in data:
        return data[path]
    current = data
    for part in str(path).split('.'):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, (list, tuple)) and part.lstrip('-').isdigit():
            current = current[int(part)]
        else:
            raise KeyError(path)
    return current


def _set_nested(out: Dict[str, Any], key: str, value) -> None:
    parts = key.split('.')
    for part in parts[:-1]:
        out = out.setdefault(part, {})
    out[parts[-1]] = value


def _to_uint8_rgb(image) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.ndim != 3:
        raise MappingError(f'expected an HxWxC image, got shape {image.shape}')
    if image.shape[-1] == 4:
        image = image[..., :3]
    elif image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    if np.issubdtype(image.dtype, np.floating):  # OpenPI image_tools.convert_to_uint8
        image = (255 * np.clip(np.nan_to_num(image), 0.0, 1.0)).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def resize_image(image: np.ndarray, size: Optional[Sequence[int]], mode: str = 'pad', nearest: bool = False) -> np.ndarray:
    """Resize an HxW[xC] image to ``size = (H, W)``: 'pad' = OpenPI ``resize_with_pad`` (aspect kept,
    centred, zero padding), 'stretch' = plain resize, 'none' = unchanged (`vla.imaging.resize_image`)."""
    try:
        return _resize_image(image, size, mode, nearest)
    except ValueError as exc:
        raise MappingError(str(exc)) from exc


def expand_command(entry) -> Optional[Dict[str, Any]]:
    """A command table entry -> command dict: None, ``'grasp'``, ``'say:ask_entry'`` (``type:arg``;
    for ``say`` the arg is the intent) or a dict."""
    if entry is None or entry == '' or entry == 'none':
        return None
    if isinstance(entry, Mapping):
        return dict(entry)
    kind, sep, arg = str(entry).partition(':')
    if not sep:
        return {'type': kind}
    return {'type': kind, 'intent': arg} if kind == 'say' else {'type': kind, 'arg': arg}


def find_in_spec(spec: Any, key: str, _depth: int = 0):
    """First value stored under `key` anywhere in a nested spec (None when absent)."""
    if _depth > 12:
        return None
    if isinstance(spec, Mapping):
        if key in spec:
            return spec[key]
        for value in spec.values():
            found = find_in_spec(value, key, _depth + 1)
            if found is not None:
                return found
    elif isinstance(spec, (list, tuple)):
        for value in spec:
            found = find_in_spec(value, key, _depth + 1)
            if found is not None:
                return found
    return None


class ObsActionMapping:
    """HeraEnv observation <-> policy request / response (module docstring)."""

    def __init__(self, config: Optional[Mapping[str, Any]] = None):
        merged = copy.deepcopy(DEFAULT_MAPPING)
        for key, value in dict(config or {}).items():
            if key == 'action' and isinstance(value, Mapping):
                action = merged['action']
                for akey, avalue in value.items():
                    action[akey] = copy.deepcopy(avalue)
            else:
                merged[key] = copy.deepcopy(value)
        self.config = merged
        self._validate_config()

    # ------------------------------------------------------------------ construction
    @classmethod
    def default(cls) -> 'ObsActionMapping':
        return cls(DEFAULT_MAPPING)

    @classmethod
    def load(cls, path: Union[str, Path, None]) -> 'ObsActionMapping':
        """A JSON file, or a Python file defining ``MAPPING`` (dict) or ``make_mapping() -> dict``;
        None -> the default mapping."""
        if path is None:
            return cls.default()
        path = Path(path)
        if path.suffix == '.py':
            spec = importlib.util.spec_from_file_location(f'hera_mapping_{path.stem}', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if callable(getattr(module, 'make_mapping', None)):
                return cls(module.make_mapping())
            if isinstance(getattr(module, 'MAPPING', None), Mapping):
                return cls(module.MAPPING)
            raise MappingError(f'{path} defines neither MAPPING nor make_mapping()')
        return cls(json.loads(path.read_text()))

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.config)

    @property
    def env_settings(self) -> Dict[str, Any]:
        return dict(self.config.get('env') or {})

    @property
    def action(self) -> Dict[str, Any]:
        return self.config['action']

    def _validate_config(self):
        action = self.action
        if action.get('format') not in ('fields', 'flat'):
            raise MappingError(f"action.format must be 'fields' or 'flat', got {action.get('format')!r}")
        if action['format'] == 'fields' and not action.get('fields'):
            raise MappingError("action.format 'fields' needs action.fields")
        steps = action.get('execute_steps')
        if steps is not None and (not isinstance(steps, int) or steps < 0):
            raise MappingError('action.execute_steps must be null or a non-negative integer')
        for key, spec in (self.config.get('images') or {}).items():
            if not isinstance(spec, Mapping) or 'source' not in spec:
                raise MappingError(f'images.{key} needs a source camera')
        for key, spec in (self.config.get('depth') or {}).items():
            if not isinstance(spec, Mapping) or 'source' not in spec:
                raise MappingError(f'depth.{key} needs a source camera')
        self.action_width()  # column specs are well-formed

    def action_width(self) -> int:
        """Minimum number of chunk columns the action mapping reads."""
        action = self.action
        if action['format'] == 'flat':
            columns = action.get('columns')
            return int(columns[1]) if columns else 0

        def width(spec) -> int:
            if isinstance(spec, bool):
                raise MappingError(f'bad column spec {spec!r}')
            if isinstance(spec, int):
                return spec + 1
            if isinstance(spec, (list, tuple)) and len(spec) == 2 and all(isinstance(v, int) for v in spec):
                if spec[1] <= spec[0]:
                    raise MappingError(f'empty column range {list(spec)}')
                return int(spec[1])
            if isinstance(spec, Mapping):
                return max((width(v) for v in spec.values()), default=0)
            raise MappingError(f'bad column spec {spec!r} (int, [start, stop] or a map)')

        return width(action['fields'])

    # ------------------------------------------------------------------ observation side
    def obs_to_policy(self, obs: Mapping[str, Any]) -> Dict[str, Any]:
        """The policy request for one HeraEnv observation."""
        cfg = self.config
        out: Dict[str, Any] = {}
        images = obs.get('images') or {}
        for key, spec in (cfg.get('images') or {}).items():
            source = spec['source']
            if source not in images:
                if spec.get('optional') and spec.get('size'):
                    image = np.zeros((int(spec['size'][0]), int(spec['size'][1]), 3), dtype=np.uint8)
                elif spec.get('optional'):
                    continue
                else:
                    raise MappingError(f'camera {source!r} is not in the observation (have {sorted(images)}); '
                                       f'enable it in the env cameras or mark images.{key} optional')
            else:
                image = resize_image(_to_uint8_rgb(images[source]), spec.get('size'), spec.get('resize', 'pad'))
            if str(spec.get('layout', 'HWC')).upper() == 'CHW':
                image = np.ascontiguousarray(np.transpose(image, (2, 0, 1)))
            out[key] = image
        depth = obs.get('depth') or {}
        for key, spec in (cfg.get('depth') or {}).items():
            source = spec['source']
            if source not in depth:
                if spec.get('optional'):
                    continue
                raise MappingError(f'depth of camera {source!r} is not in the observation (have {sorted(depth)})')
            image = np.asarray(depth[source], dtype=np.float32)
            if image.ndim == 3 and image.shape[-1] == 1:
                image = image[..., 0]
            image = np.nan_to_num(image, nan=float(spec.get('nan_to', 0.0)),
                                  posinf=float(spec.get('nan_to', 0.0)), neginf=float(spec.get('nan_to', 0.0)))
            image = resize_image(image, spec.get('size'), spec.get('resize', 'pad'), nearest=True).astype(np.float32)
            if spec.get('clip') is not None:
                image = np.clip(image, float(spec['clip'][0]), float(spec['clip'][1]))
            if spec.get('channel'):
                image = image[..., None]
            out[key] = np.ascontiguousarray(image)
        for key, spec in (cfg.get('state') or {}).items():
            out[key] = self._state_vector(obs, spec, key)
        prompt = cfg.get('prompt')
        if prompt:
            try:
                text = _get_path(obs, prompt.get('source', 'instruction'))
            except KeyError:
                text = None
            out[prompt.get('key', 'prompt')] = str(text) if text not in (None, '') else str(prompt.get('default', ''))
        for key, path in (cfg.get('passthrough') or {}).items():
            try:
                out[key] = _get_path(obs, path)
            except KeyError as exc:
                raise MappingError(f'passthrough {key!r}: {path!r} is not in the observation') from exc
        for key, value in (cfg.get('constants') or {}).items():
            out[key] = copy.deepcopy(value)
        if cfg.get('nest_keys'):
            nested: Dict[str, Any] = {}
            for key, value in out.items():
                _set_nested(nested, key, value)
            out = nested
        return out

    def _state_vector(self, obs: Mapping[str, Any], spec: Mapping[str, Any], key: str) -> np.ndarray:
        parts = spec.get('parts')
        if parts:
            vector = np.concatenate([self._state_vector(obs, part, key) for part in parts]).astype(np.float64)
        else:
            source = spec.get('source', 'proprio')
            try:
                values = np.asarray(_get_path(obs, source), dtype=np.float64).reshape(-1)
            except KeyError as exc:
                raise MappingError(f'state {key!r}: {source!r} is not in the observation') from exc
            if spec.get('names'):
                names_path = spec.get('names_source') or f'{source}_names'
                try:
                    names = list(_get_path(obs, names_path))
                except KeyError as exc:
                    raise MappingError(f'state {key!r}: selecting by name needs {names_path!r}') from exc
                missing = [n for n in spec['names'] if n not in names]
                if missing:
                    raise MappingError(f'state {key!r}: {missing} not in {names_path} ({names})')
                values = values[[names.index(n) for n in spec['names']]]
            elif spec.get('indices') is not None:
                values = values[list(spec['indices'])]
            vector = values
        pad_to = spec.get('pad_to')
        if pad_to:
            if vector.size > int(pad_to):
                raise MappingError(f'state {key!r} has {vector.size} entries > pad_to {pad_to}')
            vector = np.concatenate([vector, np.zeros(int(pad_to) - vector.size)])
        return vector.astype(np.dtype(spec.get('dtype', 'float32')))

    # ------------------------------------------------------------------ action side
    def _command_table(self) -> Optional[List[Optional[Dict[str, Any]]]]:
        table = (self.action.get('command') or {}).get('table')
        return None if table is None else [expand_command(entry) for entry in table]

    def _row_commands(self, response: Mapping[str, Any], rows: int) -> List[Optional[Dict[str, Any]]]:
        command = self.action.get('command') or {}
        key = command.get('key')
        if not key or key not in response or response[key] is None:
            return [None] * rows
        ids = np.asarray(response[key])
        if ids.ndim == 0:
            ids = np.array([ids.item()] + [command.get('noop', 0)] * (rows - 1))  # a scalar: the first row only
        ids = ids.reshape(ids.shape[0], -1)[:, 0] if ids.ndim > 1 else ids
        table = self._command_table()
        text = response.get(command.get('text_key')) if command.get('text_key') else None
        noop = command.get('noop', 0)
        out: List[Optional[Dict[str, Any]]] = []
        for i in range(rows):
            if i >= len(ids):
                out.append(None)
                continue
            value = ids[i]
            if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
                out.append(None)
                continue
            cid = int(round(float(value)))
            if cid < 0 or (noop is not None and cid == int(noop)):
                out.append(None)
                continue
            if table is None:
                out.append({'command_id': cid})
                continue
            if cid >= len(table):
                raise MappingError(f'command id {cid} outside the command table (0..{len(table) - 1})')
            entry = copy.deepcopy(table[cid])
            if entry is not None and text is not None and entry.get('type') == 'say':
                row_text = text[i] if isinstance(text, (list, tuple, np.ndarray)) else text
                entry['text'] = str(row_text)
            out.append(entry)
        return out

    def policy_to_actions(self, response: Mapping[str, Any]) -> List[Any]:
        """The HeraEnv actions (one per executed chunk row) for one policy response."""
        action = self.action
        key = action.get('key', 'actions')
        if not isinstance(response, Mapping) or key not in response:
            have = sorted(response) if isinstance(response, Mapping) else type(response).__name__
            raise MappingError(f'the policy response has no {key!r} (keys: {have})')
        try:
            chunk = np.asarray(response[key], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise MappingError(f'{key!r} is not numeric: {exc}') from exc
        if chunk.ndim == 3 and chunk.shape[0] == 1:
            chunk = chunk[0]  # a batch of one
        if chunk.ndim == 1:
            chunk = chunk[None, :]
        if chunk.ndim != 2 or chunk.shape[0] == 0:
            raise MappingError(f'{key!r} must be a (T, D) chunk or a (D,) action, got shape {chunk.shape}')
        steps = action.get('execute_steps')
        rows = chunk if not steps else chunk[:int(steps)]
        if np.isinf(rows).any():  # NaN passes: HERA reads a NaN element as "no command" (vla.adapters)
            raise MappingError(f'{key!r} holds infinite values')
        width = self.action_width()
        if rows.shape[1] < width:
            raise MappingError(f'{key!r} has {rows.shape[1]} columns, the mapping reads {width}')
        commands = self._row_commands(response, len(rows))
        out = []
        for row, command in zip(rows, commands):
            if action['format'] == 'flat':
                columns = action.get('columns')
                vector = (row[int(columns[0]):int(columns[1])] if columns else row).astype(np.float32)
                if command is None:
                    out.append(vector)
                else:
                    item = {'vector': vector}
                    item.update({'command_id': command['command_id']} if 'command_id' in command and len(command) == 1
                                else {'command': command})
                    out.append(item)
                continue
            item = self._fields(row, action['fields'], action.get('transforms') or {}, '')
            if command is not None:
                if 'command_id' in command and len(command) == 1:
                    item['command_id'] = command['command_id']
                else:
                    item['command'] = command
            out.append(item)
        return out

    def _fields(self, row: np.ndarray, fields: Mapping[str, Any], transforms: Mapping[str, Any], prefix: str):
        item: Dict[str, Any] = {}
        for name, spec in fields.items():
            path = f'{prefix}{name}'
            if isinstance(spec, Mapping):
                item[name] = self._fields(row, spec, transforms, f'{path}.')
                continue
            if isinstance(spec, int):
                value = np.asarray(row[spec], dtype=np.float64)
            else:
                value = np.asarray(row[int(spec[0]):int(spec[1])], dtype=np.float64)
            transform = transforms.get(path)
            if transform:
                value = value * float(transform.get('scale', 1.0)) + float(transform.get('offset', 0.0))
                if transform.get('clip') is not None:
                    value = np.clip(value, float(transform['clip'][0]), float(transform['clip'][1]))
            item[name] = float(value) if value.ndim == 0 else [float(v) for v in value]
        return item

    # ------------------------------------------------------------------ checks
    def check_against_spec(self, spec: Optional[Mapping]) -> List[str]:
        """Human-readable problems of this mapping against an env ``spec()`` (best effort, empty = none
        found): cameras, depth, proprio names, the env block (action mode, gripper_grasp, control rate),
        the action fields against the env's dict-form keys and the flat vector width."""
        if not spec:
            return []
        problems: List[str] = []
        cameras = find_in_spec(spec, 'cameras')
        camera_names = set(cameras if isinstance(cameras, (list, tuple)) else (cameras or {}))
        if camera_names:
            for key, image in (self.config.get('images') or {}).items():
                if image['source'] not in camera_names and not image.get('optional'):
                    problems.append(f"images.{key}: camera {image['source']!r} not in the env cameras "
                                    f'{sorted(camera_names)}')
            for key, image in (self.config.get('depth') or {}).items():
                if image['source'] not in camera_names and not image.get('optional'):
                    problems.append(f"depth.{key}: camera {image['source']!r} not in the env cameras")
        names = find_in_spec(spec, 'proprio_names')
        if isinstance(names, (list, tuple)):
            for key, state in (self.config.get('state') or {}).items():
                for part in (state.get('parts') or [state]):
                    missing = [n for n in (part.get('names') or []) if n not in names]
                    if missing and part.get('source', 'proprio') == 'proprio':
                        problems.append(f'state.{key}: {missing} not in the env proprio_names')
        mode = find_in_spec(spec, 'action_mode')
        wanted = self.env_settings.get('action_mode')
        if isinstance(mode, str) and wanted and mode != wanted:
            problems.append(f'the mapping was written for action_mode {wanted!r}, the env uses {mode!r}')
        action_spec = spec.get('action') if isinstance(spec.get('action'), Mapping) else {}
        grasp = action_spec.get('gripper_grasp')
        wanted_grasp = self.env_settings.get('gripper_grasp')
        if isinstance(grasp, Mapping) and wanted_grasp is not None and bool(grasp.get('enabled')) != bool(wanted_grasp):
            problems.append(f"the mapping expects gripper_grasp={bool(wanted_grasp)}, the env has "
                            f"gripper_grasp={bool(grasp.get('enabled'))}")
        timing = spec.get('timing') if isinstance(spec.get('timing'), Mapping) else {}
        wanted_hz = self.env_settings.get('control_hz')
        if wanted_hz is not None and isinstance(timing.get('control_hz'), (int, float)) \
                and abs(float(timing['control_hz']) - float(wanted_hz)) > 1e-6:
            problems.append(f"the mapping was written for control_hz {wanted_hz}, the env runs {timing['control_hz']}")
        action = self.action
        if action['format'] == 'flat':
            flat = action_spec.get('flat') if isinstance(action_spec.get('flat'), Mapping) else {}
            shape = flat.get('shape')
            if isinstance(shape, (list, tuple)) and shape:
                width = int(shape[0])
                columns = action.get('columns')
                got = (int(columns[1]) - int(columns[0])) if columns else None
                if got is not None and got not in (width, width + 1):
                    problems.append(f'action.columns select {got} values per row; the env\'s flat {mode} vector has '
                                    f'{width} (or {width + 1} with a trailing command_id): {flat.get("names")}')
        else:
            space = action_spec.get('space') if isinstance(action_spec.get('space'), Mapping) else {}
            keys = space.get('keys') if isinstance(space.get('keys'), Mapping) else None
            if keys:
                unknown = sorted(set(action.get('fields') or {}) - set(keys))
                if unknown:
                    problems.append(f'action.fields {unknown} are not action keys of the env\'s {mode} mode '
                                    f'({sorted(keys)})')
        return problems


# ----------------------------------------------------------------------
# the evaluation loop
# ----------------------------------------------------------------------

def _server_infer_ms(response: Mapping[str, Any]) -> Optional[float]:
    """OpenPI's ``server_timing.infer_ms`` of a response (None when absent)."""
    timing = response.get('server_timing')
    try:
        return round(float(timing['infer_ms']), 3) if isinstance(timing, Mapping) else None
    except (KeyError, TypeError, ValueError):
        return None


def _executed_steps(info: Any, default: int) -> int:
    """Policy steps the env executed (`HeraEnv` stops a chunk when the episode ends: info['policy_steps'])."""
    value = info.get('policy_steps') if isinstance(info, Mapping) else None
    try:
        return int(value) if value is not None else int(default)
    except (TypeError, ValueError):
        return int(default)


def _summarise_commands(actions: Sequence[Any]) -> List[Dict[str, Any]]:
    out = []
    for i, action in enumerate(actions):
        if isinstance(action, Mapping) and (action.get('command') or action.get('command_id') is not None):
            out.append({'row': i, 'command': action.get('command'), 'command_id': action.get('command_id')})
    return out


def run_policy_episodes(env, policy, mapping: ObsActionMapping, *, episodes: int = 1, seed: Optional[int] = None,
                        reset_options: Optional[Mapping] = None, max_episode_s: Optional[float] = None,
                        max_inferences: Optional[int] = None, out_dir: Optional[Union[str, Path]] = None,
                        frame_every: int = 0, frame_cameras: Optional[Sequence[str]] = None, video: bool = False,
                        video_fps: Optional[float] = None, reconnect_attempts: int = 2,
                        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
                        metadata: Optional[Mapping] = None) -> Dict[str, Any]:
    """Evaluate `policy` (``infer(obs) -> {'actions': ...}``, e.g. `WebsocketPolicyClient`) on `env`
    for `episodes` episodes; returns the run summary (also ``<out_dir>/results.json``).

    Each episode ends when the env terminates / truncates, when the observation's ``sim_time`` reaches
    ``max_episode_s`` (runner-side limit, status ``time_limit``), after ``max_inferences`` policy calls,
    or on a failure, which is recorded, never raised: ``policy_error`` (the server raised),
    ``policy_connection_lost`` (after ``reconnect_attempts`` reconnects), ``mapping_error``,
    ``env_error``. A failed ``reset`` aborts the run. Episode ``i`` is reset with ``seed + i`` when
    ``seed`` is given (recorded; HeraEnv episodes are deterministic and currently draw nothing from it).
    A policy client that is not connected (``connected`` False, e.g. closed on purpose while Isaac
    booted) is connected after the episode's reset, before its first query; that is not counted as a
    reconnect. ``on_step(record)`` sees every per-call record (e.g. for a progress line)."""
    out_path = Path(out_dir) if out_dir is not None else None
    try:
        spec = env.spec()
    except Exception as exc:  # noqa: BLE001
        logger.warning('env.spec() failed: %r', exc)
        spec = None
    problems = mapping.check_against_spec(spec)
    for problem in problems:
        logger.warning('mapping: %s', problem)
    policy_meta = policy.get_server_metadata() if callable(getattr(policy, 'get_server_metadata', None)) else {}
    control_hz = find_in_spec(spec, 'control_hz') if spec else None
    run = {
        'metadata': dict(metadata or {}), 'policy_metadata': policy_meta, 'mapping': mapping.to_dict(),
        'mapping_problems': problems, 'env_spec': spec, 'episodes': [], 'started': time.time(),
    }
    aborted = None
    prompt_key = (mapping.config.get('prompt') or {}).get('key', 'prompt') if mapping.config.get('prompt') else None
    for index in range(int(episodes)):
        episode_seed = None if seed is None else int(seed) + index
        recorder = EpisodeRecorder(out_path, index, frame_every=frame_every, frame_cameras=frame_cameras, video=video,
                                   video_fps=video_fps or (float(control_hz) if control_hz else 10.0))
        result: Dict[str, Any] = {'episode': index, 'seed': episode_seed, 'status': None, 'terminated': False,
                                  'truncated': False, 'env_steps': 0, 'control_steps': 0, 'inferences': 0,
                                  'return': 0.0, 'sim_time': None, 'error': None, 'reconnects': 0}
        try:
            obs, info = env.reset(seed=episode_seed, options=dict(reset_options) if reset_options else None)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception('env.reset failed')
            result.update(status='reset_error', error=repr(exc))
            run['episodes'].append(recorder.finish(result))
            aborted = f'reset failed in episode {index}: {exc!r}'
            break
        if callable(getattr(policy, 'reset', None)):
            policy.reset()
        if getattr(policy, 'connected', True) is False and callable(getattr(policy, 'connect', None)):
            try:  # connected lazily: the minutes-long Isaac boot must not sit on an open policy connection
                policy.connect()
            except PolicyConnectionError as exc:
                result.update(status='policy_connection_lost', error=str(exc))
                run['episodes'].append(recorder.finish(result, summary=evaluator_summary(env, info),
                                                       outbox=env_outbox(env)))
                aborted = f'no policy connection in episode {index}: {exc}'
                break
            except PolicyServerError as exc:
                result.update(status='policy_error', error=str(exc))
                run['episodes'].append(recorder.finish(result, summary=evaluator_summary(env, info),
                                                       outbox=env_outbox(env)))
                aborted = f'policy server error in episode {index}: {exc}'
                break
            policy_meta = policy.get_server_metadata() if callable(getattr(policy, 'get_server_metadata', None)) \
                else policy_meta
            run['policy_metadata'] = policy_meta
        recorder.observe(obs, call=0)
        infer_ms: List[float] = []
        env_ms: List[float] = []
        interrupted = False
        try:
            while True:
                sim_time = obs.get('sim_time')
                result['sim_time'] = sim_time
                if max_episode_s is not None and sim_time is not None and float(sim_time) >= float(max_episode_s):
                    result['status'] = 'time_limit'
                    break
                if max_inferences is not None and result['inferences'] >= int(max_inferences):
                    result['status'] = 'max_inferences'
                    break
                try:
                    request = mapping.obs_to_policy(obs)
                except MappingError as exc:
                    result.update(status='mapping_error', error=f'observation: {exc}')
                    break
                started = time.monotonic()
                try:
                    response = policy.infer(request)
                except PolicyConnectionError as exc:
                    response = None
                    for _ in range(max(0, int(reconnect_attempts))):
                        result['reconnects'] += 1
                        try:
                            policy.reconnect()
                            response = policy.infer(request)
                            break
                        except PolicyConnectionError as again:
                            exc = again
                        except PolicyServerError as again:
                            result.update(status='policy_error', error=str(again))
                            break
                    if response is None:
                        if result['status'] is None:
                            result.update(status='policy_connection_lost', error=str(exc))
                        break
                except PolicyServerError as exc:
                    result.update(status='policy_error', error=str(exc))
                    break
                infer_ms.append((time.monotonic() - started) * 1000.0)
                result['inferences'] += 1
                try:
                    actions = mapping.policy_to_actions(response)
                except MappingError as exc:
                    result.update(status='mapping_error', error=f'response: {exc}')
                    break
                started = time.monotonic()
                try:
                    obs, reward, terminated, truncated, info = env.step(actions)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.exception('env.step failed')
                    result.update(status='env_error', error=repr(exc))
                    break
                env_ms.append((time.monotonic() - started) * 1000.0)
                executed = _executed_steps(info, len(actions))
                result['env_steps'] += 1
                result['control_steps'] += executed
                result['return'] += float(reward)
                record = {
                    'call': result['inferences'], 'sim_time': obs.get('sim_time'), 'reward': float(reward),
                    'terminated': bool(terminated), 'truncated': bool(truncated), 'actions_executed': executed,
                    'chunk_length': len(actions),
                    'commands': _summarise_commands(actions), 'infer_ms': round(infer_ms[-1], 3),
                    'env_ms': round(env_ms[-1], 3), 'server_infer_ms': _server_infer_ms(response),
                    'instruction': obs.get('instruction'),
                    'prompt': request.get(prompt_key) if prompt_key and isinstance(request.get(prompt_key), str) else None,
                }
                recorder.step(record)
                recorder.observe(obs, call=result['inferences'])
                if on_step is not None:
                    on_step({'episode': index, **record})
                if terminated or truncated:
                    result.update(status='terminated' if terminated else 'truncated', terminated=bool(terminated),
                                  truncated=bool(truncated), sim_time=obs.get('sim_time'))
                    break
        except KeyboardInterrupt:
            result.update(status='interrupted', error='KeyboardInterrupt')
            interrupted = True
        result['infer_ms_mean'] = round(float(np.mean(infer_ms)), 3) if infer_ms else None
        result['env_step_ms_mean'] = round(float(np.mean(env_ms)), 3) if env_ms else None
        result['policy_metadata'] = policy_meta
        run['episodes'].append(recorder.finish(result, summary=evaluator_summary(env, info), outbox=env_outbox(env)))
        logger.info('episode %d: %s after %d policy calls, sim_time %s, return %.3f', index, result['status'],
                    result['inferences'], result['sim_time'], result['return'])
        if interrupted:
            aborted = 'interrupted'
            break
    run['aborted'] = aborted
    run['wall_s'] = round(time.time() - run.pop('started'), 3)
    statuses: Dict[str, int] = {}
    for episode in run['episodes']:
        statuses[episode['status']] = statuses.get(episode['status'], 0) + 1
    run['statuses'] = statuses
    if out_path is not None:
        run['files'] = {'results': str(write_json(out_path / 'results.json', run))}
    return run
