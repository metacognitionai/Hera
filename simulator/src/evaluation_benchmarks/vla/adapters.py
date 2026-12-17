"""Embodiment action adapters: policy actions -> `DemoContext.tick(...)` keyword arguments (simulator-free).

`vla.env.HeraEnv` is embodiment-agnostic; everything it needs to know about a robot's action interface
comes from an `ActionAdapter` registered under the embodiment name (`robots.embodiment.EMBODIMENTS`):

* the action modes it supports and, per mode, the dict form and the flat-vector layout (names, units,
  ranges, index order) that `HeraEnv.spec()` publishes;
* `parse(action, mode)` -> `ParsedAction` (dict form, flat vector, flat vector + trailing command id);
* `bind(ctx)` / `reset(ctx)` after boot and after every in-place reset;
* `begin(ctx, parsed, mode, step_s)` once per policy step: turns the action into persistent joint goals
  and a base command (zero-order hold over the step's physics substeps) and returns policy-facing
  feedback (IK residuals, clipping); `tick_kwargs(ctx)` once per physics substep: the arguments of
  `DemoContext.tick` (the teleop session and the robot adapter rate-limit and clamp again, exactly as
  for a keyboard operator or `manipulation.scripted.ScriptedDriver`);
* the policy-facing proprioception of the robot's joints and the robot's sensor descriptions.

Discrete / social actions are embodiment-independent: `COMMANDS` is the documented `command_id` enum
(index -> the structured action `DemoContext.act` receives); a dict action may instead carry any
`command` dict (``{'type': 'say', 'intent': ..., 'text': ..., 'target': ...}``), which the episode
runtime validates (an unsupported type gets the runtime's generic failure acknowledgement). A
`command_id` of 0, a negative id or NaN means "no command" in every action form. The descriptions
published in ``spec()`` are strategy-neutral on purpose (they reach the policy: MECH §3 forbids hinting
at substitutes or containers); `COMMAND_NOTES` has the developer-facing detail.

Adapters:

`RfrankaActionAdapter` (full; HERA's embodiment from 2026-10-19, docs/rfranka.md)
    holonomic base ``[v_forward, v_left, yaw_rate]``; modes ``joint`` / ``joint_delta`` (panda_joint1..7,
    head_pan / head_tilt) and ``ee_delta`` (tool-point deltas in the base frame plus a hand rotation vector, solved
    on the Franka's URDF kinematics); ``gripper`` 0 closed .. 1 open; cameras ``head_rgbd`` / ``gripper_rgbd``,
    lidars ``front_laser`` / ``rear_laser`` (HeraEnv reads both by default), ``imu``.
`RidgebackFrankaActionAdapter` (minimal, proprio-only, not verified in the simulator)
    base ``[v_forward, yaw_rate]`` and mode ``ee_delta`` only: the deltas become the Cartesian teleop
    target's velocity over the step (`TeleopSession`, arm-base frame ``panda_link0``, PINK IK). It
    describes no cameras, lidar, IMU or gripper: build its env with ``cameras=()`` (and the grasp via
    the ``grasp`` / ``release`` commands).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from gymnasium import spaces

from .spaces import JsonSpace, box

ACTION_MODES = ('joint', 'joint_delta', 'ee_delta')

#: The `command_id` enum: index -> (name, structured action for `DemoContext.act`, description).
COMMANDS: Tuple[Tuple[str, Optional[dict], str], ...] = (
    ('none', None, 'no discrete action'),
    ('grasp', {'type': 'grasp'}, 'request finger closure; holding is observed from bilateral physical contact'),
    ('release', {'type': 'release'}, 'request finger opening; the object keeps its physical position and momentum'),
    ('place', {'type': 'place'}, 'unsupported: move the arm to the support and open the fingers'),
    ('deliver', {'type': 'deliver'}, 'request release at the current pose over an eligible target; completion requires observed settling'),
    ('operate', {'type': 'operate'}, 'unsupported automatic operation: move the robot into physical contact with the passive door or drawer'),
    ('knock', {'type': 'knock'}, 'knock on the door the robot stands in front of'),
    ('ask_entry', {'type': 'say', 'intent': 'ask_entry', 'text': 'May I come in?'}, 'ask to enter'),
    ('present', {'type': 'present'}, 'present the held object to the person in front'),
    ('handover', {'type': 'handover'}, 'request release onto a configured physical receiving hand; completion requires measured support'),
    ('ack_all', {'type': 'ack_all'}, 'mark every pending message read: optional and never scored; it only removes '
                                      "them from obs['instruction'] (obs['transcript'] keeps them)"),
)
#: Developer-facing notes on the commands (docs only; never published to the policy).
COMMAND_NOTES = {
    'deliver': 'the nearest delivery target in reach, e.g. a container slot (scenario.containers)',
    'present': 'offering a held object, e.g. a substitute, to the person in front (scenario.social)',
    'ask_entry': "the door-knock protocol's request (after a knock)",
    'ack_all': 'Outbox.ack_all: no effect on tasks, dialogue or the evaluator',
}
#: Commands that request physical finger actuation; explicit requests win over a continuous trigger.
#: A physical handover also opens the fingers after recipient eligibility checks.
GRIPPER_COMMAND_TYPES = frozenset({'grasp', 'release', 'place_in_container', 'deliver', 'handover'})
COMMAND_NAMES = tuple(c[0] for c in COMMANDS)
COMMAND_IDS = {name: i for i, name in enumerate(COMMAND_NAMES)}

DICT_KEYS = ('base', 'joints', 'joint_delta', 'ee_delta', 'wrist_delta', 'gripper', 'gripper_force', 'gripper_preload',
             'command', 'command_id', 'vector')
MODE_KEYS = {'joint': ('joints',), 'joint_delta': ('joint_delta',), 'ee_delta': ('ee_delta', 'wrist_delta', 'joint_delta')}


def no_command_id(command_id) -> bool:
    """True for an id that means "no command": None, NaN or negative (0 = 'none' maps to None too)."""
    if command_id is None:
        return True
    try:
        value = float(command_id)
    except (TypeError, ValueError):
        return False
    return math.isnan(value) or value < 0


def command_for_id(command_id) -> Optional[dict]:
    """Structured action of an enum id (None for 0 / 'none', a negative id or NaN); ValueError for a
    non-integer or an id past the enum."""
    if no_command_id(command_id):
        return None
    value = float(command_id)
    if not math.isfinite(value) or abs(value - round(value)) > 1e-6:
        raise ValueError(f'command_id must be an integer, got {command_id!r}')
    index = int(round(value))
    if not 0 <= index < len(COMMANDS):
        raise ValueError(f'command_id {index} outside the enum 0..{len(COMMANDS) - 1} ({COMMAND_NAMES})')
    action = COMMANDS[index][1]
    return None if action is None else dict(action)


def normalize_command(command) -> Optional[dict]:
    """A command dict (copied), a command name from `COMMANDS` or another action type string -> dict."""
    if command is None:
        return None
    if isinstance(command, str):
        if command in COMMAND_IDS:
            return command_for_id(COMMAND_IDS[command])
        return {'type': command}
    if isinstance(command, Mapping):
        if not isinstance(command.get('type'), str) or not command.get('type'):
            raise ValueError(f"a command dict needs a 'type' string, got {dict(command)!r}")
        return dict(command)
    raise ValueError(f'command must be a dict, a command name or None, got {type(command).__name__}')


@dataclass
class LayoutEntry:
    """One element of a flat action vector."""
    name: str
    key: str            # 'base' | 'joints' | 'joint_delta' | 'ee_delta' | 'wrist_delta' | 'gripper'
    sub: Any            # index (base / ee / wrist) or joint group name
    unit: str
    low: float
    high: float
    description: str = ''

    def as_dict(self, index: int) -> dict:
        lo, hi = (float(v) if math.isfinite(v) else None for v in (self.low, self.high))
        return {'index': index, 'name': self.name, 'unit': self.unit, 'low': lo, 'high': hi, 'key': self.key,
                'sub': self.sub, 'description': self.description}


@dataclass
class ParsedAction:
    """One policy step, validated. Missing entries mean "no command" (held goal / zero delta / stop)."""
    base: np.ndarray = field(default_factory=lambda: np.zeros(2))
    joints: Dict[str, float] = field(default_factory=dict)
    joint_delta: Dict[str, float] = field(default_factory=dict)
    ee_delta: Optional[np.ndarray] = None
    wrist_delta: Optional[np.ndarray] = None
    gripper: Optional[float] = None
    command: Optional[dict] = None
    gripper_force: Optional[float] = None  # Rfranka only, closing N per finger
    gripper_preload: Optional[float] = None  # Rfranka only, virtual PD spring preload N per finger


def _finite_array(value, n: int, what: str, allow_nan: bool = True) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.shape != (n,):
        raise ValueError(f'{what} must have {n} values, got shape {np.asarray(value).shape}')
    if np.isinf(arr).any() or (not allow_nan and np.isnan(arr).any()):
        raise ValueError(f'{what} must be finite, got {arr.tolist()}')
    return arr


def _scalar(value, what: str) -> Optional[float]:
    if value is None:
        return None
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != 1:
        raise ValueError(f'{what} must be a scalar, got shape {np.asarray(value).shape}')
    v = float(arr[0])
    if math.isinf(v):
        raise ValueError(f'{what} must be finite, got {v}')
    return None if math.isnan(v) else v


class ActionAdapter:
    """Base class: generic parsing and space construction over the subclass's joint description."""

    name = 'generic'
    modes: Tuple[str, ...] = ()
    base_names = ('base_v_forward', 'base_yaw_rate')   # holonomic: ('base_v_forward', 'base_v_left', 'base_yaw_rate')
    holonomic = False
    #: names and meaning of the ee_delta mode's three rotation entries (dict key ``wrist_delta``)
    wrist_names = ('yaw', 'pitch', 'roll')
    wrist_doc = 'wrist {axis} change'
    #: the lidar(s) `HeraEnv` reads by default (`HeraEnvConfig.lidar_sensor` None)
    default_lidar: Tuple[str, ...] = ('lidar',)
    #: frame of the ee_delta translation / the proprio tool point (published in spec()['action'])
    ee_frame = 'robot base frame (x forward, y left, z up)'

    def __init__(self, control_period_s: float, physics_dt: float, delta_reference: str = 'goal',
                 ee_forward: str = 'base', delta_goal_lead_steps: float = 5.0):
        if delta_reference not in ('goal', 'measured'):
            raise ValueError(f"delta_reference must be 'goal' or 'measured', got {delta_reference!r}")
        if ee_forward not in ('base', 'report'):
            raise ValueError(f"ee_forward must be 'base' or 'report', got {ee_forward!r}")
        self.control_period_s = float(control_period_s)
        self.physics_dt = float(physics_dt)
        self.delta_reference = delta_reference
        self.ee_forward = ee_forward
        self.delta_goal_lead_steps = float(delta_goal_lead_steps)
        self.base_cmd = (0.0, 0.0, 0.0)

    @property
    def n_base(self) -> int:
        return 3 if self.holonomic else 2

    # ------------------------------------------------------------------ description (override)
    def joint_names(self) -> Tuple[str, ...]:
        """Joint groups of the joint / joint_delta modes (flat order)."""
        return ()

    def aux_names(self) -> Tuple[str, ...]:
        """Joint groups the ee_delta mode still commands as deltas (e.g. head pan and tilt)."""
        return ()

    def joint_units(self) -> Dict[str, str]:
        return {}

    def joint_limits(self) -> Dict[str, Tuple[float, float]]:
        return {}

    def joint_rates(self) -> Dict[str, float]:
        """Rate caps (units/s) of the joint groups."""
        return {}

    def base_limits(self) -> Tuple[float, float]:
        return (0.3, 1.0)

    def ee_step_limits(self) -> np.ndarray:
        """Per-step bounds of the ee_delta translation (x, y, z) in metres."""
        return np.full(3, 0.02)

    def wrist_step_limits(self) -> np.ndarray:
        return np.full(3, 0.1)

    def has_gripper(self) -> bool:
        return False

    def camera_specs(self) -> Dict[str, dict]:
        """{camera: {'resolution': (W, H), 'depth': bool, 'depth_range', 'hfov_deg', 'mono'}}."""
        return {}

    def lidar_specs(self) -> Dict[str, dict]:
        return {}

    def imu_specs(self) -> Dict[str, dict]:
        return {}

    def proprio_joint_names(self) -> Tuple[str, ...]:
        return ()

    def proprio_joint_units(self) -> Tuple[str, ...]:
        return ()

    # ------------------------------------------------------------------ runtime (override)
    def bind(self, ctx) -> None:
        self.base_cmd = (0.0, 0.0, 0.0)

    def reset(self, ctx) -> None:
        self.bind(ctx)

    def begin(self, ctx, parsed: ParsedAction, mode: str, step_s: float) -> Dict[str, Any]:
        raise NotImplementedError

    def finish(self, ctx) -> Dict[str, Any]:
        """Public measured feedback after this policy period's physics ticks."""
        return {}

    def tick_kwargs(self, ctx) -> Dict[str, Any]:
        return {'base': self.base_cmd}

    def proprio_joints(self, ctx) -> List[float]:
        return []

    def measured_gripper_opening(self, ctx) -> Optional[float]:
        """The measured gripper opening, 0 closed .. 1 open (None: no gripper)."""
        return None

    # ------------------------------------------------------------------ layouts and spaces
    def check_mode(self, mode: str) -> str:
        if mode not in ACTION_MODES:
            raise ValueError(f'action_mode must be one of {ACTION_MODES}, got {mode!r}')
        if mode not in self.modes:
            raise ValueError(f'embodiment {self.name!r} supports action modes {self.modes}, not {mode!r}')
        return mode

    def layout(self, mode: str) -> List[LayoutEntry]:
        """Flat action vector layout of `mode` (index order)."""
        self.check_mode(mode)
        step = self.control_period_s
        vmax, wmax = self.base_limits()
        out = [LayoutEntry(self.base_names[0], 'base', 0, 'm/s', -vmax, vmax, 'base forward velocity (robot frame)')]
        if self.holonomic:
            out.append(LayoutEntry(self.base_names[1], 'base', 1, 'm/s', -vmax, vmax, 'base leftward velocity (robot frame)'))
        out.append(LayoutEntry(self.base_names[-1], 'base', len(out), 'rad/s', -wmax, wmax,
                               'base yaw rate (counter-clockwise +)'))
        units, limits, rates = self.joint_units(), self.joint_limits(), self.joint_rates()
        if mode == 'joint':
            for g in self.joint_names():
                lo, hi = limits.get(g, (-math.inf, math.inf))
                out.append(LayoutEntry(g, 'joints', g, units.get(g, ''), lo, hi, f'absolute {g} goal'))
        elif mode == 'joint_delta':
            for g in self.joint_names():
                d = rates.get(g, 1.0) * step
                out.append(LayoutEntry(f'd_{g}', 'joint_delta', g, units.get(g, ''), -d, d,
                                       f'{g} goal change this step (range = one step of travel at the rate cap)'))
        else:
            ee = self.ee_step_limits()
            for i, axis in enumerate('xyz'):
                out.append(LayoutEntry(f'ee_d{axis}', 'ee_delta', i, 'm', -ee[i], ee[i],
                                       f'tool point {axis} change this step, robot base frame'))
            wr = self.wrist_step_limits()
            for i, axis in enumerate(self.wrist_names):
                out.append(LayoutEntry(f'wrist_d{axis}', 'wrist_delta', i, 'rad', -wr[i], wr[i], self.wrist_doc.format(axis=axis)))
            for g in self.aux_names():
                d = rates.get(g, 1.0) * step
                out.append(LayoutEntry(f'd_{g}', 'joint_delta', g, units.get(g, ''), -d, d, f'{g} goal change this step'))
        if self.has_gripper():
            out.append(LayoutEntry('gripper', 'gripper', None, '1', 0.0, 1.0, '0 = closed .. 1 = open'))
        return out

    def flat_space(self, mode: str) -> spaces.Box:
        entries = self.layout(mode)
        return box([e.low for e in entries], [e.high for e in entries])

    def dict_space(self, mode: str) -> spaces.Dict:
        entries = self.layout(mode)
        nb = self.n_base
        d: Dict[str, spaces.Space] = {'base': box([e.low for e in entries[:nb]], [e.high for e in entries[:nb]])}
        groups: Dict[str, Dict[str, spaces.Space]] = {}
        vectors: Dict[str, List[LayoutEntry]] = {}
        for e in entries[nb:]:
            if e.key in ('joints', 'joint_delta'):
                groups.setdefault(e.key, {})[e.sub] = box(e.low, e.high, shape=())
            elif e.key in ('ee_delta', 'wrist_delta'):
                vectors.setdefault(e.key, []).append(e)
            elif e.key == 'gripper':
                d['gripper'] = box(0.0, 1.0, shape=())
        for key, members in groups.items():
            d[key] = spaces.Dict(members)
        for key, members in vectors.items():
            d[key] = box([e.low for e in members], [e.high for e in members])
        d['command_id'] = spaces.Discrete(len(COMMANDS))
        d['command'] = JsonSpace('optional_dict', 'structured action for DemoContext.act ({"type": ...}); overrides command_id')
        if self.name == 'rfranka':
            d['gripper_force'] = box(0.0, getattr(self, '_finger_force_limit', 20.0), shape=())
            d['gripper_preload'] = box(0.0, getattr(self, '_finger_force_limit', 20.0), shape=())
        return spaces.Dict(d)

    # ------------------------------------------------------------------ parsing
    def parse(self, action, mode: str) -> ParsedAction:
        """Dict form, flat vector (optionally with a trailing command id) or {'vector': v, 'command_id': k}."""
        self.check_mode(mode)
        if isinstance(action, Mapping):
            return self._parse_dict(action, mode)
        return self.parse_vector(action, mode)

    def parse_vector(self, vector, mode: str, command_id=None, command=None) -> ParsedAction:
        entries = self.layout(mode)
        arr = np.asarray(vector, dtype=float).reshape(-1)
        n = len(entries)
        if arr.shape == (n + 1,):
            if command_id is not None:
                raise ValueError('command_id given twice (trailing vector element and command_id)')
            command_id = None if no_command_id(arr[-1]) else arr[-1]
            arr = arr[:n]
        if arr.shape != (n,):
            raise ValueError(f'flat {mode} action must have {n} values (or {n + 1} with a trailing command_id), '
                             f'got {arr.shape[0]}: order {[e.name for e in entries]}')
        if np.isinf(arr).any():
            raise ValueError(f'flat action must not contain inf: {arr.tolist()}')
        nb = self.n_base
        parsed = ParsedAction(base=np.nan_to_num(arr[:nb], nan=0.0))
        ee, wrist = np.full(3, np.nan), np.full(3, np.nan)
        for e, v in zip(entries[nb:], arr[nb:]):
            if math.isnan(v):
                continue
            if e.key == 'joints':
                parsed.joints[e.sub] = float(v)
            elif e.key == 'joint_delta':
                parsed.joint_delta[e.sub] = float(v)
            elif e.key == 'ee_delta':
                ee[e.sub] = v
            elif e.key == 'wrist_delta':
                wrist[e.sub] = v
            elif e.key == 'gripper':
                parsed.gripper = float(np.clip(v, 0.0, 1.0))
        if not np.isnan(ee).all():
            parsed.ee_delta = np.nan_to_num(ee, nan=0.0)
        if not np.isnan(wrist).all():
            parsed.wrist_delta = np.nan_to_num(wrist, nan=0.0)
        parsed.command = self._resolve_command(command, command_id)
        return parsed

    @staticmethod
    def _resolve_command(command, command_id) -> Optional[dict]:
        if no_command_id(command_id):
            command_id = None
        if command is not None and command_id is not None and float(command_id) != 0:
            raise ValueError('give either command or command_id, not both')
        if command is not None:
            return normalize_command(command)
        return command_for_id(command_id)

    def _group_values(self, value, names: Sequence[str], what: str) -> Dict[str, float]:
        if value is None:
            return {}
        if isinstance(value, Mapping):
            unknown = sorted(set(value) - set(names))
            if unknown:
                hint = " (the gripper is the separate 'gripper' key, 0 closed .. 1 open)" if 'gripper' in unknown else ''
                raise ValueError(f'{what}: unknown joint groups {unknown}; expected a subset of {list(names)}{hint}')
            out = {}
            for k, v in value.items():
                s = _scalar(v, f'{what}[{k}]')
                if s is not None:
                    out[str(k)] = s
            return out
        arr = _finite_array(value, len(names), what)
        return {g: float(v) for g, v in zip(names, arr) if not math.isnan(v)}

    def _parse_dict(self, action: Mapping, mode: str) -> ParsedAction:
        unknown = sorted(set(action) - set(DICT_KEYS))
        if unknown:
            raise ValueError(f'unknown action keys {unknown}; expected {list(DICT_KEYS)}')
        if action.get('vector') is not None:
            extra = sorted(k for k in action if k not in ('vector', 'command_id', 'command') and action[k] is not None)
            if extra:
                raise ValueError(f"'vector' carries the whole action; do not combine it with {extra}")
            return self.parse_vector(action['vector'], mode, command_id=action.get('command_id'),
                                     command=action.get('command'))
        allowed = MODE_KEYS[mode]
        for key in ('joints', 'joint_delta', 'ee_delta', 'wrist_delta'):
            if action.get(key) is not None and key not in allowed:
                raise ValueError(f"action key {key!r} does not belong to action_mode {mode!r} (use {list(allowed)})")
        parsed = ParsedAction(base=np.zeros(self.n_base))
        base = action.get('base')
        if base is not None:
            arr = np.asarray(base, dtype=float).reshape(-1)
            if self.holonomic:
                if arr.shape == (2,):
                    arr = np.array([arr[0], 0.0, arr[1]])   # [v, w]: no strafe
                parsed.base = np.nan_to_num(_finite_array(arr, 3, 'base [v_forward, v_left, yaw_rate]'), nan=0.0)
            else:
                if arr.shape == (3,):
                    arr = arr[[0, 2]]  # [v, v_left, w]: the lateral component is dropped (no strafe)
                parsed.base = np.nan_to_num(_finite_array(arr, 2, 'base [v_forward, yaw_rate]'), nan=0.0)
        if mode == 'joint':
            parsed.joints = self._group_values(action.get('joints'), self.joint_names(), 'joints')
        elif mode == 'joint_delta':
            parsed.joint_delta = self._group_values(action.get('joint_delta'), self.joint_names(), 'joint_delta')
        else:
            parsed.joint_delta = self._group_values(action.get('joint_delta'), self.aux_names(), 'joint_delta (ee_delta mode)')
            if action.get('ee_delta') is not None:
                parsed.ee_delta = np.nan_to_num(_finite_array(action['ee_delta'], 3, 'ee_delta [dx, dy, dz]'), nan=0.0)
            if action.get('wrist_delta') is not None:
                parsed.wrist_delta = np.nan_to_num(_finite_array(action['wrist_delta'], 3, 'wrist_delta [dyaw, dpitch, droll]'), nan=0.0)
        g = _scalar(action.get('gripper'), 'gripper')
        parsed.gripper = None if g is None else float(np.clip(g, 0.0, 1.0))
        parsed.command = self._resolve_command(action.get('command'), action.get('command_id'))
        if action.get('gripper_force') is not None and action.get('gripper_preload') is not None:
            raise ValueError('choose native effort or implicit spring preload')
        for key in ('gripper_force','gripper_preload'):
            if action.get(key) is None:continue
            if self.name != 'rfranka':
                raise ValueError(f'{key} requires the Rfranka physical gripper')
            force = float(_finite_array(action[key], 1, f'{key} N per finger', allow_nan=False)[0])
            limit = getattr(self, '_finger_force_limit', 20.0)
            if not 0.0 < force <= limit:
                raise ValueError(f'{key} must be in (0, {limit}] N per finger')
            if parsed.gripper is not None or (parsed.command and parsed.command.get('type') in GRIPPER_COMMAND_TYPES):
                raise ValueError(f'{key} cannot share a row with another gripper command')
            setattr(parsed,key,force)
        return parsed

    # ------------------------------------------------------------------ description for HeraEnv.spec()
    def describe(self, mode: str) -> Dict[str, Any]:
        entries = self.layout(mode)
        return {
            'embodiment': self.name, 'modes': list(self.modes), 'mode': mode, 'holonomic': bool(self.holonomic),
            'base_names': list(self.base_names),
            'flat': {'shape': [len(entries)], 'dtype': 'float32', 'names': [e.name for e in entries],
                     'entries': [e.as_dict(i) for i, e in enumerate(entries)],
                     'trailing_command_id': f'optional element {len(entries)}: command_id (integer-valued float; '
                                            'NaN or negative = no command)',
                     'nan': 'NaN = no command for that element (joint goal / gripper held, delta 0, velocity 0)'},
            'ee_frame': self.ee_frame if 'ee_delta' in self.modes else None,
            'gripper': ({'range': [0.0, 1.0], 'meaning': '0 = closed .. 1 = open, linear in the finger range'}
                        if self.has_gripper() else None),
            'gripper_force': ({'unit': 'N per finger', 'maximum': getattr(self, '_finger_force_limit', 20.0),
                               'minimum_exclusive': 0.0, 'dict_only': True,
                               'meaning': 'persistent bounded closing effort; an explicit aperture input cancels it; '
                                          'a force request does not acknowledge grasp success'}
                              if self.name == 'rfranka' else None),
            'gripper_preload': ({'unit':'N per finger','maximum':getattr(self,'_finger_force_limit',20.0),
                                'minimum_exclusive':0.0,'dict_only':True,
                                'meaning':'persistent virtual spring preload using original PD gains and native motor limits; '
                                          'ordinary aperture cancels it; requested preload is not measured contact force'}
                               if self.name=='rfranka' else None),
            'joint_names': list(self.joint_names() if mode != 'ee_delta' else ()),
            'aux_names': list(self.aux_names() if mode == 'ee_delta' else ()),
            'delta_reference': self.delta_reference, 'ee_forward': self.ee_forward,
            'delta_goal_lead_steps': self.delta_goal_lead_steps,
        }


# ======================================================================================================
# Ridgeback + Franka (rooms 0003 / 0004): base + Cartesian deltas
# ======================================================================================================

RIDGEBACK_ARM = tuple(f'panda_joint{i}' for i in range(1, 8))


class RidgebackFrankaActionAdapter(ActionAdapter):
    """Minimal adapter (module docstring): ``ee_delta`` only, through the Cartesian `TeleopSession`
    (deltas relative to its persistent tool target, which leads the measured tool by at most 8 cm)."""

    name = 'ridgeback_franka'
    modes = ('ee_delta',)
    ee_frame = 'arm base panda_link0 (Cartesian teleop target frame), not the mobile base'

    def __init__(self, control_period_s: float, physics_dt: float, arm_speed: float = 0.15,
                 arm_rotation_speed: float = 0.5, **options):
        super().__init__(control_period_s, physics_dt, **options)
        self.arm_speed, self.arm_rotation_speed = float(arm_speed), float(arm_rotation_speed)
        self._vmax, self._wmax = 0.6, 0.8  # RidgebackFrankaCfg defaults (read from the robot at bind)
        self._translation = np.zeros(3)
        self._rotation = np.zeros(3)

    def base_limits(self):
        return (self._vmax, self._wmax)

    def ee_step_limits(self):
        return np.full(3, self.arm_speed * self.control_period_s)

    def wrist_step_limits(self):
        return np.full(3, self.arm_rotation_speed * self.control_period_s)

    def proprio_joint_names(self):
        return RIDGEBACK_ARM

    def proprio_joint_units(self):
        return ('rad',) * len(RIDGEBACK_ARM)

    def bind(self, ctx) -> None:
        super().bind(ctx)
        config = getattr(ctx.robot, 'config', None)
        self._vmax = float(getattr(config, 'max_base_speed', self._vmax))
        self._wmax = float(getattr(config, 'max_base_yaw_speed', self._wmax))
        if getattr(ctx, 'control', None) is None:
            raise RuntimeError('RidgebackFrankaActionAdapter needs the Cartesian teleop session on ctx.control')
        self._translation = np.zeros(3)
        self._rotation = np.zeros(3)

    def begin(self, ctx, parsed: ParsedAction, mode: str, step_s: float) -> Dict[str, Any]:
        v, w = (float(x) for x in parsed.base)
        self.base_cmd = (float(np.clip(v, -self._vmax, self._vmax)), 0.0, float(np.clip(w, -self._wmax, self._wmax)))
        delta = np.zeros(3) if parsed.ee_delta is None else np.asarray(parsed.ee_delta, dtype=float)
        dw = np.zeros(3) if parsed.wrist_delta is None else np.asarray(parsed.wrist_delta, dtype=float)
        self._translation = delta / step_s
        self._rotation = np.array([dw[2], dw[1], dw[0]]) / step_s  # TeleopSession rotation = (roll, pitch, yaw) rates
        return {}

    def tick_kwargs(self, ctx) -> Dict[str, Any]:
        return {'base': self.base_cmd, 'translation': self._translation, 'rotation': self._rotation}

    def proprio_joints(self, ctx) -> List[float]:
        robot = ctx.robot
        q = np.asarray(robot.articulation.get_joint_positions(), dtype=float).reshape(-1)
        return [float(q[i]) for i in robot._arm_indices]


# ======================================================================================================
# Rfranka: holonomic base + Franka joints / tool-point deltas + pan / tilt head
# ======================================================================================================

RFRANKA_ARM = tuple(f'panda_joint{i}' for i in range(1, 8))
RFRANKA_HEAD = ('head_pan', 'head_tilt')
RFRANKA_JOINTS = RFRANKA_ARM + RFRANKA_HEAD
RFRANKA_GROUPS = RFRANKA_JOINTS + ('gripper',)


class RfrankaActionAdapter(ActionAdapter):
    """Rfranka (docs/rfranka.md): the shrunk Ridgeback chassis (holonomic: ``base [v_forward, v_left, yaw_rate]``),
    the Franka arm, a pan / tilt head and the Franka hand. Modes:

    * ``joint``: absolute goals for panda_joint1..7 and head_pan / head_tilt (rad);
    * ``joint_delta``: the same as deltas (``delta_reference``, clamped to a maximum lead over the measured joints);
    * ``ee_delta``: ``[dx, dy, dz]`` of the tool point (the fingertips, 0.10335 m along the hand's z) in the robot base
      frame, plus ``wrist_delta`` ``[drx, dry, drz]``: the hand's rotation this step as a rotation vector about the
      base frame's axes; solved by damped least squares on the Franka's URDF kinematics
      (`robots.franka_kinematics`) from the current arm goals; head deltas as in ``joint_delta``.

    ``gripper`` 0 = closed .. 1 = open (finger travel 0 .. 0.04 m). Discrete ``grasp`` / ``release``
    requests persist until a new explicit gripper input; contact observations determine holding.
    Joint goals go to the joint-space teleop
    session (`robots.rfranka.RfrankaJointSession`) as rates at the robot's caps, as `ScriptedDriver` does."""

    name = 'rfranka'
    modes = ACTION_MODES
    holonomic = True
    base_names = ('base_v_forward', 'base_v_left', 'base_yaw_rate')
    wrist_names = ('rx', 'ry', 'rz')
    wrist_doc = 'hand rotation about the base frame {axis} axis this step (a rotation vector component)'
    ee_frame = 'base_link (x forward, y left, z up; the tool point is the fingertips, 0.10335 m along the hand z)'
    default_lidar = ('front_laser', 'rear_laser')
    TOOL_SPEED = 0.25        # m/s: ee_delta per-step bound
    HAND_RATE = 1.0          # rad/s: wrist_delta per-step bound
    IK_ITERATIONS = 40

    def __init__(self, control_period_s: float, physics_dt: float, **options):
        super().__init__(control_period_s, physics_dt, **options)
        from ..robots import rfranka_paths
        from ..robots.franka_kinematics import rfranka_arm_model

        cfg = rfranka_paths.load_config()
        self._cfg = cfg
        self._sensors = dict(cfg['sensors'])
        self._arm = rfranka_arm_model(cfg)
        self._vmax = float(cfg['command']['max_base_speed'])
        self._wmax = float(cfg['command']['max_base_yaw_speed'])
        mast = cfg['mast']
        self._default_limits = {n: (float(lo), float(hi)) for n, lo, hi in zip(RFRANKA_ARM, self._arm.lower, self._arm.upper)}
        self._default_limits.update(head_pan=(math.radians(mast['pan']['lower_deg']), math.radians(mast['pan']['upper_deg'])),
                                    head_tilt=(math.radians(mast['tilt']['lower_deg']), math.radians(mast['tilt']['upper_deg'])),
                                    gripper=(0.0, 0.04))
        self._default_rates = {**{n: 1.0 for n in RFRANKA_ARM}, 'head_pan': 1.5, 'head_tilt': 1.5, 'gripper': 0.1}
        self.limits = dict(self._default_limits)
        self.rates = dict(self._default_rates)
        self.goals: Dict[str, float] = {}

    # -- description -------------------------------------------------------------------------------
    def joint_names(self):
        return RFRANKA_JOINTS

    def aux_names(self):
        return RFRANKA_HEAD

    def joint_units(self):
        return {**{g: 'rad' for g in RFRANKA_JOINTS}, 'gripper': 'm'}

    def joint_limits(self):
        return dict(self.limits)

    def joint_rates(self):
        return dict(self.rates)

    def base_limits(self):
        return (self._vmax, self._wmax)

    def ee_step_limits(self):
        return np.full(3, self.TOOL_SPEED * self.control_period_s)

    def wrist_step_limits(self):
        return np.full(3, self.HAND_RATE * self.control_period_s)

    def has_gripper(self):
        return True

    def camera_specs(self):
        return {name: {'resolution': tuple(int(v) for v in spec['resolution']), 'hfov_deg': spec.get('hfov_deg'),
                       'depth': spec.get('depth_range') is not None,
                       'depth_range': list(spec['depth_range']) if spec.get('depth_range') else None,
                       'mono': False, 'model': spec.get('model', '')}
                for name, spec in self._sensors.items() if spec.get('kind') == 'camera'}

    def lidar_specs(self):
        return {name: {'num_rays': int(spec['num_rays']), 'min_range': float(spec['min_range']),
                       'max_range': float(spec['max_range']), 'scan_hz': spec.get('scan_hz'), 'model': spec.get('model', ''),
                       'angle_min_deg': float(spec.get('angle_min_deg', -135.0)),
                       'angle_max_deg': float(spec.get('angle_max_deg', 135.0)),
                       'mount': 'rear (its +x faces backward)' if 'rear' in name else 'front'}
                for name, spec in self._sensors.items() if spec.get('kind') == 'scan_lidar'}

    def imu_specs(self):
        return {name: {'outputs': list(spec.get('outputs') or ('linear_acceleration', 'angular_velocity', 'orientation')),
                       'axes': spec.get('output_axes', 'body'), 'model': spec.get('model', '')}
                for name, spec in self._sensors.items() if spec.get('kind') == 'imu'}

    def proprio_joint_names(self):
        return RFRANKA_GROUPS + ('gripper_open',)

    def proprio_joint_units(self):
        units = self.joint_units()
        return tuple(units[g] for g in RFRANKA_GROUPS) + ('1',)

    # -- runtime -------------------------------------------------------------------------------------
    def bind(self, ctx) -> None:
        super().bind(ctx)
        robot = ctx.robot
        reported = robot.joint_limits() if callable(getattr(robot, 'joint_limits', None)) else {}
        self.limits = dict(self._default_limits)
        for g in RFRANKA_GROUPS:
            if reported and reported.get(g) is not None:
                self.limits[g] = (float(reported[g][0]), float(reported[g][1]))
        config = getattr(robot, 'config', None)
        self._finger_force_limit = float(getattr(config, 'finger_max_effort', 20.0))
        rates = getattr(config, 'rates', None) or {}
        self.rates = {**self._default_rates, **{k: float(v) for k, v in dict(rates).items() if k in RFRANKA_GROUPS}}
        self._vmax = float(getattr(config, 'max_base_speed', self._vmax))
        self._wmax = float(getattr(config, 'max_base_yaw_speed', self._wmax))
        positions = getattr(getattr(getattr(ctx, 'control', None), 'target', None), 'positions', None)
        if positions is None:
            raise RuntimeError('RfrankaActionAdapter needs the joint-space teleop session on ctx.control '
                               '(robots.rfranka.rfranka_joint_session: ctx.embodiment.make_teleop(robot, None, None))')
        self.goals = {g: float(v) for g, v in positions.items() if g in RFRANKA_GROUPS}
        self._requested_tool = None

    def measured(self, ctx) -> Dict[str, float]:
        state = ctx.robot.joint_state()
        return {g: float(state[g]) for g in RFRANKA_GROUPS if g in state}

    def _lead(self, group: str) -> float:
        return self.rates.get(group, 1.0) * self.control_period_s * self.delta_goal_lead_steps

    def _clip(self, group: str, value: float, measured: Optional[Mapping[str, float]] = None) -> float:
        value = float(value)
        if measured is not None and group in measured:
            lead = self._lead(group)
            value = min(max(value, measured[group] - lead), measured[group] + lead)
        lo, hi = self.limits.get(group, (-math.inf, math.inf))
        return float(min(max(value, lo), hi))

    def _reference(self, measured: Mapping[str, float]) -> Dict[str, float]:
        if self.delta_reference == 'measured':
            return {**self.goals, **dict(measured)}
        return {**dict(measured), **self.goals}

    def gripper_goal(self, opening: float) -> float:
        lo, hi = self.limits['gripper']
        return float(lo + float(np.clip(opening, 0.0, 1.0)) * (hi - lo))

    def gripper_opening(self, value: float) -> float:
        lo, hi = self.limits['gripper']
        return float(np.clip((float(value) - lo) / (hi - lo), 0.0, 1.0)) if hi > lo else 0.0

    def tool_in_base(self, q: Sequence[float]) -> np.ndarray:
        """The tool frame (4x4) in base_link for arm joints `q`."""
        return self._arm.tool_frame(np.asarray(q, float))

    def begin(self, ctx, parsed: ParsedAction, mode: str, step_s: float) -> Dict[str, Any]:
        from ..robots.franka_kinematics import axis_angle

        if parsed.gripper_force is not None and parsed.gripper_preload is not None:
            raise ValueError('choose native effort or implicit spring preload')
        for key in ('gripper_force','gripper_preload'):
            if getattr(parsed,key) is None:continue
            if parsed.gripper is not None or (parsed.command and parsed.command.get('type') in GRIPPER_COMMAND_TYPES):
                raise ValueError(f'{key} cannot share a row with another gripper command')
            force_command = getattr(ctx.robot, 'command_'+key, None)
            if not callable(force_command):
                raise RuntimeError(f'the bound robot does not support {key}')
        measured = self.measured(ctx)
        ref = self._reference(measured)
        feedback: Dict[str, Any] = {}
        base = np.asarray(parsed.base, dtype=float).reshape(-1)
        if base.shape == (2,):
            base = np.array([base[0], 0.0, base[1]])
        if mode == 'joint':
            for g, value in parsed.joints.items():
                self.goals[g] = self._clip(g, value)
        else:
            for g, delta in parsed.joint_delta.items():
                self.goals[g] = self._clip(g, ref[g] + float(delta), measured)
        if set(parsed.joints or parsed.joint_delta).intersection(RFRANKA_ARM):
            self._requested_tool = None
        if mode == 'ee_delta' and (parsed.ee_delta is not None or parsed.wrist_delta is not None):
            q_ref = np.array([ref[g] for g in RFRANKA_ARM])
            tool = self.tool_in_base(q_ref)
            delta = np.zeros(3) if parsed.ee_delta is None else np.asarray(parsed.ee_delta, dtype=float)
            dw = np.zeros(3) if parsed.wrist_delta is None else np.asarray(parsed.wrist_delta, dtype=float)
            goal_p = tool[:3, 3] + delta
            goal_r = tool[:3, :3]
            angle = float(np.linalg.norm(dw))
            if angle > 1e-9:
                goal_r = axis_angle(dw / angle, angle) @ goal_r
            self._requested_tool = (goal_p.copy(), goal_r.copy())
            q, ok, pe, re = self._arm.ik(goal_p, goal_r, q0=q_ref, posture=q_ref, iterations=self.IK_ITERATIONS,
                                         tol_pos=0.001, tol_rot=0.01, stall=8)
            clipped = False
            for i, g in enumerate(RFRANKA_ARM):
                v = self._clip(g, q[i], measured)
                clipped = clipped or abs(v - q[i]) > 1e-6
                self.goals[g] = v
            feedback = {'ee_target_in_base': [round(float(x), 6) for x in goal_p], 'ee_ik_converged': bool(ok),
                        'ee_position_error_m': round(float(pe), 6), 'ee_rotation_error_rad': round(float(re), 6),
                        'ee_clipped': bool(clipped)}
        explicit_gripper_command = parsed.command is not None and parsed.command.get('type') in GRIPPER_COMMAND_TYPES
        if parsed.gripper is not None and not explicit_gripper_command:
            clear = getattr(ctx.robot, 'clear_gripper_command', None)
            if callable(clear) and clear():
                ctx.control.target.positions['gripper'] = measured['gripper']
            self.goals['gripper'] = self.gripper_goal(parsed.gripper)
        if parsed.gripper_force is not None:
            feedback['gripper_force_request'] = ctx.robot.command_gripper_force(parsed.gripper_force)
        if parsed.gripper_preload is not None:
            feedback['gripper_preload_request'] = ctx.robot.command_gripper_preload(parsed.gripper_preload)
        vx = float(np.clip(base[0], -self._vmax, self._vmax))
        vy = float(np.clip(base[1], -self._vmax, self._vmax))
        w = float(np.clip(base[2], -self._wmax, self._wmax))
        self.base_cmd = (vx, vy, w)
        return feedback

    def finish(self, ctx) -> Dict[str, Any]:
        from .motion_feedback import native_tool_in_base, pose_residual

        measured = self.measured(ctx)
        names = [g for g in RFRANKA_JOINTS if g in measured and g in self.goals]
        remainder = {g: float(self.goals[g] - measured[g]) for g in names}
        motion = {'joint_remainder_rad': remainder,
                  'joint_error_rad': max((abs(v) for v in remainder.values()), default=0.0),
                  'grasp_confirmation': 'not_inferred_from_motion_residual'}
        try:
            actual_p, actual_r = native_tool_in_base(ctx.robot)
            target = getattr(self, '_requested_tool', None)
            if target is None:
                frame = self.tool_in_base([self.goals[g] for g in RFRANKA_ARM])
                target = (frame[:3, 3], frame[:3, :3])
            motion['tcp'] = pose_residual(*target, actual_p, actual_r)
            motion['valid'] = True
        except (AttributeError, KeyError, TypeError, ValueError):
            # Missing native readback is unavailable, never apparent convergence.
            motion.update(valid=False, reason='native_tcp_measurement_unavailable')
        control = getattr(ctx.robot, 'gripper_control_state', None)
        if callable(control):
            motion['gripper_controller'] = control()
        return {'measured_motion': motion}

    def tick_kwargs(self, ctx) -> Dict[str, Any]:
        from ..manipulation.scripted import joint_rates_toward

        rates = joint_rates_toward(self.goals, ctx.control.target.positions, float(ctx.dt), self.rates)
        active = getattr(ctx.robot, 'gripper_command_active', None)
        if callable(active) and active():
            rates.pop('gripper', None)
        return {'base': self.base_cmd, 'joint_rates': rates}

    def proprio_joints(self, ctx) -> List[float]:
        m = self.measured(ctx)
        values = [float(m.get(g, 0.0)) for g in RFRANKA_GROUPS]
        return values + [self.gripper_opening(m.get('gripper', self.limits['gripper'][0]))]

    def measured_gripper_opening(self, ctx) -> Optional[float]:
        m = self.measured(ctx)
        return None if m.get('gripper') is None else self.gripper_opening(m['gripper'])


# ======================================================================================================
# registry
# ======================================================================================================

ADAPTERS: Dict[str, type] = {'ridgeback_franka': RidgebackFrankaActionAdapter,
                             'rfranka': RfrankaActionAdapter}


def register_adapter(name: str, cls: type, replace: bool = False) -> type:
    if name in ADAPTERS and not replace:
        raise ValueError(f'an action adapter for {name!r} is already registered')
    ADAPTERS[name] = cls
    return cls


def make_adapter(embodiment: str, control_period_s: float, physics_dt: float, **options) -> ActionAdapter:
    try:
        cls = ADAPTERS[embodiment]
    except KeyError:
        raise KeyError(f'no VLA action adapter for embodiment {embodiment!r}; registered: {sorted(ADAPTERS)} '
                       '(vla.adapters.register_adapter)') from None
    return cls(control_period_s, physics_dt, **options)
