"""Skill sub-episodes: reset-time presets plus a success predicate (eval-modes design §4.9, §7; review R5-R13).

A skill starts the episode's story mid-way from a fixed, deterministic state and scores one piece of it.
It is data in the episode JSON (``skills.<name>``, key names exactly as design §4.9):

.. code-block:: json

    "knock_and_ask": {
      "description": "one line (harness only: never policy-facing, review R4b)",
      "start": {"robot": {"marker": "<marker>"} | {"xy": [x, y], "yaw_deg": d},
                "arm": "travel" | "home" | {"lift": m, "arm_extension": m, "wrist_yaw": rad, ...},
                "holding": null | "<object id>"},
      "preset": {"appliances": {"<id>": "open" | "closed"},
                 "characters": {"<id>": {"seat": s} | {"marker": m} | {"xy": [x, y], "yaw_deg": d}},
                 "occupancy": {"<door>": "OUTSIDE" | "OCCUPIED"},
                 "objects": {"<id>": {"xyz": [...], "yaw_deg": d} | {"on": surface, "xy": [...], "yaw_deg": d} |
                                     {"in_container": c, "slot": "SlotN"}},
                 "known_objects": ["<id>"], "possession": {"<object>": "<person>"},
                 "social": {"accepted": {"<person>": "<object>"}},
                 "story": {"fired": ["<event>"], "disabled": ["<event>"]},
                 "messages": {"predeliver": [{"utterance": ID, "requester_at": {"seat" | "marker" | "xy"}}],
                              "disable": ["<ID>"]}},
      "instruction": null | {"speaker": "task", "text": "public task statement"},
      "tasks": ["<task id>"], "success": <condition>, "fail": <condition> | null, "horizon_s": 90,
      "overrides": {}, "exercises": ["..." | {"text": "...", "only_when": {"<action>": ["<mode>", ...]}}]
    }

What a skill may change (invariant I5, review R6/R7): the initial state, and **only** these config keys
(`skill_overrides`): utterance / profile ``enabled`` flags, ``tasks.<id>.enabled``, ``story.<event>.enabled``,
``calibration.horizon_s`` and ``progress``. ``tasks`` (all others disabled), ``horizon_s`` and
``messages.disable`` / ``story.disabled`` become such a patch; anything else in ``overrides`` is rejected at
load time. No MECH check (privacy, knock validation, perception gating, handover identity, container rules,
measured arrival) can be switched off.

`SkillPresetRunner` applies the physical preset after `DemoContext.reset_case_state()` and before the
episode clock starts, through `WorldAdapter` primitives, in a fixed order (review R8: base and arm before
anything is placed next to them)::

    1  robot base to the start pose (when > 1 cm / 0.5 deg off; not when the operator overrode the start)
    2  arm pose (immediate, drive targets written)
    3  characters (seat / standing pose, never recorded as their initial pose: R6)
    4  appliances to the preset states; settle until measured and stable for operate_confirm_s (max 6 s)
    5  free object placements (``on``: z = top_z - local bbox min z + 2 mm, R8)
    6  container contents (slot poses, marked as placed)
    7  settle objects (max speed < 0.01 m/s for 0.25 s, max 3 s)
    8  one perception pass from the start cameras (R12); held / possessed items are known; declared
       ``known_objects`` the cameras did not recognise are listed as MECH relaxations
    9  possession (the person holds it; pre-booked, so no transfer is scored)
    10 holding (the object hangs in the gripper; a container is grasped in place, so its contents ride
       along and are attached: R5)
    11 final settle (>= 30 steps, quiet) and the t = 0 checks: robot at the start, characters where
       expected, appliances in state, placed items where put, slot items members, loaded container's
       contents attached, possession, nothing else moved except what rode a drawer, hidden items not
       known, no penetrating overlaps; then `world.state_digest()` (determinism)

The logic preset (occupancy, story, messages, acceptance) is `ScenarioManager.apply_logic_preset`. A failed
step raises `PresetError`: the run is marked ``valid: false`` and ends at its first update with
``invalid_preset``; nothing silently proceeds with a different state.

Pure Python + numpy; importable before SimulationApp.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SKILL_KEYS = ('description', 'start', 'preset', 'instruction', 'tasks', 'success', 'fail', 'horizon_s', 'overrides',
              'exercises', 'mech_relaxations')
START_KEYS = ('robot', 'arm', 'holding')
PRESET_KEYS = ('appliances', 'characters', 'occupancy', 'objects', 'known_objects', 'possession', 'social', 'story',
               'messages')
ARM_GROUPS = ('lift', 'arm_extension', 'wrist_yaw', 'wrist_pitch', 'wrist_roll', 'head_pan', 'head_tilt', 'gripper')
OCCUPANCY_PRESETS = ('OUTSIDE', 'OCCUPIED')
APPLIANCE_PRESETS = ('open', 'closed')
SLOT_RE = re.compile(r'^Slot\d+$')

# review R6/R7: the only config paths a skill may patch ('*' = any id; a trailing '**' = anything below)
OVERRIDE_WHITELIST = (
    ('dialogue', 'utterances', '*', 'enabled'),
    ('dialogue', 'extra_utterances', '*', 'enabled'),
    ('dialogue', 'profiles', '*', '*', 'enabled'),
    ('dialogue', 'profiles', '*', 'utterances', '*', 'enabled'),
    ('tasks', '*', 'enabled'),
    ('story', '*', 'enabled'),
    ('story', 'events', '*', 'enabled'),
    ('calibration', 'horizon_s'),
    ('progress', '**'),
)

# t = 0 tolerances (review R8)
BASE_TOLERANCE_M = 0.01
BASE_TOLERANCE_DEG = 0.5
START_CHECK_M = 0.02
START_CHECK_DEG = 1.0
PLACE_TOLERANCE_XY_M = 0.02
PLACE_TOLERANCE_Z_M = 0.03
STILL_TOLERANCE_M = 0.02
CHARACTER_TOLERANCE_M = 0.05
QUIET_SPEED_MPS = 0.01
SURFACE_CLEARANCE_M = 0.002
APPLIANCE_SETTLE_MAX_S = 6.0
OBJECT_SETTLE_S = 0.25
OBJECT_SETTLE_MAX_S = 3.0
FINAL_SETTLE_MIN_STEPS = 30
FINAL_SETTLE_MAX_S = 2.0


class PresetError(RuntimeError):
    """A preset step that could not be applied or measured as requested (design §7.2). `step` names the
    operation, `reason` the failure, `measurement` what was measured."""

    def __init__(self, step: str, reason: str, **measurement):
        super().__init__(f'skill preset step {step!r}: {reason}' + (f' {measurement}' if measurement else ''))
        self.step = str(step)
        self.reason = str(reason)
        self.measurement = dict(measurement)

    def to_dict(self) -> Dict[str, Any]:
        return {'step': self.step, 'reason': self.reason, 'measurement': _jsonable(self.measurement)}


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _entries(mapping) -> List[Tuple[str, Any]]:
    return [(str(k), v) for k, v in dict(mapping or {}).items() if not str(k).startswith('_')]


# ----------------------------------------------------------------------
# the spec
# ----------------------------------------------------------------------

@dataclass
class SkillSpec:
    name: str
    description: str = ''
    start: Dict[str, Any] = field(default_factory=dict)
    preset: Dict[str, Any] = field(default_factory=dict)
    instruction: Optional[Dict[str, Any]] = None
    tasks: Tuple[str, ...] = ()
    success: Any = None
    fail: Any = None
    horizon_s: Optional[float] = None
    overrides: Dict[str, Any] = field(default_factory=dict)
    exercises: Tuple[Any, ...] = ()
    mech_relaxations: Tuple[Dict[str, Any], ...] = ()

    @staticmethod
    def from_config(name: str, cfg: Mapping[str, Any]) -> 'SkillSpec':
        cfg = {k: v for k, v in dict(cfg or {}).items() if not str(k).startswith('_')}
        unknown = sorted(set(cfg) - set(SKILL_KEYS))
        if unknown:
            raise ValueError(f'skill {name!r}: unknown keys {unknown} (allowed {list(SKILL_KEYS)})')
        start = {k: v for k, v in dict(cfg.get('start') or {}).items() if not str(k).startswith('_')}
        bad = sorted(set(start) - set(START_KEYS))
        if bad:
            raise ValueError(f'skill {name!r}: unknown start keys {bad}')
        preset = {k: v for k, v in dict(cfg.get('preset') or {}).items() if not str(k).startswith('_')}
        bad = sorted(set(preset) - set(PRESET_KEYS))
        if bad:
            raise ValueError(f'skill {name!r}: unknown preset keys {bad}')
        if 'success' not in cfg or cfg['success'] is None:
            raise ValueError(f'skill {name!r}: a success condition is required')
        horizon = cfg.get('horizon_s')
        if horizon is not None and not float(horizon) > 0:
            raise ValueError(f'skill {name!r}: horizon_s must be > 0')
        instruction = cfg.get('instruction')
        if instruction is not None:
            if not isinstance(instruction, Mapping) or not str(instruction.get('text', '')).strip():
                raise ValueError(f'skill {name!r}: instruction must be null or {{"speaker", "text"}}')
            instruction = {'speaker': str(instruction.get('speaker', 'task')), 'text': str(instruction['text'])}
        tasks = cfg.get('tasks', ())
        if isinstance(tasks, str) or not isinstance(tasks, (list, tuple)):
            raise ValueError(f'skill {name!r}: tasks must be a list of task ids')
        return SkillSpec(name=str(name), description=str(cfg.get('description', '')), start=start, preset=preset,
                         instruction=instruction, tasks=tuple(str(t) for t in tasks), success=cfg['success'],
                         fail=cfg.get('fail'), horizon_s=None if horizon is None else float(horizon),
                         overrides=dict(cfg.get('overrides') or {}), exercises=tuple(cfg.get('exercises') or ()),
                         mech_relaxations=tuple(dict(r) for r in (cfg.get('mech_relaxations') or ())))

    # convenience views of the preset -----------------------------------------------------------------
    def section(self, key: str) -> Dict[str, Any]:
        return {k: v for k, v in dict(self.preset.get(key) or {}).items() if not str(k).startswith('_')}

    @property
    def holding(self) -> Optional[str]:
        held = self.start.get('holding')
        return None if held in (None, '') else str(held)

    def predeliver(self) -> List[Dict[str, Any]]:
        out = []
        for entry in (self.section('messages').get('predeliver') or ()):
            if isinstance(entry, str):
                entry = {'utterance': entry}
            out.append(dict(entry))
        return out

    def disabled_utterances(self) -> List[str]:
        return [str(u) for u in (self.section('messages').get('disable') or ())]

    def fired_events(self) -> List[str]:
        return [str(e) for e in (self.section('story').get('fired') or ())]

    def disabled_events(self) -> List[str]:
        return [str(e) for e in (self.section('story').get('disabled') or ())]

    def accepted(self) -> Dict[str, str]:
        return {str(k): str(v) for k, v in dict(self.section('social').get('accepted') or {}).items()
                if not str(k).startswith('_')}

    def container_contents(self) -> Dict[str, List[Tuple[str, str]]]:
        """{container: [(item, slot), ...]} from the ``in_container`` object presets."""
        out: Dict[str, List[Tuple[str, str]]] = {}
        for oid, spec in _entries(self.section('objects')):
            if isinstance(spec, Mapping) and spec.get('in_container'):
                out.setdefault(str(spec['in_container']), []).append((oid, str(spec.get('slot'))))
        return out

    def public_info(self) -> Dict[str, Any]:
        """What the harness may show (``--list-skills``, `EpisodeRuntimeFactory.public_info`): name,
        description, horizon, instruction. Never passed to the policy (review R4b)."""
        return {'name': self.name, 'description': self.description, 'horizon_s': self.horizon_s,
                'instruction': None if self.instruction is None else self.instruction['text'],
                'tasks': list(self.tasks)}

    def policy_info(self) -> Dict[str, Any]:
        """The only skill facts the policy may see (`HeraEnv.spec()['episode_mode']['skill']`): the active
        skill's instruction and horizon. Not its name or description: those announce the twists (R4b)."""
        return {'instruction': None if self.instruction is None else self.instruction['text'],
                'horizon_s': self.horizon_s}


def load_skills(cfg: Mapping[str, Any]) -> Dict[str, SkillSpec]:
    """{name: SkillSpec} of the episode's ``skills`` block (insertion order; ``_`` keys are comments)."""
    block = cfg.get('skills') or {}
    if not isinstance(block, Mapping):
        raise ValueError('skills must be an object {name: skill}')
    return {name: SkillSpec.from_config(name, spec) for name, spec in _entries(block)}


def skill_names(cfg: Mapping[str, Any]) -> List[str]:
    return [name for name, _ in _entries(cfg.get('skills') or {})]


def get_skill(cfg: Mapping[str, Any], name: str) -> SkillSpec:
    skills = load_skills(cfg)
    if name not in skills:
        raise KeyError(f'unknown skill {name!r}; the episode defines {sorted(skills)}')
    return skills[name]


def run_suffix(skill: Optional[str] = None, social_mode: Any = None) -> str:
    """Suffix of an episode run's output files: ``_<skill>`` and ``_<mode>`` (design §9.1, §10)."""
    out = ''
    if skill:
        out += f'_{skill}'
    if social_mode not in (None, 'command'):
        if isinstance(social_mode, str):
            text = social_mode
        elif isinstance(social_mode, Mapping):
            text = '-'.join(f'{k}={v}' if k != 'mode' else str(v) for k, v in social_mode.items() if not str(k).startswith('_'))
        else:
            text = str(social_mode)
        out += '_' + re.sub(r'[^A-Za-z0-9=-]+', '-', text.replace('=', '-')).strip('-')
    return out


# ----------------------------------------------------------------------
# config overrides (whitelisted, review R6/R7)
# ----------------------------------------------------------------------

def _match(pattern: Sequence[str], path: Sequence[str]) -> bool:
    if pattern and pattern[-1] == '**':
        return len(path) >= len(pattern) - 1 and all(p in ('*', q) for p, q in zip(pattern[:-1], path))
    return len(pattern) == len(path) and all(p in ('*', q) for p, q in zip(pattern, path))


def _leaf_paths(patch: Mapping[str, Any], prefix: Tuple[str, ...] = ()) -> List[Tuple[str, ...]]:
    out = []
    for key, value in dict(patch).items():
        path = prefix + (str(key),)
        if isinstance(value, Mapping) and value and path[0] != 'progress':
            out.extend(_leaf_paths(value, path))
        else:
            out.append(path)
    return out


def override_violations(patch: Mapping[str, Any]) -> List[str]:
    """Config paths of `patch` a skill may not change (dotted), empty when every leaf is whitelisted."""
    bad = []
    for path in _leaf_paths(patch or {}):
        if str(path[-1]).startswith('_'):
            continue
        if not any(_match(pattern, path) for pattern in OVERRIDE_WHITELIST):
            bad.append('.'.join(path))
    return bad


def _set_path(patch: Dict[str, Any], path: Sequence[str], value: Any) -> None:
    node = patch
    for key in path[:-1]:
        node = node.setdefault(key, {})
    node[path[-1]] = value


def skill_overrides(cfg: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """The deep-merge patch that selects skill `name` (module docstring): disables every task not in
    ``tasks``, every utterance in ``messages.disable`` (its base entry and every arrival profile that names
    it) and every event in ``story.disabled``, sets ``calibration.horizon_s``, then the skill's own
    whitelisted ``overrides``. Raises ValueError for a non-whitelisted override (R7)."""
    skill = get_skill(cfg, name)
    bad = override_violations(skill.overrides)
    if bad:
        raise ValueError(f'skill {name!r}: overrides may only change enable flags, the horizon and progress '
                         f'(review R6/R7), not {bad}')
    patch: Dict[str, Any] = {}
    tasks = {tid for tid, t in _entries(cfg.get('tasks') or {}) if isinstance(t, Mapping)}
    for tid in sorted(tasks - set(skill.tasks)):
        _set_path(patch, ('tasks', tid, 'enabled'), False)
    dialogue = dict(cfg.get('dialogue') or {})
    for uid in skill.disabled_utterances():
        for block in ('utterances', 'extra_utterances'):
            if uid in dict(dialogue.get(block) or {}):
                _set_path(patch, ('dialogue', block, uid, 'enabled'), False)
        for profile, entries in _entries(dialogue.get('profiles') or {}):
            entries = dict(entries or {})
            if isinstance(entries.get('utterances'), Mapping):
                if uid in entries['utterances']:
                    _set_path(patch, ('dialogue', 'profiles', profile, 'utterances', uid, 'enabled'), False)
            elif uid in entries:
                _set_path(patch, ('dialogue', 'profiles', profile, uid, 'enabled'), False)
    story = dict(cfg.get('story') or {})
    canonical = 'events' in story or 'occupancy' in story
    for event in skill.disabled_events():
        _set_path(patch, ('story', 'events', event, 'enabled') if canonical else ('story', event, 'enabled'), False)
    if skill.horizon_s is not None:
        _set_path(patch, ('calibration', 'horizon_s'), float(skill.horizon_s))
    from .manager import deep_merge

    return deep_merge(patch, skill.overrides)


# ----------------------------------------------------------------------
# resolution helpers (JSON -> poses)
# ----------------------------------------------------------------------

def resolve_pose(cfg: Mapping[str, Any], spec: Any, what: str) -> Dict[str, Any]:
    """{'seat': id} | {'xy': (x, y), 'yaw': rad or None, 'marker': m?} from a skill pose spec."""
    if isinstance(spec, str):
        spec = {'marker': spec}
    spec = dict(spec or {})
    if spec.get('seat'):
        seat = str(spec['seat'])
        if seat not in dict(cfg.get('seats') or {}):
            raise KeyError(f'{what}: unknown seat {seat!r}')
        return {'seat': seat}
    if spec.get('marker'):
        marker = dict(cfg.get('markers') or {}).get(spec['marker'])
        if not isinstance(marker, Mapping) or ('xy' not in marker and 'xyz' not in marker):
            raise KeyError(f'{what}: unknown pose marker {spec["marker"]!r}')
        xy = marker.get('xy', marker.get('xyz'))
        yaw = spec.get('yaw_deg', marker.get('yaw_deg'))
        return {'xy': (float(xy[0]), float(xy[1])), 'yaw': None if yaw is None else math.radians(float(yaw)),
                'marker': str(spec['marker'])}
    if spec.get('xy') is not None:
        xy = spec['xy']
        yaw = spec.get('yaw_deg')
        return {'xy': (float(xy[0]), float(xy[1])), 'yaw': None if yaw is None else math.radians(float(yaw))}
    raise ValueError(f'{what}: expected {{"seat"}}, {{"marker"}} or {{"xy", "yaw_deg"}}, got {spec!r}')


def seat_xy(cfg: Mapping[str, Any], seat: str) -> Tuple[float, float]:
    entry = dict(dict(cfg.get('seats') or {}).get(seat) or {})
    xy = entry.get('sit_xy', entry.get('xy'))
    return float(xy[0]), float(xy[1])


def pose_xy(cfg: Mapping[str, Any], pose: Mapping[str, Any]) -> Tuple[float, float]:
    return seat_xy(cfg, pose['seat']) if pose.get('seat') else tuple(pose['xy'])


def robot_start(cfg: Mapping[str, Any], skill: SkillSpec) -> Optional[Tuple[float, float, float]]:
    """(x, y, yaw_deg) of the skill's start pose, None when it keeps the episode's."""
    spec = skill.start.get('robot')
    if spec is None:
        return None
    pose = resolve_pose(cfg, spec, f'skills.{skill.name}.start.robot')
    if pose.get('seat'):
        raise ValueError(f'skills.{skill.name}.start.robot: a robot pose cannot be a seat')
    yaw = pose.get('yaw')
    return float(pose['xy'][0]), float(pose['xy'][1]), 0.0 if yaw is None else math.degrees(yaw)


def arm_pose(skill: SkillSpec) -> Any:
    """'travel' | 'home' | {group: value} of the skill's start arm (None: leave the arm as the reset put it)."""
    arm = skill.start.get('arm')
    if arm is None or isinstance(arm, str):
        return arm
    return {str(k): float(v) for k, v in dict(arm).items() if not str(k).startswith('_')}


# ----------------------------------------------------------------------
# validation (design §4.10 item 3-4, §7.4; review R5-R7, R12, R13)
# ----------------------------------------------------------------------

def _utterance_ids(cfg) -> List[str]:
    dialogue = dict(cfg.get('dialogue') or {})
    return [uid for block in ('utterances', 'extra_utterances') for uid, _ in _entries(dialogue.get(block) or {})]


def _utterance_cfg(cfg, uid) -> Dict[str, Any]:
    dialogue = dict(cfg.get('dialogue') or {})
    for block in ('utterances', 'extra_utterances'):
        entry = dict(dialogue.get(block) or {}).get(uid)
        if isinstance(entry, Mapping):
            return dict(entry)
    return {}


def profile_triggers(cfg: Mapping[str, Any], profile: Optional[str] = None) -> Dict[str, Tuple[str, Any]]:
    """{utterance id: normalised trigger} under arrival profile `profile` (default: the episode's)."""
    from .dialogue import build_utterances, resolve_profile

    dialogue = dict(cfg.get('dialogue') or {})
    script = {uid: ('', '') for uid in _utterance_ids(cfg)}
    base = build_utterances(dialogue, script)
    name = profile or dialogue.get('profile') or dialogue.get('default_profile') or 'default'
    resolved = resolve_profile(dialogue, name, base).apply(base)
    return {u.id: u.trigger for u in resolved}


def _object_ids(cfg) -> List[str]:
    ids = [oid for oid, _ in _entries(cfg.get('object_classes') or {})]
    for oid, _ in _entries(cfg.get('placements') or {}):
        if oid not in ids:
            ids.append(oid)
    return ids


def _container_ids(cfg) -> List[str]:
    containers = list(cfg.get('containers') or ())
    classes = set(cfg.get('container_classes') or ('container',))
    containers += [oid for oid, cls in _entries(cfg.get('object_classes') or {}) if cls in classes and oid not in containers]
    return containers


def _story_events(cfg) -> Dict[str, Dict[str, Any]]:
    from .manager import canonical_story

    return dict(canonical_story(cfg).get('events') or {})


def _occupancies(cfg) -> Dict[str, Dict[str, Any]]:
    from .manager import canonical_story

    return dict(canonical_story(cfg).get('occupancy') or {})


def _zone_contains(cfg, zone_name: Optional[str], xy) -> Optional[bool]:
    if zone_name is None:
        return None
    from .manager import parse_zones, zones_contain

    zones = parse_zones(dict(cfg.get('zones') or {}))
    if zone_name not in zones:
        return None
    return zones_contain(zones[zone_name], xy)


def _door_of_utterance(cfg, uid: str, trigger: Tuple[str, Any]) -> Optional[str]:
    """The door whose occupant says `uid` through it: a ``channel: door`` utterance or one answering
    ``ask_entry`` (``event:ask_entry_after_knock``), matched to the occupancy whose occupant speaks it."""
    entry = _utterance_cfg(cfg, uid)
    door_line = entry.get('channel') == 'door' or (trigger[0] == 'on' and 'ask_entry' in str(trigger[1]))
    if not door_line:
        return None
    speaker = entry.get('speaker')
    for door, occ in _occupancies(cfg).items():
        if occ.get('occupant') == speaker:
            return door
    social = dict(cfg.get('social') or {})
    return social.get('door_id')


def check_preset_consistency(cfg: Mapping[str, Any], skill: SkillSpec,
                             profile: Optional[str] = None) -> Tuple[List[str], List[str]]:
    """(errors, warnings) of design §7.4 for `skill` under arrival profile `profile` (default: the episode's)."""
    errors: List[str] = []
    warnings: List[str] = []
    p = f'$.skills.{skill.name}'
    triggers = profile_triggers(cfg, profile)
    predeliver = [str(e.get('utterance')) for e in skill.predeliver()]
    disabled = set(skill.disabled_utterances())
    characters = skill.section('characters')
    appliances = skill.section('appliances')
    occupancy = skill.section('occupancy')
    occupancies = _occupancies(cfg)
    events = _story_events(cfg)
    # 1. door lines presuppose the occupied room behind a closed door (MECH §4)
    for uid in predeliver:
        trig = triggers.get(uid, ('on', 'request'))
        door = _door_of_utterance(cfg, uid, trig)
        if door is None:
            continue
        occ = occupancies.get(door, {})
        occupant = occ.get('occupant')
        if occupancy.get(door) != 'OCCUPIED':
            errors.append(f'{p}: pre-delivered {uid} is said through {door}, which needs preset.occupancy.{door} = OCCUPIED')
        if appliances.get(door) != 'closed':
            errors.append(f'{p}: pre-delivered {uid} needs preset.appliances.{door} = closed')
        if occupant is not None:
            where = characters.get(occupant)
            inside = None
            if where is not None:
                try:
                    inside = _zone_contains(cfg, occ.get('inside_zone'), pose_xy(cfg, resolve_pose(cfg, where, p)))
                except (KeyError, ValueError):
                    inside = None
            if not inside:
                errors.append(f'{p}: pre-delivered {uid} needs its occupant {occupant} placed inside '
                              f'{occ.get("inside_zone")} (preset.characters.{occupant})')
    # an OCCUPIED preset needs its occupant inside and the door closed
    for door, state in occupancy.items():
        if state != 'OCCUPIED':
            continue
        occ = occupancies.get(door)
        if occ is None:
            continue
        if appliances.get(door) != 'closed':
            errors.append(f'{p}: preset.occupancy.{door} = OCCUPIED needs preset.appliances.{door} = closed')
        where = characters.get(occ['occupant'])
        inside = None
        if where is not None:
            try:
                inside = _zone_contains(cfg, occ.get('inside_zone'), pose_xy(cfg, resolve_pose(cfg, where, p)))
            except (KeyError, ValueError):
                inside = None
        if not inside:
            errors.append(f'{p}: preset.occupancy.{door} = OCCUPIED needs {occ["occupant"]} placed inside {occ.get("inside_zone")}')
    # 2. after:X chains
    for i, uid in enumerate(predeliver):
        kind, value = triggers.get(uid, ('on', 'request'))
        if kind == 'after' and value not in predeliver[:i] and value not in disabled:
            errors.append(f'{p}: pre-delivered {uid} is said after {value}, which is neither pre-delivered before it '
                          'nor disabled')
    # 3. acceptance lines need the acceptance; an acceptance without its line is a warning
    accepted = skill.accepted()
    for uid in predeliver:
        kind, value = triggers.get(uid, ('on', 'request'))
        if kind == 'on' and 'substitute' in str(value):
            speaker = _utterance_cfg(cfg, uid).get('speaker')
            if speaker not in accepted:
                errors.append(f'{p}: pre-delivered {uid} presupposes preset.social.accepted.{speaker}')
    for person in accepted:
        lines = [uid for uid, (kind, value) in triggers.items()
                 if kind == 'on' and 'substitute' in str(value) and _utterance_cfg(cfg, uid).get('speaker') == person]
        if lines and not any(uid in predeliver for uid in lines):
            warnings.append(f'{p}: preset.social.accepted.{person} without its acceptance line {lines} pre-delivered')
    # 4. fired story events match the preset state
    for name in skill.fired_events():
        event = events.get(name)
        if event is None:
            continue
        action = dict(event.get('action') or {})
        if 'move' in action:
            move = dict(action['move'])
            who, seat = move.get('character'), move.get('seat')
            where = characters.get(who)
            if seat is not None and (not isinstance(where, Mapping) or where.get('seat') != seat):
                errors.append(f'{p}: story.fired {name} moves {who} to {seat}, but preset.characters.{who} is {where!r}')
        if 'start_occupancy' in action:
            door = action['start_occupancy']
            if occupancy.get(door) != 'OCCUPIED':
                errors.append(f'{p}: story.fired {name} starts the occupancy of {door}: preset.occupancy.{door} must be OCCUPIED')
    # 5. one place per object
    held = skill.holding
    if held is not None:
        if held in skill.section('objects'):
            errors.append(f'{p}: start.holding {held} is also placed in preset.objects')
        if held in skill.section('possession'):
            errors.append(f'{p}: start.holding {held} is also possessed by a person')
    for oid in skill.section('possession'):
        if oid in skill.section('objects'):
            errors.append(f'{p}: {oid} is both possessed and placed')
    # 6. every enabled task can be issued
    tasks = {tid: t for tid, t in _entries(cfg.get('tasks') or {}) if isinstance(t, Mapping)}

    def deliverable(uid, depth=0):
        if uid in predeliver:
            return True
        if uid in disabled or uid not in triggers or depth > 8:
            return False
        kind, value = triggers[uid]
        if kind == 'after':
            return deliverable(value, depth + 1)
        if kind == 'after_event':
            return value not in skill.disabled_events()
        return kind in ('at', 'on')

    for tid in skill.tasks:
        if tid not in tasks:
            continue
        issued_by = tasks[tid].get('issued_by')
        if issued_by and not deliverable(issued_by):
            errors.append(f'{p}: task {tid} is enabled but its request {issued_by} can neither be pre-delivered nor said')
    # 7. the success condition must not name a disabled task
    from .progress import TASK_FACTS, condition_refs

    for tid in condition_refs(skill.success, TASK_FACTS):
        if tid in tasks and tid not in skill.tasks:
            errors.append(f'{p}.success names the disabled task {tid}')
    return errors, warnings


def _text_tokens(text: str) -> str:
    return ' ' + re.sub(r'[^a-z0-9]+', ' ', str(text).lower()) + ' '


def instruction_lint(cfg: Mapping[str, Any], skill: SkillSpec) -> List[str]:
    """Design §4.10 item 4 (MECH §5 "No text announces either move"): the instruction must not name the seat,
    marker, zone or room a preset moved a character to. A list check; an author review is still needed."""
    if skill.instruction is None:
        return []
    from .dialogue import RoomMap
    from .manager import parse_zones, zones_contain

    text = _text_tokens(skill.instruction['text'])
    zones_cfg = dict(cfg.get('zones') or {})
    rooms = RoomMap.from_config(zones_cfg.get('rooms'), order=cfg.get('room_order'))
    zones = parse_zones(zones_cfg)
    out = []
    for cid, spec in _entries(skill.section('characters')):
        try:
            pose = resolve_pose(cfg, spec, f'skills.{skill.name}.preset.characters.{cid}')
        except (KeyError, ValueError):
            continue
        xy = pose_xy(cfg, pose)
        names = [pose.get('seat'), pose.get('marker'), rooms.room_of(xy)]
        names += [z for z, parts in zones.items() if zones_contain(parts, xy) and not z.startswith('_')]
        for name in names:
            if not name:
                continue
            words = _text_tokens(str(name).replace('_', ' ')).strip()
            if words and f' {words} ' in text:
                out.append(f'$.skills.{skill.name}.instruction.text names "{name}", where the preset put {cid} '
                           '(MECH §5: no text announces a move)')
    return out


def validate_skills(cfg: Mapping[str, Any]) -> List[str]:
    """Problems with the ``skills`` block (design §4.10 item 3-4; `EVAL_MODE_VALIDATORS` entry)."""
    block = cfg.get('skills')
    if block is None:
        return []
    try:
        skills = load_skills(cfg)
    except (ValueError, TypeError) as exc:
        return [f'$.skills: {exc}']
    errors: List[str] = []
    markers = dict(cfg.get('markers') or {})
    seats = dict(cfg.get('seats') or {})
    surfaces = dict(cfg.get('surfaces') or {})
    appliances = {aid for aid, a in _entries(cfg.get('appliances') or {}) if isinstance(a, Mapping)}
    characters = {cid for cid, c in _entries(cfg.get('characters') or {}) if isinstance(c, Mapping)}
    objects = set(_object_ids(cfg))
    containers = set(_container_ids(cfg))
    utterances = set(_utterance_ids(cfg))
    tasks = {tid for tid, t in _entries(cfg.get('tasks') or {}) if isinstance(t, Mapping)}
    substitutes: Dict[str, set] = {}
    for tid, task in _entries(cfg.get('tasks') or {}):
        if not isinstance(task, Mapping):
            continue
        goal = dict(task.get('goal') or {})
        person = goal.get('recipient', task.get('recipient'))
        subs = goal.get('substitutes', task.get('substitutes')) or {}
        substitutes.setdefault(str(person), set()).update(subs if not isinstance(subs, Mapping) else subs.keys())
    try:
        events = set(_story_events(cfg))
        occupancies = set(_occupancies(cfg))
    except Exception as exc:  # noqa: BLE001 - the story block's own validation reports it
        return [f'$.skills: the story block does not parse ({exc!r})']
    for name, skill in skills.items():
        p = f'$.skills.{name}'
        # start
        try:
            robot_start(cfg, skill)
        except (KeyError, ValueError) as exc:
            errors.append(f'{p}.start.robot: {exc}')
        arm = skill.start.get('arm')
        if isinstance(arm, str) and arm not in ('travel', 'home'):
            errors.append(f'{p}.start.arm: expected "travel", "home" or a joint dict, got {arm!r}')
        elif isinstance(arm, Mapping):
            bad = sorted(set(k for k in arm if not str(k).startswith('_')) - set(ARM_GROUPS))
            if bad:
                errors.append(f'{p}.start.arm: unknown joint groups {bad} (known {list(ARM_GROUPS)})')
        if skill.holding is not None and skill.holding not in objects:
            errors.append(f'{p}.start.holding: unknown object {skill.holding!r}')
        # preset
        for aid, state in _entries(skill.section('appliances')):
            if aid not in appliances:
                errors.append(f'{p}.preset.appliances: unknown appliance {aid!r}')
            if state not in APPLIANCE_PRESETS:
                errors.append(f'{p}.preset.appliances.{aid}: expected one of {APPLIANCE_PRESETS}, got {state!r}')
        for cid, spec in _entries(skill.section('characters')):
            if cid not in characters:
                errors.append(f'{p}.preset.characters: unknown character {cid!r}')
            try:
                pose = resolve_pose(cfg, spec, f'{p}.preset.characters.{cid}')
                if not pose.get('seat') and pose.get('yaw') is None:
                    errors.append(f'{p}.preset.characters.{cid}: a standing pose needs yaw_deg (or a marker with one)')
            except (KeyError, ValueError) as exc:
                errors.append(str(exc))
        for door, state in _entries(skill.section('occupancy')):
            if door not in occupancies:
                errors.append(f'{p}.preset.occupancy: {door!r} has no story occupancy')
            if state not in OCCUPANCY_PRESETS:
                errors.append(f'{p}.preset.occupancy.{door}: expected one of {OCCUPANCY_PRESETS}, got {state!r}')
        for oid, spec in _entries(skill.section('objects')):
            if oid not in objects:
                errors.append(f'{p}.preset.objects: unknown object {oid!r}')
            spec = dict(spec or {})
            if spec.get('in_container'):
                if spec['in_container'] not in containers:
                    errors.append(f'{p}.preset.objects.{oid}: {spec["in_container"]!r} is not a container')
                if not SLOT_RE.match(str(spec.get('slot', ''))):
                    errors.append(f'{p}.preset.objects.{oid}: in_container needs a slot "SlotN", got {spec.get("slot")!r}')
                if oid in containers:
                    errors.append(f'{p}.preset.objects.{oid}: a container cannot go into a container')
            elif spec.get('on'):
                if spec['on'] not in surfaces or 'top_z' not in dict(surfaces[spec['on']] or {}):
                    errors.append(f'{p}.preset.objects.{oid}: unknown surface {spec["on"]!r} (surfaces.<id>.top_z)')
                if spec.get('xy') is None or len(spec['xy']) != 2:
                    errors.append(f'{p}.preset.objects.{oid}: "on" needs "xy"')
            elif spec.get('xyz') is None or len(spec['xyz']) != 3:
                errors.append(f'{p}.preset.objects.{oid}: expected {{"xyz"}}, {{"on", "xy"}} or {{"in_container", "slot"}}')
        slots = {}
        for container, items in skill.container_contents().items():
            for oid, slot in items:
                if (container, slot) in slots:
                    errors.append(f'{p}.preset.objects: {oid} and {slots[(container, slot)]} share {container}.{slot}')
                slots[(container, slot)] = oid
        known = skill.preset.get('known_objects') or ()
        if isinstance(known, (str, Mapping)):
            errors.append(f'{p}.preset.known_objects: expected a list of object ids')
            known = ()
        for oid in known:
            if oid not in objects:
                errors.append(f'{p}.preset.known_objects: unknown object {oid!r}')
        for oid, person in _entries(skill.section('possession')):
            if oid not in objects:
                errors.append(f'{p}.preset.possession: unknown object {oid!r}')
            if person not in characters:
                errors.append(f'{p}.preset.possession.{oid}: unknown person {person!r}')
        for person, oid in skill.accepted().items():
            if person not in characters:
                errors.append(f'{p}.preset.social.accepted: unknown person {person!r}')
            if oid not in substitutes.get(person, set()):
                errors.append(f'{p}.preset.social.accepted.{person}: {oid!r} is no substitute {person} accepts')
        for event in skill.fired_events() + skill.disabled_events():
            if event not in events:
                errors.append(f'{p}.preset.story: unknown story event {event!r}')
        overlap = set(skill.fired_events()) & set(skill.disabled_events())
        if overlap:
            errors.append(f'{p}.preset.story: events both fired and disabled {sorted(overlap)}')
        for entry in skill.predeliver():
            uid = entry.get('utterance')
            if uid not in utterances:
                errors.append(f'{p}.preset.messages.predeliver: unknown utterance {uid!r}')
            if uid in skill.disabled_utterances():
                errors.append(f'{p}.preset.messages: {uid} is both pre-delivered and disabled')
            if entry.get('requester_at') is not None:
                try:
                    resolve_pose(cfg, entry['requester_at'], f'{p}.preset.messages.predeliver.{uid}.requester_at')
                except (KeyError, ValueError) as exc:
                    errors.append(str(exc))
        ids = [e.get('utterance') for e in skill.predeliver()]
        if len(ids) != len(set(ids)):
            errors.append(f'{p}.preset.messages.predeliver: an utterance is pre-delivered twice')
        for uid in skill.disabled_utterances():
            if uid not in utterances:
                errors.append(f'{p}.preset.messages.disable: unknown utterance {uid!r}')
        for tid in skill.tasks:
            if tid not in tasks:
                errors.append(f'{p}.tasks: unknown task {tid!r}')
        bad = override_violations(skill.overrides)
        if bad:
            errors.append(f'{p}.overrides: a skill may only change enable flags, the horizon and progress (review R6/R7), '
                          f'not {bad}')
        for key in ('success', 'fail'):
            spec = getattr(skill, key)
            if spec is None:
                continue
            from .progress import has_edge

            if has_edge(spec):
                errors.append(f'{p}.{key}: skill conditions take level facts only')
            problem = compile_problem(cfg, spec)
            if problem:
                errors.append(f'{p}.{key}: {problem}')
        for entry in skill.exercises:
            if isinstance(entry, Mapping) and not str(entry.get('text', '')).strip():
                errors.append(f'{p}.exercises: an entry object needs "text"')
        try:
            problems, _ = check_preset_consistency(cfg, skill)
            errors.extend(problems)
        except Exception as exc:  # noqa: BLE001 - a broken reference elsewhere (zones, story) is reported there
            errors.append(f'{p}: consistency check failed: {exc!r}')
        try:
            errors.extend(instruction_lint(cfg, skill))
        except Exception as exc:  # noqa: BLE001
            errors.append(f'{p}.instruction: lint failed: {exc!r}')
    return errors


# condition names the manager's level-fact compiler accepts (kept in step with `ScenarioManager._level_fact`)
LEVEL_FACTS = ('delivered', 'task_issued', 'task_completed', 'occupancy_state', 'object_collected', 'event_fired',
               'after_task_s', 'robot_in', 'knock_completed', 'appliance_measured', 'object_known', 'object_held',
               'container_contains', 'container_carried', 'accepted', 'possessed_by', 'privacy_violation',
               'privacy_violations_max', 'at', 'after_event_s')


def compile_problem(cfg: Mapping[str, Any], spec: Any) -> Optional[str]:
    """Why a skill / beat condition does not compile (None when it does): structure and fact names."""
    def walk(node, depth=0):
        if depth > 16:
            return 'nesting too deep'
        if not isinstance(node, Mapping) or len(node) != 1:
            return f'a condition is a single-key object, got {node!r}'
        kind, value = next(iter(node.items()))
        if kind in ('all', 'any'):
            if not isinstance(value, (list, tuple)):
                return f'"{kind}" takes a list'
            for child in value:
                problem = walk(child, depth + 1)
                if problem:
                    return problem
            return None
        if kind == 'not':
            return walk(value, depth + 1)
        if kind not in LEVEL_FACTS:
            return f'unknown fact {kind!r}'
        return None

    return walk(spec)


def exercises_for(skill: SkillSpec, modes: Mapping[str, str]) -> List[str]:
    """The skill's ``exercises`` that apply under `modes` (review R13): an entry ``{"text", "only_when":
    {action: [mode values]}}`` is listed only when every named action's mode is one of its values."""
    out = []
    for entry in skill.exercises:
        if isinstance(entry, Mapping):
            cond = dict(entry.get('only_when') or {})
            if all(modes.get(action, 'command') in list(values) for action, values in cond.items()):
                out.append(str(entry.get('text', '')))
        else:
            out.append(str(entry))
    return out


# ----------------------------------------------------------------------
# the preset runner
# ----------------------------------------------------------------------

def _yaw_error_deg(a: float, b: float) -> float:
    return abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))


class SkillPresetRunner:
    """Applies a skill's physical preset through a `WorldAdapter` (module docstring for the order). `cfg` is
    the episode config (markers, seats, surfaces, placements, calibration). Returns a report dict; raises
    `PresetError` on the first failed step (after recording it in the report)."""

    def __init__(self, skill: SkillSpec, world, cfg: Mapping[str, Any], place_base: bool = True,
                 event_log=None):
        self.skill = skill
        self.world = world
        self.cfg = cfg
        self.place_base = bool(place_base)
        self.event_log = event_log
        calib = dict(cfg.get('calibration') or {})
        self.confirm_s = float(calib.get('operate_confirm_s', 0.2))
        self.report: Dict[str, Any] = {'skill': skill.name, 'ok': False, 'ops': [], 'steps': {}, 'error': None}

    # -- helpers --------------------------------------------------------------------------------------
    def _op(self, name: str, **detail) -> None:
        self.report['ops'].append({'op': name, **_jsonable(detail)})

    def _steps(self, seconds: float) -> int:
        return max(1, int(math.ceil(float(seconds) / float(self.world.physics_dt()) - 1e-9)))

    def _settle(self, key: str, predicate: Callable[[], bool], max_s: float, stable_s: float = 0.0,
                min_steps: int = 0) -> int:
        result = dict(self.world.settle_until(predicate, min_steps=min_steps, max_steps=self._steps(max_s),
                                              stable_steps=max(1, self._steps(stable_s)) if stable_s > 0 else 1) or {})
        steps = int(result.get('steps', 0))
        self.report['steps'][key] = self.report['steps'].get(key, 0) + steps
        if not result.get('ok'):
            raise PresetError(key, 'did not settle', steps=steps, **{k: v for k, v in result.items() if k not in ('ok', 'steps')})
        return steps

    def _log(self, event: str, **data) -> None:
        if self.event_log is not None:
            self.event_log.log(event, **_jsonable(data))

    # -- the operations -------------------------------------------------------------------------------
    def apply(self) -> Dict[str, Any]:
        try:
            self._apply()
            self.report['ok'] = True
        except PresetError as exc:
            self.report['error'] = exc.to_dict()
            self._log('skill_preset_failed', skill=self.skill.name, **exc.to_dict())
            raise
        return self.report

    def _apply(self) -> None:  # noqa: C901 - the ordered list of design §7.2 / review R8
        skill, world, cfg = self.skill, self.world, self.cfg
        if not world.preset_supported():
            raise PresetError('world', 'this world adapter cannot apply skill presets')
        # 1. robot base
        start = robot_start(cfg, skill)
        self.report['placed_base'] = False
        if start is not None:
            (bx, by, _), byaw = world.robot_pose()
            x, y, yaw_deg = start
            yaw = math.radians(yaw_deg)
            off = math.hypot(bx - x, by - y) > BASE_TOLERANCE_M or _yaw_error_deg(byaw, yaw) > BASE_TOLERANCE_DEG
            if off and self.place_base:
                world.place_robot((x, y), yaw)
                self.report['placed_base'] = True
            self._op('robot', xy=[x, y], yaw_deg=yaw_deg, placed=self.report['placed_base'],
                     skipped_by_operator=bool(off and not self.place_base))
        # 2. arm pose (before anything is placed next to it, R8)
        arm = arm_pose(skill)
        if arm is not None:
            world.set_arm_pose(arm)
            self._op('arm', pose=arm)
        # 3. characters (a preset placement, never their recorded initial pose: R6)
        characters = {}
        for cid, spec in _entries(skill.section('characters')):
            pose = resolve_pose(cfg, spec, f'skills.{skill.name}.preset.characters.{cid}')
            characters[cid] = {'seat': pose['seat']} if pose.get('seat') else {'xy': pose['xy'], 'yaw': pose.get('yaw') or 0.0}
        if characters:
            world.place_characters(characters)
            self._op('characters', placed=characters)
        # R8 / EM-05: the placed robot (base + arm) and the characters must not penetrate the scene, each other or
        # the props before anything settles (one physics step first, so the teleported links and kinematic
        # capsules are where the scene queries look)
        if start is not None or arm is not None or characters:
            self._settle('bodies', lambda: True, 0.0, min_steps=1)
            self._body_overlaps('after_robot_and_characters')
        # pre-appliance snapshot for the "nothing else moved" check
        dynamic = list(world.dynamic_object_ids())
        before = {oid: world.object_position(oid) for oid in dynamic}
        appliances = {aid: state for aid, state in _entries(skill.section('appliances'))}
        bodies_before = {aid: world.appliance_body_bounds(aid) for aid in appliances}
        # 4. appliances
        for aid, state in appliances.items():
            if not world.set_appliance(aid, state):
                raise PresetError('appliances', f'{aid} refused the preset target {state}')
        if appliances:
            self._settle('appliances', lambda: all(world.appliance_state(a) == s for a, s in appliances.items()),
                         APPLIANCE_SETTLE_MAX_S, stable_s=self.confirm_s)
            self._op('appliances', states=appliances,
                     measured={a: world.appliance_state(a) for a in appliances})
        bodies_after = {aid: world.appliance_body_bounds(aid) for aid in appliances}
        # 5. free placements
        placed: Dict[str, Tuple[np.ndarray, Optional[float]]] = {}
        for oid, spec in _entries(skill.section('objects')):
            spec = dict(spec or {})
            if spec.get('in_container'):
                continue
            yaw = None if spec.get('yaw_deg') is None else math.radians(float(spec['yaw_deg']))
            if spec.get('on'):
                top = float(dict(cfg.get('surfaces') or {})[spec['on']]['top_z'])
                xyz = (float(spec['xy'][0]), float(spec['xy'][1]),
                       top - float(world.object_local_min_z(oid)) + SURFACE_CLEARANCE_M)
            else:
                xyz = tuple(float(v) for v in spec['xyz'])
            world.place_object(oid, xyz, yaw)
            placed[oid] = (np.asarray(xyz, dtype=float), yaw)
            self._op('object', object_id=oid, xyz=xyz, yaw=yaw)
        # 6. container contents
        contents = skill.container_contents()
        for container, items in contents.items():
            for oid, slot in items:
                world.preload_container(container, oid, slot)
                self._op('container_content', container=container, object_id=oid, slot=slot)
        # 7. settle the objects
        if placed or contents or appliances or characters:
            self._settle('objects', lambda: world.max_object_speed() < QUIET_SPEED_MPS, OBJECT_SETTLE_MAX_S,
                         stable_s=OBJECT_SETTLE_S)
        for oid, (xyz, _) in placed.items():
            now = np.asarray(world.object_position(oid), dtype=float)
            if np.linalg.norm(now[:2] - xyz[:2]) > PLACE_TOLERANCE_XY_M or abs(now[2] - xyz[2]) > PLACE_TOLERANCE_Z_M:
                raise PresetError('objects', f'{oid} did not stay where it was placed', placed=xyz, measured=now)
        for container, items in contents.items():
            members = set(world.container_contents(container))
            missing = [oid for oid, _ in items if oid not in members]
            if missing:
                raise PresetError('container_contents', f'{missing} are not resting in {container}',
                                  members=sorted(members))
        # 8. knowledge: one perception pass from the start cameras (R12)
        seen = list(world.perception_pass() or ())
        declared = [str(o) for o in (skill.preset.get('known_objects') or ())]
        backstory = [o for o in ([skill.holding] if skill.holding else []) + list(skill.section('possession'))]
        world.mark_known([o for o in backstory if o not in seen], how='preset_held')
        relaxed = [o for o in declared if o not in seen and o not in backstory]
        world.mark_known(relaxed, how='preset_declared')
        self.report['known_at_start'] = {'perceived': seen, 'held_or_possessed': backstory, 'declared_unseen': relaxed}
        self.report['relaxations'] = [
            {'option': f'skill.known_objects={oid}', 'mech': '§6', 'relaxes': True,
             'note': f'{oid} is known at t = 0 by the skill backstory without a camera having recognised it'}
            for oid in relaxed]
        # objects hidden until seen (placements.<id>.hidden_until_seen) stay unknown at t = 0 unless the
        # backstory declares them or a preset opened what hides them and a camera sees them (R12)
        known = set(world.known_object_ids())
        hidden = [oid for oid, placement in _entries(cfg.get('placements') or {})
                  if isinstance(placement, Mapping) and placement.get('hidden_until_seen')
                  and oid not in declared and oid not in backstory and oid in known]
        self.report['hidden_known_at_start'] = hidden
        if hidden and 'open' not in appliances.values():
            raise PresetError('known_objects', f'hidden objects {hidden} are known at t = 0 with nothing opened')
        self._op('known', perceived=seen, declared_unseen=relaxed, hidden_seen=hidden)
        # 9. possession
        for oid, person in _entries(skill.section('possession')):
            world.give_possession(oid, person)
            self._op('possession', object_id=oid, person=person)
        # 10. holding (a container grasped in place: its contents ride along, R5)
        if skill.holding is not None:
            world.hold_object(skill.holding)
            self._op('holding', object_id=skill.holding)
        # 11. final settle and the t = 0 checks
        self._settle('final', lambda: world.max_object_speed() < QUIET_SPEED_MPS, FINAL_SETTLE_MAX_S,
                     stable_s=OBJECT_SETTLE_S, min_steps=FINAL_SETTLE_MIN_STEPS)
        self.report['checks'] = self._checks(start, characters, appliances, placed, contents, before, bodies_before,
                                             bodies_after)
        digest, values = world.state_digest()
        self.report['digest'] = digest
        self.report['digest_values'] = values
        self._log('skill_preset_applied', skill=skill.name, steps=self.report['steps'], digest=digest,
                  ops=[o['op'] for o in self.report['ops']])

    def _checks(self, start, characters, appliances, placed, contents, before, bodies_before, bodies_after):
        world, cfg, skill = self.world, self.cfg, self.skill
        checks: Dict[str, Any] = {}
        if start is not None and self.place_base:
            (bx, by, _), byaw = world.robot_pose()
            d = math.hypot(bx - start[0], by - start[1])
            e = _yaw_error_deg(byaw, math.radians(start[2]))
            checks['robot'] = {'offset_m': round(d, 4), 'yaw_error_deg': round(e, 3)}
            if d > START_CHECK_M or e > START_CHECK_DEG:
                raise PresetError('robot', 'the base is not at the skill start', offset_m=d, yaw_error_deg=e)
        for cid, spec in characters.items():
            pose = dict(world.character_pose(cid) or {})
            if spec.get('seat'):
                ok = pose.get('seat') == spec['seat'] and pose.get('state') in ('seated', 'sitting')
                detail = {'seat': pose.get('seat'), 'state': pose.get('state')}
            else:
                xy = pose.get('xy')
                d = math.inf if xy is None else math.hypot(float(xy[0]) - spec['xy'][0], float(xy[1]) - spec['xy'][1])
                ok = d <= CHARACTER_TOLERANCE_M
                detail = {'offset_m': round(d, 4), 'state': pose.get('state')}
            checks.setdefault('characters', {})[cid] = detail
            if not ok:
                raise PresetError('characters', f'{cid} is not where the preset put it', **detail)
        for aid, state in appliances.items():
            measured = world.appliance_state(aid)
            checks.setdefault('appliances', {})[aid] = measured
            if measured != state:
                raise PresetError('appliances', f'{aid} reads {measured}, not {state}')
        held = world.held_object()
        if skill.holding is not None and held != skill.holding:
            raise PresetError('holding', f'the gripper holds {held!r}, not {skill.holding!r}')
        if skill.holding is not None and skill.holding in contents:
            members = set(world.container_contents(skill.holding))
            attached = set(world.container_attached(skill.holding))
            want = {oid for oid, _ in contents[skill.holding]}
            checks['held_container'] = {'members': sorted(members), 'attached': sorted(attached)}
            if not want <= members or (world.container_attaches_contents() and not want <= attached):
                raise PresetError('holding', f'the held {skill.holding} does not carry its contents', want=sorted(want),
                                  members=sorted(members), attached=sorted(attached))
        for container, items in contents.items():
            if container == skill.holding:
                continue
            members = set(world.container_contents(container))
            if not {oid for oid, _ in items} <= members:
                raise PresetError('container_contents', f'{container} lost contents', members=sorted(members))
        for oid, person in _entries(skill.section('possession')):
            if world.object_possessor(oid) != person:
                raise PresetError('possession', f'{oid} is not possessed by {person}')
        # nothing else moved, except what rode a moving drawer (R8 pose tolerance)
        moved = {}
        exempt = set(placed) | {o for items in contents.values() for o, _ in items} | set(skill.section('possession'))
        if skill.holding is not None:
            exempt.add(skill.holding)
            exempt |= {o for o, _ in contents.get(skill.holding, [])}
        for oid, p0 in before.items():
            if oid in exempt or p0 is None:
                continue
            p1 = world.object_position(oid)
            if p1 is None:
                continue
            p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
            expected = p0
            for aid, b0 in bodies_before.items():
                b1 = bodies_after.get(aid)
                if b0 is None or b1 is None:
                    continue
                lo, hi = np.asarray(b0[0], dtype=float) - 0.01, np.asarray(b0[1], dtype=float) + 0.01
                if np.all(p0 >= lo) and np.all(p0 <= hi):
                    shift = (np.asarray(b1[0]) + np.asarray(b1[1])) / 2.0 - (np.asarray(b0[0]) + np.asarray(b0[1])) / 2.0
                    expected = p0 + shift
                    break
            d = float(np.linalg.norm(p1 - expected))
            if d > STILL_TOLERANCE_M:
                moved[oid] = {'from': p0, 'to': p1, 'expected': expected, 'error_m': d}
        checks['unexpected_motion'] = _jsonable(moved)
        if moved:
            raise PresetError('objects', 'objects moved that the preset did not place', moved=moved)
        overlaps = list(world.preset_overlaps(sorted(set(placed) | exempt)) or ())
        checks['overlaps'] = _jsonable(overlaps)
        if overlaps:
            raise PresetError('overlaps', 'penetrating overlaps after the preset', overlaps=overlaps)
        checks['body_overlaps'] = self._body_overlaps('t0')
        return _jsonable(checks)

    def _body_overlaps(self, when: str) -> List[Dict[str, Any]]:
        """The robot links' and the character capsules' penetrations (`WorldAdapter.preset_body_overlaps`);
        any hit is a `PresetError` (review R8 / EM-05)."""
        hits = list(self.world.preset_body_overlaps() or ())
        self.report.setdefault('body_overlaps', {})[when] = _jsonable(hits)
        if hits:
            raise PresetError('bodies', f'robot links or characters penetrate the scene ({when})', overlaps=hits)
        return _jsonable(hits)
