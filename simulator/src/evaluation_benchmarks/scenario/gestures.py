"""Embodied social actions: gesture detectors that *select* an existing social action (eval-modes §5).

A gesture is a second way to select an action, never a second implementation (invariant I2):

* **knock** (`KnockGestureDetector`): >= ``min_taps`` deliberate taps of the robot's own end-effector on a
  patch of the selected door leaf, with out-and-back retreats, while the base is stopped in the door's
  knock zone facing it. It ends in `SocialActions.complete_knock` (the command knock's completion code);
  with ``ask_entry: with_knock`` / ``either`` it is a compound knock + ask (MECH §3).
* **present** (`PresentGestureDetector`): the actual held item held out toward a person, still, for
  ``dwell_s``, at a distance band *disjoint from the handover range* (review R2a), after a deliberate arm
  offer motion (R2b), at or above the person's torso height minus a margin and inside their view (R2c).
  It ends in `SocialActions.say(intent='ask_substitute')`.
* Physical handover needs an actuated receiving hand. The live runtime does not intercept
  release to manufacture a transfer; current human assets return unsupported.
* The legacy operate detector's grip/drag callbacks are unsupported in the live world.
  Passive doors and drawers move through actual robot contact only.
* A knock tap is a deliberate stroke (review EM-02): from beyond ``release_m`` (0.08) onto the face without
  backing off, within ``max_stroke_s``; the contact ends within ``max_contact_s``; the retreat is one steady
  out-stroke. A noisy arm parked at the door never knocks by itself.

Measurement without contact sensors (§5.2): the probe points (`WorldAdapter.gesture_probe_points`, the
Stretch's gripper-link collision boxes plus the grasp centre) are compared with a patch box fixed to the
door leaf (the ``knock_anchor`` prim under the leaf body moves with it). A tap is a *swept* crossing of
the ``touch_m`` band between consecutive updates (onset time interpolated, so the verdicts do not depend
on the update rate), confirmed by a ray from the tap point whose first hit must be the selected leaf.
Nothing reads contact reports or impulses; the door's reaction plays no part, beyond the separate check
that it stays measured ``closed``. There is no artificial latch in the physical runtime.

Policy boundary (I3, review R4): detectors produce no action results and no messages of their own.
Failures, rejections and progress go to the privileged log only; the world's response (an answer through
the door, ``P1_ACCEPT``, the item in the person's hand or on the floor, the drawer moving) is the only
feedback. Messages a gesture causes carry ``reply_to: null``; internal acknowledgements use a private
``gesture_###`` id space that never reaches ``action_results``.

Determinism (I4): pure functions of (config, the ordered snapshots): the manager's episode clock and
measured state, no randomness, no wall clock; ties break by config order (doors, persons) and probe index.

Code defaults are robot- and scene-agnostic timing numbers only (review R14): the knock patch size, the
offer band and the arm axis come from the episode JSON / the embodiment.

Pure Python + numpy; importable before SimulationApp.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .geometry import hit_belongs_to, receive_point, segment_first_hit, wrap_angle
from .modes import (
    GESTURE, compound_ask, gesture_enabled, resolve_social_modes,
)

# ----------------------------------------------------------------------
# configuration (design §4.2-4.6 with the review changes)
# ----------------------------------------------------------------------

GESTURE_KINDS = ('knock', 'present', 'handover', 'operate')

#: robot- and scene-agnostic knock timing / threshold defaults (§4.2)
KNOCK_DEFAULTS: Dict[str, Any] = {
    # release_m 0.08 (the design's 0.05 let an arm jittering by ~1 cm per 10 Hz step knock by itself: review EM-02,
    # swept in dev_log 2026-09-30 "eval modes review fixes")
    'touch_m': 0.015, 'release_m': 0.08, 'max_penetration_m': 0.02, 'min_taps': 2, 'min_interval_s': 0.2,
    'max_gap_s': 1.5, 'window_s': 4.0, 'approach_angle_deg': 60.0, 'min_approach_speed_mps': 0.02,
    'cooldown_s': 2.0, 'edge_margin_m': 0.02, 'handle_keepout_m': 0.01, 'leaf_region_m': 0.5,
    'ray_front_m': 0.10, 'ray_back_m': 0.05,
    # the deliberate stroke (review EM-02: a noisy arm parked at the door must never knock): every tap is
    # the end of one approach that starts beyond release_m and closes in on the face without backing off
    # more than stroke_reversal_m, within max_stroke_s; contact then ends (a retreat beyond release_m)
    # within max_contact_s
    'stroke_reversal_m': 0.01, 'max_stroke_s': 1.0, 'max_contact_s': 1.0,
}
KNOCK_KEYS = tuple(KNOCK_DEFAULTS) + ('zone', 'facing_axis', 'facing_tolerance_deg', 'patch', 'probe',
                                      'include_held_object', 'leaf_contact', 'allow_unlatched', 'latch')
PATCH_KEYS = ('anchor', 'anchor_prim', 'face_offset_m', 'half_width_m', 'half_height_m', 'u_axis', 'v_axis',
              'normal_local')
LATCH_KEYS = ('stiffness', 'damping', 'max_force', 'engage_after_s', 'active_when')
LEAF_CONTACTS = ('latched', 'physical')  # 'filtered' is not supported (review R15: a 10 Hz policy overshoots 2 cm)
PROBES = ('embodiment', 'tool')  # 'overlap' (PhysX overlap query) is not implemented
FACING_AXES = ('base', 'arm')

PRESENT_DEFAULTS: Dict[str, Any] = {
    'still_speed_mps': 0.03, 'dwell_s': 1.0, 'person_fov_deg': 180.0, 'require_line_of_sight': True,
    'los_interval_s': 0.1, 'cooldown_s': 5.0, 'approach_m': 0.10, 'approach_window_s': 3.0,
    'max_below_torso_m': 0.20, 'min_outside_footprint_m': 0.10, 'toward_margin_m': 0.10,
    'incidental_margin_m': 0.05,
}
PRESENT_KEYS = tuple(PRESENT_DEFAULTS) + ('range_m', 'offer_range_m', 'min_offer_m', 'tool_z_range_m',
                                          'rearm_distance_m', 'require_robot_view')

HANDOVER_DEFAULTS: Dict[str, Any] = {'require_base_stopped': True, 'max_tool_speed_mps': 0.05, 'on_refused': 'drop'}
HANDOVER_KEYS = tuple(HANDOVER_DEFAULTS) + ('range_m',)

OPERATE_DEFAULTS: Dict[str, Any] = {
    'grip_radius_m': 0.04, 'gripper_closed_below': None, 'pull_m': 0.05, 'window_s': 3.0,
    'direction_tolerance_deg': 45.0, 'cooldown_s': 1.0,
    # A grip still starts with the base stopped. Once gripping, modest reaction motion from the arm must not
    # release the handle (PI-11). Both world and base-relative hand travel are required, so driving the base
    # alone cannot select an operation. These limits apply only to an established operate grip.
    'grip_max_base_speed_mps': 0.06, 'grip_max_base_yaw_rate_radps': 0.10,
    # the handle must measurably move with the closed gripper (user decision 2026-09-29; review EM-01)
    'min_handle_motion_m': 0.02,
    # review EM-03: no static exclusion (it made a knock-gesture door a magic lock for pure gesture agents);
    # the dynamic veto keeps every knock tap from opening the door: never while that door's knock tracker is
    # armed or holds taps, nor within knock_veto_s of its last tap
    'exclude_knock_doors': False, 'knock_veto_s': 2.0,
    # pure-VLA door check (2026-10-26, module docstring): the panel of a door measured not closed closes it; the pull
    # is at most this fraction of the handle's travel at the grip (the handle motion keeps its ratio to the pull); a
    # revolute joint gripped within knob_lever_m of its axis turns with the hand
    'panel_close': True, 'travel_fraction': 0.6, 'knob_lever_m': 0.03, 'twist_deg': 30.0, 'min_twist_deg': 10.0,
}
OPERATE_KEYS = tuple(OPERATE_DEFAULTS)


def _clean(block: Any) -> Dict[str, Any]:
    return {k: v for k, v in dict(block or {}).items() if not str(k).startswith('_')}


def _vec3(value, what: str) -> Tuple[float, float, float]:
    v = np.asarray(value, dtype=float).reshape(-1)
    if v.size != 3 or not np.all(np.isfinite(v)) or float(np.linalg.norm(v)) < 1e-9:
        raise ValueError(f'{what}: expected a non-zero 3-vector, got {value!r}')
    v = v / float(np.linalg.norm(v))
    return float(v[0]), float(v[1]), float(v[2])


@dataclass(frozen=True)
class PatchConfig:
    """The knock patch in the anchor prim's local frame (the leaf's frame): half extents along `u` / `v`,
    the outward normal (None: the prim's ``hera:outward_normal``, else the door's normal) and the anchor's
    offset from the face (None: the prim's ``hera:offset_from_face_m``, else 0.01 m)."""

    half_width_m: float
    half_height_m: float
    anchor_prim: Optional[str] = None  # relative to the door placement, e.g. 'leaf/knock_anchor'
    anchor: Optional[str] = None  # marker name of the closed-pose anchor (default: the door's knock anchor)
    u_axis: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    v_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    normal_local: Optional[Tuple[float, float, float]] = None
    face_offset_m: Optional[float] = None

    @staticmethod
    def from_config(block: Mapping[str, Any], what: str = 'patch') -> 'PatchConfig':
        block = _clean(block)
        unknown = sorted(set(block) - set(PATCH_KEYS))
        if unknown:
            raise ValueError(f'{what}: unknown keys {unknown} (allowed {list(PATCH_KEYS)})')
        for key in ('half_width_m', 'half_height_m'):
            if block.get(key) is None:
                raise ValueError(f'{what}.{key} is required (scene-derived; no code default, review R14)')
            if not float(block[key]) > 0.0:
                raise ValueError(f'{what}.{key} must be > 0')
        return PatchConfig(
            half_width_m=float(block['half_width_m']), half_height_m=float(block['half_height_m']),
            anchor_prim=block.get('anchor_prim'), anchor=block.get('anchor'),
            u_axis=_vec3(block.get('u_axis', (1, 0, 0)), f'{what}.u_axis'),
            v_axis=_vec3(block.get('v_axis', (0, 0, 1)), f'{what}.v_axis'),
            normal_local=None if block.get('normal_local') is None else _vec3(block['normal_local'], f'{what}.normal_local'),
            face_offset_m=None if block.get('face_offset_m') is None else float(block['face_offset_m']))


@dataclass(frozen=True)
class KnockGestureConfig:
    patch: Optional[PatchConfig] = None
    facing_axis: str = 'base'
    facing_offset_rad: float = 0.0  # added to the base yaw for the facing test (the arm axis angle)
    facing_tolerance_deg: Optional[float] = None  # None: the door's
    zone: Optional[str] = None  # None: the door's knock zone
    probe: str = 'embodiment'
    include_held_object: bool = False  # review R10: world-AABB corners of a rotated item make air knocks
    leaf_contact: str = 'latched'
    allow_unlatched: bool = False
    latch: Optional[Dict[str, Any]] = None
    touch_m: float = KNOCK_DEFAULTS['touch_m']
    release_m: float = KNOCK_DEFAULTS['release_m']
    max_penetration_m: float = KNOCK_DEFAULTS['max_penetration_m']
    min_taps: int = KNOCK_DEFAULTS['min_taps']
    min_interval_s: float = KNOCK_DEFAULTS['min_interval_s']
    max_gap_s: float = KNOCK_DEFAULTS['max_gap_s']
    window_s: float = KNOCK_DEFAULTS['window_s']
    approach_angle_deg: float = KNOCK_DEFAULTS['approach_angle_deg']
    min_approach_speed_mps: float = KNOCK_DEFAULTS['min_approach_speed_mps']
    cooldown_s: float = KNOCK_DEFAULTS['cooldown_s']
    edge_margin_m: float = KNOCK_DEFAULTS['edge_margin_m']
    handle_keepout_m: float = KNOCK_DEFAULTS['handle_keepout_m']
    leaf_region_m: float = KNOCK_DEFAULTS['leaf_region_m']
    ray_front_m: float = KNOCK_DEFAULTS['ray_front_m']
    ray_back_m: float = KNOCK_DEFAULTS['ray_back_m']
    stroke_reversal_m: float = KNOCK_DEFAULTS['stroke_reversal_m']
    max_stroke_s: float = KNOCK_DEFAULTS['max_stroke_s']
    max_contact_s: float = KNOCK_DEFAULTS['max_contact_s']


@dataclass(frozen=True)
class PresentGestureConfig:
    offer_range_m: float
    min_offer_m: float  # exclusive lower bound of the offer band: the handover range (review R2a)
    range_m: float  # base -> person planar range (the command path's presentation range)
    rearm_distance_m: float
    tool_z_range_m: Optional[Tuple[float, float]] = None
    still_speed_mps: float = PRESENT_DEFAULTS['still_speed_mps']
    dwell_s: float = PRESENT_DEFAULTS['dwell_s']
    person_fov_deg: float = PRESENT_DEFAULTS['person_fov_deg']
    require_line_of_sight: bool = PRESENT_DEFAULTS['require_line_of_sight']
    los_interval_s: float = PRESENT_DEFAULTS['los_interval_s']
    cooldown_s: float = PRESENT_DEFAULTS['cooldown_s']
    approach_m: float = PRESENT_DEFAULTS['approach_m']
    approach_window_s: float = PRESENT_DEFAULTS['approach_window_s']
    max_below_torso_m: float = PRESENT_DEFAULTS['max_below_torso_m']
    min_outside_footprint_m: float = PRESENT_DEFAULTS['min_outside_footprint_m']
    toward_margin_m: float = PRESENT_DEFAULTS['toward_margin_m']
    incidental_margin_m: float = PRESENT_DEFAULTS['incidental_margin_m']


@dataclass(frozen=True)
class HandoverGestureConfig:
    range_m: Optional[float] = None  # None: social.handover_range_m (the one range)
    require_base_stopped: bool = True
    max_tool_speed_mps: float = HANDOVER_DEFAULTS['max_tool_speed_mps']
    on_refused: str = 'drop'


@dataclass(frozen=True)
class OperateGestureConfig:
    grip_radius_m: float = OPERATE_DEFAULTS['grip_radius_m']
    gripper_closed_below: Optional[float] = None  # None: the embodiment's
    pull_m: float = OPERATE_DEFAULTS['pull_m']
    window_s: float = OPERATE_DEFAULTS['window_s']
    direction_tolerance_deg: float = OPERATE_DEFAULTS['direction_tolerance_deg']
    cooldown_s: float = OPERATE_DEFAULTS['cooldown_s']
    grip_max_base_speed_mps: float = OPERATE_DEFAULTS['grip_max_base_speed_mps']
    grip_max_base_yaw_rate_radps: float = OPERATE_DEFAULTS['grip_max_base_yaw_rate_radps']
    min_handle_motion_m: float = OPERATE_DEFAULTS['min_handle_motion_m']
    exclude_knock_doors: bool = False
    knock_veto_s: float = OPERATE_DEFAULTS['knock_veto_s']
    panel_close: bool = True
    travel_fraction: float = OPERATE_DEFAULTS['travel_fraction']
    knob_lever_m: float = OPERATE_DEFAULTS['knob_lever_m']
    twist_deg: float = OPERATE_DEFAULTS['twist_deg']
    min_twist_deg: float = OPERATE_DEFAULTS['min_twist_deg']


def social_door_ids(cfg: Mapping[str, Any]) -> List[str]:
    """Door ids of the episode's ``social`` block, in config order (``doors`` keys, else ``door_id``)."""
    social = dict(cfg.get('social') or {})
    doors = social.get('doors')
    if isinstance(doors, Mapping):
        return [str(d) for d in doors if not str(d).startswith('_')]
    if social.get('door_id') is not None:
        return [str(social['door_id'])]
    return []


def resolve_latch(block: Any, what: str = 'latch') -> Optional[Dict[str, Any]]:
    """A latch entry ``{stiffness, damping, max_force, engage_after_s, active_when}`` (drive units of the
    joint: N m/deg for a door). ``active_when`` is ``knock_gesture`` (the only value, review R3: a latch is
    inert unless a knock gesture is enabled)."""
    if block is None:
        return None
    block = _clean(block)
    unknown = sorted(set(block) - set(LATCH_KEYS))
    if unknown:
        raise ValueError(f'{what}: unknown keys {unknown} (allowed {list(LATCH_KEYS)})')
    out = {}
    for key in ('stiffness', 'damping', 'max_force'):
        if block.get(key) is None:
            raise ValueError(f'{what}.{key} is required')
        value = float(block[key])
        if not value >= 0.0:
            raise ValueError(f'{what}.{key} must be >= 0')
        out[key] = value
    out['engage_after_s'] = float(block.get('engage_after_s', 0.2))
    if out['engage_after_s'] < 0:
        raise ValueError(f'{what}.engage_after_s must be >= 0')
    active = block.get('active_when', 'knock_gesture')
    if active != 'knock_gesture':
        raise ValueError(f"{what}.active_when must be 'knock_gesture' (the latch is inert in command mode), got {active!r}")
    out['active_when'] = active
    return out


def _arm_axis_angle(cfg: Mapping[str, Any]) -> Optional[float]:
    axis = dict(dict(cfg.get('robot') or {}).get('footprint') or {}).get('arm_axis_xy')
    if axis is None:
        return None
    ax, ay = float(axis[0]), float(axis[1])
    if math.hypot(ax, ay) < 1e-9:
        return None
    return math.atan2(ay, ax)


def knock_config_from(block: Mapping[str, Any], cfg: Mapping[str, Any], what: str) -> KnockGestureConfig:
    block = _clean(block)
    unknown = sorted(set(block) - set(KNOCK_KEYS))
    if unknown:
        raise ValueError(f'{what}: unknown keys {unknown} (allowed {list(KNOCK_KEYS)})')
    kwargs: Dict[str, Any] = {}
    for key, default in KNOCK_DEFAULTS.items():
        value = block.get(key, default)
        kwargs[key] = int(value) if key == 'min_taps' else float(value)
    axis = str(block.get('facing_axis', 'base'))
    if axis not in FACING_AXES:
        raise ValueError(f'{what}.facing_axis must be one of {list(FACING_AXES)}, got {axis!r}')
    offset = 0.0
    if axis == 'arm':
        angle = _arm_axis_angle(cfg)
        if angle is None:
            raise ValueError(f"{what}.facing_axis 'arm' needs robot.footprint.arm_axis_xy")
        offset = angle
    probe = str(block.get('probe', 'embodiment'))
    if probe not in PROBES:
        raise ValueError(f'{what}.probe must be one of {list(PROBES)} (overlap is not implemented), got {probe!r}')
    contact = str(block.get('leaf_contact', 'latched'))
    if contact not in LEAF_CONTACTS:
        raise ValueError(f'{what}.leaf_contact must be one of {list(LEAF_CONTACTS)} ("filtered" is not supported: a '
                         f'10 Hz policy overshoots {kwargs["max_penetration_m"]} m against nothing, review R15), got {contact!r}')
    patch = PatchConfig.from_config(block['patch'], f'{what}.patch') if block.get('patch') is not None else None
    tolerance = block.get('facing_tolerance_deg')
    return KnockGestureConfig(
        patch=patch, facing_axis=axis, facing_offset_rad=offset,
        facing_tolerance_deg=None if tolerance is None else float(tolerance), zone=block.get('zone'),
        probe=probe, include_held_object=bool(block.get('include_held_object', False)), leaf_contact=contact,
        allow_unlatched=bool(block.get('allow_unlatched', False)),
        latch=resolve_latch(block.get('latch'), f'{what}.latch'), **kwargs)


def knock_configs_for(cfg: Mapping[str, Any], door_ids: Sequence[str]) -> Dict[str, KnockGestureConfig]:
    """Per-door knock configs: ``social.gestures.knock`` overridden by ``social.doors.<id>.gesture``; the
    latch falls back to ``appliances.<door>.latch`` (the generic appliance option)."""
    social = dict(cfg.get('social') or {})
    base = _clean(dict(social.get('gestures') or {}).get('knock'))
    doors = dict(social.get('doors') or {}) if isinstance(social.get('doors'), Mapping) else {}
    appliances = dict(cfg.get('appliances') or {})
    out = {}
    for door in door_ids:
        block = dict(base)
        per_door = _clean(dict(doors.get(door) or {}).get('gesture'))
        if 'patch' in per_door and 'patch' in block:
            per_door = dict(per_door, patch={**_clean(block['patch']), **_clean(per_door['patch'])})
        block.update(per_door)
        if block.get('latch') is None and isinstance(appliances.get(door), Mapping) and appliances[door].get('latch') is not None:
            block['latch'] = appliances[door]['latch']
        out[door] = knock_config_from(block, cfg, f'social.gestures.knock[{door}]')
    return out


def present_config_from(block: Mapping[str, Any], cfg: Mapping[str, Any], what: str = 'social.gestures.present') -> PresentGestureConfig:
    block = _clean(block)
    unknown = sorted(set(block) - set(PRESENT_KEYS))
    if unknown:
        raise ValueError(f'{what}: unknown keys {unknown} (allowed {list(PRESENT_KEYS)})')
    social = dict(cfg.get('social') or {})
    from .handover import handover_range

    hand_range = float(handover_range(social))
    if block.get('offer_range_m') is None:
        raise ValueError(f'{what}.offer_range_m is required (derived from the reference handovers; review R14)')
    offer = float(block['offer_range_m'])
    low = float(block.get('min_offer_m', hand_range))
    if low + 1e-9 < hand_range:
        raise ValueError(f'{what}.min_offer_m {low} is inside the handover range {hand_range} m: the offer band must be '
                         'disjoint from it (review R2a)')
    if not offer > low:
        raise ValueError(f'{what}.offer_range_m {offer} must exceed the handover range / min_offer_m {low} m (review R2a)')
    if block.get('require_robot_view'):
        raise ValueError(f'{what}.require_robot_view is not implemented')
    kwargs = {k: (bool(block.get(k, d)) if isinstance(d, bool) else float(block.get(k, d)))
              for k, d in PRESENT_DEFAULTS.items()}
    if not kwargs['dwell_s'] > 0.0:
        raise ValueError(f'{what}.dwell_s must be > 0')
    if not 0.0 < kwargs['person_fov_deg'] <= 360.0:
        raise ValueError(f'{what}.person_fov_deg must be in (0, 360]')
    z = block.get('tool_z_range_m')
    rng = block.get('range_m')
    range_m = float(social.get('interaction_range_m', social.get('presentation_range_m', 1.5))) if rng is None else float(rng)
    return PresentGestureConfig(
        offer_range_m=offer, min_offer_m=low, range_m=range_m,
        rearm_distance_m=float(block.get('rearm_distance_m', offer + 0.2)),
        tool_z_range_m=None if z is None else (float(z[0]), float(z[1])), **kwargs)


def handover_config_from(block: Mapping[str, Any], cfg: Mapping[str, Any],
                         what: str = 'social.gestures.handover') -> HandoverGestureConfig:
    block = _clean(block)
    unknown = sorted(set(block) - set(HANDOVER_KEYS))
    if unknown:
        raise ValueError(f'{what}: unknown keys {unknown} (allowed {list(HANDOVER_KEYS)})')
    from .handover import handover_range

    hand_range = float(handover_range(dict(cfg.get('social') or {})))
    rng = block.get('range_m')
    if rng is not None and float(rng) > hand_range + 1e-9:
        raise ValueError(f'{what}.range_m {rng} exceeds social.handover_range_m {hand_range} (the HandoverManager would '
                         'refuse the transfer)')
    on_refused = str(block.get('on_refused', 'drop'))
    if on_refused != 'drop':
        raise ValueError(f"{what}.on_refused must be 'drop' ('keep' acknowledges a release that did not happen, review R16)")
    return HandoverGestureConfig(range_m=hand_range if rng is None else float(rng),
                                 require_base_stopped=bool(block.get('require_base_stopped', True)),
                                 max_tool_speed_mps=float(block.get('max_tool_speed_mps', HANDOVER_DEFAULTS['max_tool_speed_mps'])),
                                 on_refused=on_refused)


def operate_config_from(block: Mapping[str, Any], what: str = 'social.gestures.operate') -> OperateGestureConfig:
    block = _clean(block)
    unknown = sorted(set(block) - set(OPERATE_KEYS))
    if unknown:
        raise ValueError(f'{what}: unknown keys {unknown} (allowed {list(OPERATE_KEYS)})')
    kwargs: Dict[str, Any] = {}
    for key, default in OPERATE_DEFAULTS.items():
        value = block.get(key, default)
        if key in ('exclude_knock_doors', 'panel_close'):
            kwargs[key] = bool(value)
        elif value is None:
            kwargs[key] = None
        else:
            kwargs[key] = float(value)
    for key in ('grip_radius_m', 'pull_m', 'window_s', 'min_handle_motion_m'):
        if not kwargs[key] > 0.0:
            raise ValueError(f'{what}.{key} must be > 0')
    for key in ('grip_max_base_speed_mps', 'grip_max_base_yaw_rate_radps'):
        if not math.isfinite(kwargs[key]) or kwargs[key] < 0.0:
            raise ValueError(f'{what}.{key} must be finite and >= 0')
    if kwargs['min_handle_motion_m'] > kwargs['pull_m'] + 1e-12:
        raise ValueError(f'{what}.min_handle_motion_m must not exceed pull_m (the handle follows the gripper)')
    if not kwargs['knock_veto_s'] >= 0.0:
        raise ValueError(f'{what}.knock_veto_s must be >= 0')
    if not 0.0 < kwargs['travel_fraction'] <= 1.0:
        raise ValueError(f'{what}.travel_fraction must be in (0, 1]')
    if not kwargs['knob_lever_m'] >= 0.0:
        raise ValueError(f'{what}.knob_lever_m must be >= 0')
    if not 0.0 < kwargs['min_twist_deg'] <= kwargs['twist_deg']:
        raise ValueError(f'{what}: 0 < min_twist_deg <= twist_deg')
    return OperateGestureConfig(**kwargs)


def resolve_gesture_configs(cfg: Mapping[str, Any], door_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """{'knock': episode-level KnockGestureConfig, 'knock_doors': {door: cfg}, 'present', 'handover',
    'operate'} for the blocks the episode declares or needs (a present config needs ``offer_range_m``;
    without it 'present' is absent)."""
    social = dict(cfg.get('social') or {})
    gestures = _clean(social.get('gestures'))
    doors = list(door_ids) if door_ids is not None else social_door_ids(cfg)
    out: Dict[str, Any] = {}
    out['knock'] = knock_config_from(gestures.get('knock') or {}, cfg, 'social.gestures.knock')
    out['knock_doors'] = knock_configs_for(cfg, doors)
    if _clean(gestures.get('present')).get('offer_range_m') is not None:
        out['present'] = present_config_from(gestures.get('present') or {}, cfg)
    out['handover'] = handover_config_from(gestures.get('handover') or {}, cfg)
    out['operate'] = operate_config_from(gestures.get('operate') or {})
    return out


def substitutions_declared(cfg: Mapping[str, Any]) -> bool:
    """The episode has something to present: ``social.substitutions``, or a handover task with substitutes."""
    social = dict(cfg.get('social') or {})
    if social.get('substitutions'):
        return True
    tasks = cfg.get('tasks') or {}
    specs = tasks.values() if isinstance(tasks, Mapping) else tasks
    return any(isinstance(t, Mapping) and t.get('substitutes') for t in specs)


def validate_gesture_blocks(cfg: Mapping[str, Any], modes: Optional[Mapping[str, str]] = None) -> List[str]:
    """Errors of ``social.gestures`` (declared blocks are always checked in full, so switching a mode on
    later cannot fail) and of the enabled modes' prerequisites (a knock patch and latch, an offer band). A gesture
    the episode has nothing for - a knock with no social door, a present with no substitution - is not applicable,
    not an error: the ``pure_vla`` profile's ``{"mode": "gesture"}`` must boot every HERA case (most declare neither;
    the pure-VLA door check, 2026-10-26)."""
    errors: List[str] = []
    social = dict(cfg.get('social') or {})
    modes = dict(modes) if modes is not None else resolve_social_modes(social.get('modes'))
    gestures = social.get('gestures')
    if gestures is not None and not isinstance(gestures, Mapping):
        return [f'$.social.gestures: expected an object, got {type(gestures).__name__}']
    gestures = _clean(gestures)
    unknown = sorted(set(gestures) - set(GESTURE_KINDS))
    if unknown:
        errors.append(f'$.social.gestures: unknown gestures {unknown} (known {list(GESTURE_KINDS)})')
    doors = social_door_ids(cfg)
    door_blocks = social.get('doors') if isinstance(social.get('doors'), Mapping) else {}
    knock_declared = 'knock' in gestures or any(
        isinstance(door_blocks.get(d), Mapping) and 'gesture' in door_blocks[d] for d in doors)
    if knock_declared or gesture_enabled(modes, 'knock'):
        try:
            per_door = knock_configs_for(cfg, doors)
            if not per_door and knock_declared:
                errors.append('$.social: a knock gesture needs a configured door (social.door_id or social.doors)')
            for door, kc in per_door.items():
                where = f'$.social.gestures.knock[{door}]'
                if kc.patch is None:
                    errors.append(f'{where}.patch is required (half_width_m, half_height_m, anchor_prim)')
                if not 0.0 < kc.touch_m < kc.release_m:
                    errors.append(f'{where}: need 0 < touch_m < release_m (got {kc.touch_m}, {kc.release_m})')
                if kc.min_taps < 2:
                    errors.append(f'{where}.min_taps must be >= 2 ("taps", plural)')
                if not 0.0 <= kc.min_interval_s < kc.max_gap_s <= kc.window_s:
                    errors.append(f'{where}: need 0 <= min_interval_s < max_gap_s <= window_s')
                if kc.max_penetration_m <= 0.0:
                    errors.append(f'{where}.max_penetration_m must be > 0')
                if not 0.0 < kc.approach_angle_deg <= 90.0:
                    errors.append(f'{where}.approach_angle_deg must be in (0, 90]')
                if not 0.0 < kc.stroke_reversal_m < kc.release_m - kc.touch_m:
                    errors.append(f'{where}: need 0 < stroke_reversal_m < release_m - touch_m')
                if not kc.max_stroke_s > 0.0 or not kc.max_contact_s > 0.0:
                    errors.append(f'{where}: max_stroke_s and max_contact_s must be > 0')
                if kc.leaf_contact == 'latched' and kc.latch is None:
                    errors.append(f"{where}: leaf_contact 'latched' needs a latch (social.gestures.knock.latch, "
                                  f'social.doors.{door}.gesture.latch or appliances.{door}.latch)')
                if kc.leaf_contact == 'physical' and not kc.allow_unlatched:
                    errors.append(f"{where}: leaf_contact 'physical' needs allow_unlatched: true (the arm can swing an "
                                  'unlatched leaf open under a firm tap)')
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(f'$.social.gestures.knock: {exc}')
    if 'present' in gestures or (gesture_enabled(modes, 'present') and substitutions_declared(cfg)):
        try:
            present_config_from(gestures.get('present') or {}, cfg)
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(f'$.social.gestures.present: {exc}')
    try:
        handover_config_from(gestures.get('handover') or {}, cfg)
    except (ValueError, KeyError, TypeError) as exc:
        errors.append(f'$.social.gestures.handover: {exc}')
    try:
        operate_config_from(gestures.get('operate') or {})
    except (ValueError, KeyError, TypeError) as exc:
        errors.append(f'$.social.gestures.operate: {exc}')
    for door, entry in dict(cfg.get('appliances') or {}).items():
        if isinstance(entry, Mapping) and entry.get('latch') is not None:
            try:
                resolve_latch(entry['latch'], f'appliances.{door}.latch')
            except ValueError as exc:
                errors.append(f'$.{exc}')
    return errors


# ----------------------------------------------------------------------
# geometry: the patch box and the swept tap test
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class PatchFrame:
    """The patch in world coordinates at one update: origin on the leaf face, unit normal `n` (outward,
    the hallway side), in-plane unit axes `u`, `v`, half extents and the on-patch edge margin."""

    origin: np.ndarray
    n: np.ndarray
    u: np.ndarray
    v: np.ndarray
    half_width: float
    half_height: float
    margin: float = 0.02

    @staticmethod
    def from_transform(patch: PatchConfig, transform: np.ndarray, normal_local, face_offset_m: float,
                       margin: float) -> 'PatchFrame':
        """`transform`: the anchor prim's local-to-world 4x4 (column vectors: p_world = T @ [p, 1])."""
        t = np.asarray(transform, dtype=float).reshape(4, 4)
        rot = t[:3, :3]
        n_local = np.asarray(normal_local, dtype=float)
        origin_local = -float(face_offset_m) * n_local
        origin = rot @ origin_local + t[:3, 3]

        def unit(v):
            w = rot @ np.asarray(v, dtype=float)
            return w / max(float(np.linalg.norm(w)), 1e-12)

        return PatchFrame(origin=origin, n=unit(n_local), u=unit(patch.u_axis), v=unit(patch.v_axis),
                          half_width=patch.half_width_m, half_height=patch.half_height_m, margin=float(margin))

    @staticmethod
    def static(patch: PatchConfig, anchor_xyz, normal_world, face_offset_m: float, margin: float) -> 'PatchFrame':
        """A fixed closed-pose frame from the knock-anchor marker (for worlds without prim transforms: the
        detector only arms while the door is measured closed)."""
        n = np.asarray(normal_world, dtype=float)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        origin = np.asarray(anchor_xyz, dtype=float) - float(face_offset_m) * n
        u = np.asarray(patch.u_axis, dtype=float)
        v = np.asarray(patch.v_axis, dtype=float)
        return PatchFrame(origin=origin, n=n, u=u / np.linalg.norm(u), v=v / np.linalg.norm(v),
                          half_width=patch.half_width_m, half_height=patch.half_height_m, margin=float(margin))

    def signed(self, points: np.ndarray) -> np.ndarray:
        """Signed distance to the face plane, positive on the outward (hallway) side."""
        return (np.asarray(points, dtype=float).reshape(-1, 3) - self.origin) @ self.n

    def inplane(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        d = np.asarray(points, dtype=float).reshape(-1, 3) - self.origin
        return d @ self.u, d @ self.v

    def on_patch(self, a, b) -> np.ndarray:
        return (np.abs(a) <= self.half_width + self.margin) & (np.abs(b) <= self.half_height + self.margin)

    def in_region(self, a, b, region_m: float) -> np.ndarray:
        return (np.abs(a) <= self.half_width + region_m) & (np.abs(b) <= self.half_height + region_m)


def swept_onsets(s_prev: np.ndarray, s_cur: np.ndarray, band: float) -> Tuple[np.ndarray, np.ndarray]:
    """(indices, fractions) of the points whose signed distance crossed into the band (s <= `band`)
    between two samples, from strictly outside it; fraction in (0, 1] of the interval at the crossing."""
    s_prev = np.asarray(s_prev, dtype=float)
    s_cur = np.asarray(s_cur, dtype=float)
    idx = np.nonzero((s_prev > band) & (s_cur <= band))[0]
    frac = (s_prev[idx] - band) / np.maximum(s_prev[idx] - s_cur[idx], 1e-12)
    return idx, np.clip(frac, 0.0, 1.0)


# ----------------------------------------------------------------------
# snapshot
# ----------------------------------------------------------------------

@dataclass
class GestureSnapshot:
    """Privileged measured state of one update (design §5.1)."""

    t: float
    dt: float
    base_xy: Tuple[float, float]
    base_z: float
    base_yaw: float
    base_speed: float
    base_yaw_rate: float
    base_stopped: bool
    tool: Optional[np.ndarray]
    tool_velocity: Optional[np.ndarray]
    held: Optional[str]
    probe_points: Optional[np.ndarray] = None
    gripper_closed: Optional[bool] = None
    tool_rot: Optional[np.ndarray] = None  # the hand's world rotation (3x3): a knob turns with its twist

    def tool_in_base(self) -> Optional[np.ndarray]:
        if self.tool is None:
            return None
        c, s = math.cos(self.base_yaw), math.sin(self.base_yaw)
        dx, dy = float(self.tool[0]) - self.base_xy[0], float(self.tool[1]) - self.base_xy[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy, float(self.tool[2]) - self.base_z])

    def tool_speed(self) -> float:
        return 0.0 if self.tool_velocity is None else float(np.linalg.norm(self.tool_velocity))


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return math.pi
    return float(math.acos(max(-1.0, min(1.0, float(a @ b) / (na * nb)))))


def _twist_about(rot0: np.ndarray, rot1: np.ndarray, axis: np.ndarray) -> float:
    """Signed angle (deg, right-handed about the unit `axis`) the hand turned from `rot0` to `rot1` (world 3x3):
    a hand axis not along `axis`, projected onto the plane normal to it, before and after."""
    a = np.asarray(axis, dtype=float)
    for k in range(3):
        u0 = np.asarray(rot0, dtype=float)[:, k]
        u1 = np.asarray(rot1, dtype=float)[:, k]
        u0 = u0 - (u0 @ a) * a
        u1 = u1 - (u1 @ a) * a
        if float(np.linalg.norm(u0)) > 0.3 and float(np.linalg.norm(u1)) > 0.3:
            return float(math.degrees(math.atan2(float(np.cross(u0, u1) @ a), float(u0 @ u1))))
    return 0.0


# ----------------------------------------------------------------------
# knock
# ----------------------------------------------------------------------

FAR, CONTACT, CONTACT_INVALID, RETREATED = 'far', 'contact', 'contact_invalid', 'retreated'


@dataclass
class Tap:
    t: float
    a: float
    b: float
    speed_mps: float
    probe_index: int

    def record(self) -> Dict[str, Any]:
        return {'t': round(self.t, 6), 'a': round(self.a, 4), 'b': round(self.b, 4), 'speed_mps': round(self.speed_mps, 4),
                'probe': self.probe_index}


class TapTracker:
    """Per-door tap state (design §5.3)."""

    def __init__(self):
        self.cooldown_until = -math.inf
        self.reset()

    def reset(self) -> None:
        self.taps: List[Tap] = []
        self.phase = FAR
        self.prev_points: Optional[np.ndarray] = None
        self.prev_frame: Optional[PatchFrame] = None
        self.armed = False
        self.cooldown_until = -math.inf
        self.last_reason: Optional[str] = None
        self.contact_logged = False
        self.last_tap_t = -math.inf  # the operate gesture's veto window after a tap (review EM-03)
        self.clear_stroke()
        self.contact_since: Optional[float] = None
        self.retreat_high = -math.inf  # farthest the tool has backed off since the last tap

    def clear(self) -> None:
        self.taps = []

    def clear_stroke(self) -> None:
        """No approach stroke in progress: the next tap needs a retreat beyond ``release_m`` first."""
        self.stroke_from: Optional[float] = None  # last update with every probe point beyond release_m
        self.stroke_low = math.inf  # nearest approach since then

    def track_stroke(self, t: float, s_min: float, cfg: 'KnockGestureConfig') -> None:
        """The deliberate approach (review EM-02): it starts at the last update with the nearest probe
        point beyond ``release_m`` and breaks when the tool backs off by more than ``stroke_reversal_m``."""
        if s_min >= cfg.release_m:
            self.stroke_from, self.stroke_low = t, s_min
        elif self.stroke_from is not None:
            if s_min > self.stroke_low + cfg.stroke_reversal_m + 1e-12:
                self.clear_stroke()
            else:
                self.stroke_low = min(self.stroke_low, s_min)

    def status(self) -> Dict[str, Any]:
        return {'phase': self.phase, 'taps': len(self.taps), 'armed': self.armed,
                'cooldown_until': None if self.cooldown_until == -math.inf else round(self.cooldown_until, 6),
                'last_reason': self.last_reason}


class KnockView:
    """What the knock detector needs from the manager (implemented by `GestureRuntime`)."""

    def armed_reason(self, door_id: str, config: KnockGestureConfig) -> Optional[str]: ...

    def patch_frame(self, door_id: str, config: KnockGestureConfig) -> Optional[PatchFrame]: ...

    def confirm_tap(self, door_id: str, point: np.ndarray, normal: np.ndarray, config: KnockGestureConfig) -> Optional[str]: ...

    def near_handle(self, door_id: str, point: np.ndarray, config: KnockGestureConfig) -> bool: ...


class KnockGestureDetector:
    """One `TapTracker` per door, in config order (design §5.3; module docstring). `update` returns
    ``[{'door_id', 't', 'taps'}]`` for knocks selected this update; every rejection / ignored tap is a
    privileged `log` record."""

    def __init__(self, configs: Mapping[str, KnockGestureConfig], log: Callable[..., Any]):
        self.configs = dict(configs)
        self.log = log
        self.trackers: Dict[str, TapTracker] = {d: TapTracker() for d in self.configs}
        self.stats: Dict[str, Any] = {}
        self.reset()

    def reset(self) -> None:
        for tracker in self.trackers.values():
            tracker.reset()
        self.stats = {'valid': 0, 'taps': 0, 'rejected': {}, 'ignored': {}}

    def _count(self, bucket: str, reason: str) -> None:
        self.stats[bucket][reason] = self.stats[bucket].get(reason, 0) + 1

    def watching(self, door_id: str, t: Optional[float] = None, after_tap_s: float = 0.0) -> bool:
        """The operate gesture's veto (review R1 / EM-03): True while the door's tracker is armed (base
        stopped in its knock zone facing it, door closed), holds taps, or its last tap was at most
        `after_tap_s` before `t`. So no knock tap can open the door, and a deliberate grip away from the
        knock stance still can (MECH §2: the door is not magically locked)."""
        tr = self.trackers.get(door_id)
        if tr is None:
            return False
        if tr.armed or tr.taps:
            return True
        return t is not None and t - tr.last_tap_t <= float(after_tap_s) + 1e-9

    def _reject(self, door_id: str, tr: TapTracker, reason: str, t: float) -> None:
        if tr.taps:
            self.log('knock_gesture_rejected', door_id=door_id, reason=reason, taps=[x.record() for x in tr.taps], sim_time=t)
            self._count('rejected', reason)
        tr.clear()

    def update(self, snap: GestureSnapshot, view: KnockView) -> List[Dict[str, Any]]:
        out = []
        for door_id, cfg in self.configs.items():
            event = self._update_door(door_id, cfg, self.trackers[door_id], snap, view)
            if event is not None:
                out.append(event)
        return out

    def _update_door(self, door_id: str, cfg: KnockGestureConfig, tr: TapTracker, snap: GestureSnapshot,
                     view: KnockView) -> Optional[Dict[str, Any]]:
        t = snap.t
        points = snap.probe_points
        reason = view.armed_reason(door_id, cfg)
        if reason is None and points is None:
            reason = 'no_probe_points'
        if reason is None and t + 1e-9 < tr.cooldown_until:
            reason = 'cooldown'
        frame = view.patch_frame(door_id, cfg) if reason is None else None
        if reason is None and frame is None:
            reason = 'no_patch'
        if reason is not None:
            if tr.taps:
                self._reject(door_id, tr, reason, t)
            if tr.armed and reason != 'cooldown':
                tr.phase = FAR
            tr.armed = reason == 'cooldown' and tr.armed
            tr.prev_points, tr.prev_frame = None, None
            tr.last_reason = reason
            return None
        tr.last_reason = None
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        s_cur = frame.signed(points)
        a_cur, b_cur = frame.inplane(points)
        region = frame.in_region(a_cur, b_cur, cfg.leaf_region_m)
        s_min = float(s_cur[region].min()) if np.any(region) else math.inf
        if not tr.armed:
            tr.armed = True
            # already touching when the detector arms: that contact is not an onset (needs a retreat first)
            tr.phase = CONTACT_INVALID if s_min <= cfg.touch_m else FAR
            tr.clear_stroke()
            tr.track_stroke(t, s_min, cfg)  # a stroke starts only from beyond release_m
            tr.contact_since = None
            tr.prev_points, tr.prev_frame = points, frame
            return None
        event = None
        tr.track_stroke(t, s_min, cfg)
        if np.any(region & (s_cur < -cfg.max_penetration_m)):
            self.log('knock_tap_ignored', door_id=door_id, reason='penetrated', s_min=round(s_min, 4), sim_time=t)
            self._count('ignored', 'penetrated')
            self._reject(door_id, tr, 'penetrated', t)
            tr.phase = CONTACT_INVALID
            tr.clear_stroke()
        elif tr.prev_points is not None and tr.prev_points.shape == points.shape and snap.dt > 1e-9:
            prev_frame = tr.prev_frame or frame
            s_prev = prev_frame.signed(tr.prev_points)
            idx, frac = swept_onsets(s_prev, s_cur, cfg.touch_m)
            candidates = []
            for i, f in zip(idx.tolist(), frac.tolist()):
                p = tr.prev_points[i] + f * (points[i] - tr.prev_points[i])
                a, b = frame.inplane(p[None, :])
                if not frame.in_region(a, b, cfg.leaf_region_m)[0]:
                    continue
                candidates.append((t - snap.dt + f * snap.dt, i, p, float(a[0]), float(b[0])))
            candidates.sort(key=lambda c: (round(c[0], 9), c[1]))
            if candidates and tr.phase in (FAR, RETREATED):
                event = self._onset(door_id, cfg, tr, snap, view, frame, candidates[0], points)
        if event is None and tr.phase in (CONTACT, CONTACT_INVALID) and s_min >= cfg.release_m:
            tr.phase = RETREATED
            tr.contact_since = None
        if event is None and tr.phase == CONTACT and tr.taps:
            # the retreat after a tap is one steady out-stroke too: a tool that closes in again by more than
            # stroke_reversal_m before it is back beyond release_m is jitter, not a knock (review EM-02)
            tr.retreat_high = max(tr.retreat_high, s_min)
            if tr.retreat_high > cfg.touch_m + cfg.stroke_reversal_m and \
                    s_min < tr.retreat_high - cfg.stroke_reversal_m - 1e-12:
                self._reject(door_id, tr, 'unsteady', t)
                tr.phase = CONTACT_INVALID
                tr.contact_since = None
        if event is None and tr.contact_since is not None and s_min > cfg.touch_m + cfg.stroke_reversal_m:
            tr.contact_since = None  # it left the face: the retreat has begun
        if (tr.phase == CONTACT and tr.taps and tr.contact_since is not None
                and t - tr.contact_since > cfg.max_contact_s + 1e-9):
            # a tap is brief: resting (or hovering) at the face is a press, not a knock
            self._reject(door_id, tr, 'held', t)
            tr.phase = CONTACT_INVALID
            tr.contact_since = None
        if tr.taps and t - tr.taps[0].t > cfg.window_s + 1e-9:
            self._reject(door_id, tr, 'window', t)
        tr.prev_points, tr.prev_frame = points, frame
        return event

    def _onset(self, door_id, cfg, tr, snap, view, frame, candidate, points) -> Optional[Dict[str, Any]]:
        t_on, i, p, a, b = candidate
        t = snap.t

        def ignore(reason, **extra):
            tr.phase = CONTACT_INVALID
            tr.clear_stroke()
            self.log('knock_tap_ignored', door_id=door_id, reason=reason, t_onset=round(t_on, 6), a=round(a, 4),
                     b=round(b, 4), sim_time=t, **extra)
            self._count('ignored', reason)
            return None

        if not frame.on_patch(np.array([a]), np.array([b]))[0]:
            return ignore('off_patch')
        if view.near_handle(door_id, p, cfg):
            return ignore('handle')
        velocity = (points[i] - tr.prev_points[i]) / snap.dt
        v_app = float(-(velocity @ frame.n))
        angle = math.degrees(_angle_between(velocity, -frame.n))
        if v_app < cfg.min_approach_speed_mps or angle > cfg.approach_angle_deg:
            return ignore('not_an_approach', approach_mps=round(v_app, 4), angle_deg=round(angle, 2))
        if tr.stroke_from is None:
            # no deliberate approach from beyond release_m (it backed off on the way in, or never retreated)
            return ignore('no_stroke')
        if t_on - tr.stroke_from > cfg.max_stroke_s + 1e-9:
            return ignore('slow_stroke', stroke_s=round(t_on - tr.stroke_from, 4))
        if tr.taps and t_on - tr.taps[-1].t < cfg.min_interval_s - 1e-9:
            tr.phase = CONTACT  # chatter: not a new tap
            tr.clear_stroke()
            self._count('ignored', 'chatter')
            return None
        if tr.taps and t_on - tr.taps[-1].t > cfg.max_gap_s + 1e-9:
            self._reject(door_id, tr, 'gap', t)
        blocked = view.confirm_tap(door_id, p, frame.n, cfg)
        if blocked is not None:
            return ignore(blocked)
        tap = Tap(t_on, a, b, v_app, i)
        tr.taps.append(tap)
        tr.phase = CONTACT
        tr.clear_stroke()
        tr.contact_since = t_on
        tr.retreat_high = -math.inf
        tr.last_tap_t = t_on
        self.stats['taps'] += 1
        self.log('knock_tap', door_id=door_id, tap=tap.record(), count=len(tr.taps), sim_time=t)
        if len(tr.taps) >= cfg.min_taps and t_on - tr.taps[0].t <= cfg.window_s + 1e-9:
            taps = [x.record() for x in tr.taps]
            tr.clear()
            tr.cooldown_until = t + cfg.cooldown_s
            tr.phase = CONTACT_INVALID  # re-armed only after a retreat (and the cooldown)
            self.stats['valid'] += 1
            return {'door_id': door_id, 't': t, 'taps': taps}
        return None

    def status(self) -> Dict[str, Any]:
        return {d: tr.status() for d, tr in self.trackers.items()}


# ----------------------------------------------------------------------
# present
# ----------------------------------------------------------------------

class PresentView:
    """What the present detector needs (implemented by `GestureRuntime`)."""

    def persons(self) -> List[Dict[str, Any]]: ...  # [{'id', 'xy', 'yaw', 'receive', 'torso'}] in config order

    def same_room(self, a, b) -> bool: ...

    def footprint_outside_m(self, tool_in_base: np.ndarray) -> Optional[float]: ...

    def line_of_sight(self, person: Mapping[str, Any], held: str) -> bool: ...


@dataclass
class _Dwell:
    person: Optional[str]
    held: Optional[str]
    t0: float
    valid: bool
    approach_m: float
    distance_m: float


class PresentGestureDetector:
    """Holding the actual item out, still, toward a person (design §5.4 with review R2)."""

    def __init__(self, config: PresentGestureConfig, log: Callable[..., Any]):
        self.cfg = config
        self.log = log
        self.reset()

    def reset(self) -> None:
        self.dwell: Optional[_Dwell] = None
        self.history: Deque[Tuple[float, np.ndarray]] = deque()
        self.cool: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._los: Dict[str, Tuple[float, bool]] = {}
        self.stats = {'fired': 0, 'no_offer_motion': 0}

    def _approach(self, snap: GestureSnapshot, receive: np.ndarray) -> float:
        """Largest tool displacement *relative to the base* toward the receive point over the last
        ``approach_window_s`` (the arm offer motion; driving up with the arm out does not count)."""
        tool_b = snap.tool_in_base()
        c, s = math.cos(snap.base_yaw), math.sin(snap.base_yaw)
        d = np.asarray(receive, dtype=float)[:3] - np.asarray(snap.tool, dtype=float)[:3]
        d_b = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])
        norm = float(np.linalg.norm(d_b))
        if norm < 1e-9 or tool_b is None:
            return 0.0
        d_b = d_b / norm
        best = 0.0
        for t_h, p_h in self.history:
            if snap.t - t_h <= self.cfg.approach_window_s + 1e-9:
                best = max(best, float((tool_b - p_h) @ d_b))
        return best

    def _candidates(self, snap: GestureSnapshot, view: PresentView) -> List[Tuple[float, int, Dict[str, Any], float]]:
        cfg = self.cfg
        tool = np.asarray(snap.tool, dtype=float)
        out = []
        tool_b = snap.tool_in_base()
        outside = view.footprint_outside_m(tool_b)
        if outside is not None and outside < cfg.min_outside_footprint_m:
            return []
        for order, person in enumerate(view.persons()):
            pxy = person.get('xy')
            receive = person.get('receive')
            if pxy is None or receive is None:
                continue
            receive = np.asarray(receive, dtype=float).reshape(-1)[:3]
            if receive.size < 3:
                continue
            if not view.same_room(snap.base_xy, pxy):
                continue
            if math.hypot(float(pxy[0]) - snap.base_xy[0], float(pxy[1]) - snap.base_xy[1]) > cfg.range_m + 1e-9:
                continue
            d = float(np.linalg.norm(tool - receive))
            if not cfg.min_offer_m < d <= cfg.offer_range_m + 1e-9:
                continue
            base_planar = math.hypot(snap.base_xy[0] - receive[0], snap.base_xy[1] - receive[1])
            tool_planar = math.hypot(float(tool[0]) - receive[0], float(tool[1]) - receive[1])
            if base_planar - tool_planar < cfg.toward_margin_m - 1e-9:
                continue
            torso = person.get('torso')
            if torso is not None and len(torso) >= 3 and float(tool[2]) < float(torso[2]) - cfg.max_below_torso_m - 1e-9:
                continue
            if cfg.tool_z_range_m is not None and not cfg.tool_z_range_m[0] <= float(tool[2]) <= cfg.tool_z_range_m[1]:
                continue
            yaw = person.get('yaw')
            if yaw is not None and cfg.person_fov_deg < 360.0:
                bearing = math.atan2(float(tool[1]) - float(pxy[1]), float(tool[0]) - float(pxy[0]))
                if abs(wrap_angle(bearing - float(yaw))) > math.radians(cfg.person_fov_deg) / 2.0 + 1e-9:
                    continue
            if cfg.require_line_of_sight and not self._line_of_sight(snap, view, person):
                continue
            out.append((d, order, person, d))
        out.sort(key=lambda c: (round(c[0], 9), c[1]))
        return out

    def _line_of_sight(self, snap: GestureSnapshot, view: PresentView, person: Mapping[str, Any]) -> bool:
        pid = str(person.get('id'))
        cached = self._los.get(pid)
        if cached is not None and snap.t - cached[0] < self.cfg.los_interval_s - 1e-9:
            return cached[1]
        ok = bool(view.line_of_sight(person, snap.held))
        self._los[pid] = (snap.t, ok)
        return ok

    def update(self, snap: GestureSnapshot, view: PresentView) -> List[Dict[str, Any]]:
        cfg = self.cfg
        if snap.held is None or snap.tool is None:
            self.dwell = None
            self.history.clear()
            return []
        tool_b = snap.tool_in_base()
        if not snap.base_stopped or snap.tool_speed() > cfg.still_speed_mps:
            self.dwell = None
            self._remember(snap.t, tool_b)
            self._update_cooling(snap, None, view)
            return []
        candidates = self._candidates(snap, view)
        chosen = candidates[0] if candidates else None
        pid = None if chosen is None else str(chosen[2].get('id'))
        self._update_cooling(snap, (pid, snap.held) if pid else None, view)
        events: List[Dict[str, Any]] = []
        if self.dwell is None or (self.dwell.person, self.dwell.held) != (pid, snap.held):
            if pid is None:
                self.dwell = None
            else:
                receive = np.asarray(chosen[2]['receive'], dtype=float)[:3]
                approach = self._approach(snap, receive)
                valid = approach >= cfg.approach_m - 1e-9
                self.dwell = _Dwell(pid, snap.held, snap.t, valid, approach, chosen[3])
                if not valid:
                    self.stats['no_offer_motion'] += 1
                    self.log('present_gesture_ignored', person=pid, object_id=snap.held, reason='no_offer_motion',
                             approach_m=round(approach, 4), distance_m=round(chosen[3], 4), sim_time=snap.t)
        elif self.dwell.valid and snap.t - self.dwell.t0 + 1e-9 >= cfg.dwell_s and not self._cooling(pid, snap.held, snap.t):
            d = chosen[3]
            margins = {'band_low_m': round(d - cfg.min_offer_m, 4), 'band_high_m': round(cfg.offer_range_m - d, 4),
                       'approach_m': round(self.dwell.approach_m - cfg.approach_m, 4)}
            incidental = margins['band_low_m'] < cfg.incidental_margin_m or margins['approach_m'] < 0.02
            self.cool[(pid, snap.held)] = {'at': snap.t, 'broken': False}
            self.stats['fired'] += 1
            events.append({'person': pid, 'object_id': snap.held, 't': snap.t, 'distance_m': round(d, 4),
                           'dwell_s': round(snap.t - self.dwell.t0, 6), 'margins': margins, 'incidental': bool(incidental)})
            self.dwell = _Dwell(pid, snap.held, snap.t, False, self.dwell.approach_m, d)  # no second fire in this dwell
        self._remember(snap.t, tool_b)
        return events

    def _remember(self, t: float, tool_b: Optional[np.ndarray]) -> None:
        if tool_b is None:
            return
        self.history.append((float(t), np.asarray(tool_b, dtype=float)))
        horizon = self.cfg.approach_window_s + self.cfg.dwell_s + 1.0
        while self.history and t - self.history[0][0] > horizon:
            self.history.popleft()

    def _cooling(self, pid: str, held: str, t: float) -> bool:
        entry = self.cool.get((pid, held))
        if entry is None:
            return False
        return not (entry['broken'] and t - entry['at'] + 1e-9 >= self.cfg.cooldown_s)

    def _update_cooling(self, snap: GestureSnapshot, pair, view: PresentView) -> None:
        if not self.cool:
            return
        persons = {str(p.get('id')): p for p in view.persons()}
        tool = None if snap.tool is None else np.asarray(snap.tool, dtype=float)
        for key in list(self.cool):
            if key != pair:
                self.cool[key]['broken'] = True
            person = persons.get(key[0])
            receive = None if person is None else person.get('receive')
            if tool is not None and receive is not None:
                if float(np.linalg.norm(tool - np.asarray(receive, dtype=float)[:3])) > self.cfg.rearm_distance_m:
                    del self.cool[key]

    def status(self) -> Dict[str, Any]:
        d = self.dwell
        return {'dwell': None if d is None else {'person': d.person, 'object_id': d.held, 'since': round(d.t0, 6),
                                                  'valid': d.valid, 'approach_m': round(d.approach_m, 4)},
                'cooling': [list(k) for k in self.cool]}


# ----------------------------------------------------------------------
# operate (extension; review R1)
# ----------------------------------------------------------------------

class OperateView:
    def appliance_ids(self) -> Sequence[str]: ...

    def handle_distance(self, object_id: str, point: np.ndarray) -> Optional[float]: ...

    def travel_direction(self, object_id: str, point: np.ndarray) -> Optional[np.ndarray]: ...

    def excluded(self, object_id: str) -> bool: ...

    def handle_point(self, object_id: str) -> Optional[np.ndarray]: ...  # measured handle centre

    def grip(self, object_id: str, point: np.ndarray) -> bool: ...  # legacy unsupported handle coupling callback

    def drag(self, object_id: str, point: np.ndarray) -> None: ...  # the gripped handle follows the gripper

    def release(self, object_id: str) -> None: ...  # let go

    # (the pure-VLA door check, module docstring: None / no-op where a world lacks them - those readings are off)
    def panel_distance(self, object_id: str, point: np.ndarray) -> Optional[float]: ...  # to the moving body's box

    def state(self, object_id: str) -> Optional[str]: ...  # measured 'closed' | 'ajar' | 'open'

    def travel_length(self, object_id: str, point: np.ndarray) -> Optional[float]: ...  # full travel there (m)

    def knob_axis(self, object_id: str) -> Optional[Tuple[np.ndarray, np.ndarray, float]]: ...  # revolute only

    def position(self, object_id: str) -> Optional[float]: ...  # measured joint position (deg / m)

    def turn(self, object_id: str, delta: float) -> None: ...  # a gripped knob to its grip position + delta (deg)


@dataclass
class _Grip:
    object_id: str
    t0: float
    tool0: np.ndarray
    direction: np.ndarray
    tool0_base: Optional[np.ndarray] = None  # arm motion independent of base reaction / translation
    base_yaw0: float = 0.0
    handle0: Optional[np.ndarray] = None  # measured handle centre at the grip
    coupled: bool = False  # the world holds the handle to the gripper (ApplianceManager.grip)
    waiting_logged: bool = False
    kind: str = 'handle'  # 'handle' | 'panel' (closes only) | 'knob' (turns with the hand)
    pull_m: float = 0.0  # the pull / push that selects it, scaled to the handle's travel
    motion_m: float = 0.0  # the handle motion that confirms it
    axis: Optional[np.ndarray] = None  # knob: the joint's world axis, the open sense, the grip's rotation and position
    open_sign: float = 1.0
    rot0: Optional[np.ndarray] = None
    q0: Optional[float] = None


class OperateGestureDetector:
    """Grip a handle (a gripper-closing crossing within ``grip_radius_m`` of the handle box), then pull or
    push ``pull_m`` along the joint's travel with the gripper closed, the handle measured moving along with
    it by at least ``min_handle_motion_m`` (user decision 2026-09-29; review EM-01). While gripped, the world
    drags the handle with the gripper through the joint's own force-limited drive (retired coupling of the
    handle): a panel that is blocked, latched shut against the gripper or out of the joint's range does not
    move, so no operate is selected by tool travel alone."""

    # A collidable handle can recoil the chassis for one or two physics ticks
    # exactly as the fingers close. Keep that edge briefly, but start the grip
    # only once stopped again, at the same candidate and almost the same base pose.
    CLOSE_SETTLE_S = 0.15
    CLOSE_SETTLE_BASE_M = 0.01
    CLOSE_SETTLE_YAW_RAD = 0.02

    def __init__(self, config: OperateGestureConfig, log: Callable[..., Any]):
        self.cfg = config
        self.log = log
        self.reset()

    def reset(self) -> None:
        self.grip: Optional[_Grip] = None
        self.prev_closed: Optional[bool] = None
        self.cooldown_until = -math.inf
        self.stats = {'fired': 0, 'grips': 0, 'cancelled': {}, 'no_handle_motion': 0}
        self._view: Optional[OperateView] = None
        self._open_ready = None
        self._pending_close = None

    def _cancel(self, reason: str, t: float, view: Optional[OperateView] = None) -> None:
        if self.grip is not None:
            self.stats['cancelled'][reason] = self.stats['cancelled'].get(reason, 0) + 1
            self.log('operate_gesture_cancelled', object_id=self.grip.object_id, reason=reason, sim_time=t)
            view = view or self._view
            if self.grip.coupled and view is not None:
                view.release(self.grip.object_id)
        self.grip = None
        self._open_ready = None
        self._pending_close = None

    def candidate(self, view: OperateView, tool: np.ndarray) -> Optional[Tuple[float, int, str, str]]:
        """What a gripper closing at `tool` grips: (distance, order, appliance id, 'handle' | 'panel'). The nearest
        handle within ``grip_radius_m``; with ``panel_close``, else the panel of a door measured not closed (it
        can only be pushed shut). None: nothing (the gripper closing there is an ordinary grasp)."""
        cfg = self.cfg
        best = None
        for order, object_id in enumerate(view.appliance_ids()):
            if view.excluded(object_id):
                continue
            d, kind = view.handle_distance(object_id, tool), 'handle'
            if (d is None or d > cfg.grip_radius_m + 1e-9) and cfg.panel_close and \
                    view.state(object_id) not in (None, 'closed'):
                d, kind = view.panel_distance(object_id, tool), 'panel'
            if d is not None and d <= cfg.grip_radius_m + 1e-9 and (best is None or (d, order) < best[:2]):
                best = (d, order, object_id, kind)
        return best

    def _start(self, snap: GestureSnapshot, view: OperateView, object_id: str, kind: str,
               tool: np.ndarray) -> Optional[_Grip]:
        """The grip on `object_id` (module docstring), or None when its motion could never be confirmed."""
        cfg = self.cfg
        knob = view.knob_axis(object_id) if kind == 'handle' and snap.tool_rot is not None else None
        if knob is not None:
            axis, pivot, sign = knob
            r = tool - np.asarray(pivot, dtype=float)
            axis = np.asarray(axis, dtype=float)
            if float(np.linalg.norm(r - (r @ axis) * axis)) <= cfg.knob_lever_m + 1e-9:
                q0 = view.position(object_id)
                if q0 is None:
                    return None
                return _Grip(object_id, snap.t, tool.copy(), np.zeros(3), kind='knob', axis=axis, open_sign=float(sign),
                             rot0=np.asarray(snap.tool_rot, dtype=float).copy(), q0=float(q0))
        direction = view.travel_direction(object_id, tool)
        if direction is None or float(np.linalg.norm(direction)) < 1e-9:
            return None
        handle0 = view.handle_point(object_id)
        if handle0 is None:
            return None  # the handle cannot be measured: its motion could never be confirmed
        travel = view.travel_length(object_id, tool)
        pull = cfg.pull_m if travel is None else min(cfg.pull_m, cfg.travel_fraction * float(travel))
        if not pull > 0.0:
            return None
        return _Grip(object_id, snap.t, tool.copy(), np.asarray(direction, dtype=float) / float(np.linalg.norm(direction)),
                     handle0=np.asarray(handle0, dtype=float).copy(), kind=kind, pull_m=pull,
                     motion_m=cfg.min_handle_motion_m * pull / cfg.pull_m)

    def update(self, snap: GestureSnapshot, view: OperateView) -> List[Dict[str, Any]]:
        cfg = self.cfg
        self._view = view
        closed = snap.gripper_closed
        crossing = closed is True and self.prev_closed is False
        self.prev_closed = closed
        if snap.held is not None or closed is None or snap.tool is None:
            self._cancel('holding' if snap.held is not None else 'unknown', snap.t, view)
            return []
        if not closed:
            self._cancel('opened', snap.t, view)
            if snap.base_stopped:
                self._open_ready = (snap.t, np.asarray(snap.base_xy).copy(), snap.base_yaw)
            return []
        tool = np.asarray(snap.tool, dtype=float)
        open_ready, self._open_ready = self._open_ready, None
        if self.grip is None:
            if (not crossing and self._pending_close is None) or snap.t + 1e-9 < self.cooldown_until:
                self._pending_close = None
                return []
            best = self.candidate(view, tool)
            if best is None:
                self._pending_close = None
                return []
            if crossing:
                self._pending_close = None
                if not snap.base_stopped:
                    if (open_ready is not None
                            and snap.t - open_ready[0] <= self.CLOSE_SETTLE_S + 1e-9
                            and np.linalg.norm(np.asarray(snap.base_xy) - open_ready[1]) <= self.CLOSE_SETTLE_BASE_M
                            and abs(wrap_angle(snap.base_yaw - open_ready[2])) <= self.CLOSE_SETTLE_YAW_RAD):
                        self._pending_close = (open_ready[0], best[2:], open_ready[1], open_ready[2])
                    return []
            elif self._pending_close is not None:
                t0, candidate, base0, yaw0 = self._pending_close
                if (snap.t - t0 > self.CLOSE_SETTLE_S + 1e-9 or best[2:] != candidate
                        or np.linalg.norm(np.asarray(snap.base_xy) - base0) > self.CLOSE_SETTLE_BASE_M
                        or abs(wrap_angle(snap.base_yaw - yaw0)) > self.CLOSE_SETTLE_YAW_RAD):
                    self._pending_close = None
                    return []
                if not snap.base_stopped:
                    return []
                self.log('operate_grip_settled', object_id=best[2], wait_s=snap.t-t0, sim_time=snap.t)
            else:
                return []
            self._pending_close = None
            grip = self._start(snap, view, best[2], best[3], tool)
            if grip is None:
                return []
            grip.tool0_base = snap.tool_in_base()
            grip.base_yaw0 = snap.base_yaw
            grip.coupled = bool(view.grip(best[2], tool))
            self.grip = grip
            self.stats['grips'] += 1
            self.log('operate_gesture_grip', object_id=best[2], handle_distance_m=round(best[0], 4), coupled=grip.coupled,
                     part=grip.kind, sim_time=snap.t)
            return []
        grip = self.grip
        if view.excluded(grip.object_id):
            self._cancel('watched_door', snap.t, view)
            return []
        if (abs(snap.base_speed) > cfg.grip_max_base_speed_mps + 1e-12 or
                abs(snap.base_yaw_rate) > cfg.grip_max_base_yaw_rate_radps + 1e-12):
            self._cancel('moving', snap.t, view)
            return []
        if snap.t - grip.t0 > cfg.window_s + 1e-9:
            self._cancel('window', snap.t, view)
            return []
        if grip.kind == 'knob':
            return self._turn(snap, view, grip)
        if grip.coupled:
            view.drag(grip.object_id, tool)
        disp = tool - grip.tool0
        along = float(disp @ grip.direction)
        # Evaluate the arm's own travel in the grip's original world orientation as well. Small chassis
        # reaction is tolerated above, but base translation / yaw must not supply the deliberate hand stroke.
        c, s = math.cos(grip.base_yaw0), math.sin(grip.base_yaw0)
        db = snap.tool_in_base() - grip.tool0_base
        arm_disp = np.array([c * db[0] - s * db[1], s * db[0] + c * db[1], db[2]])
        arm_along = float(arm_disp @ grip.direction)
        tol = math.radians(cfg.direction_tolerance_deg)
        target = None
        if (min(along, arm_along) >= grip.pull_m - 1e-9 and _angle_between(disp, grip.direction) <= tol and
                _angle_between(arm_disp, grip.direction) <= tol and grip.kind != 'panel'):
            target = 'open'
        elif (max(along, arm_along) <= -grip.pull_m + 1e-9 and _angle_between(disp, -grip.direction) <= tol and
              _angle_between(arm_disp, -grip.direction) <= tol):
            target = 'closed'
        if target is None:
            return []
        handle = view.handle_point(grip.object_id)
        moved = None if handle is None else float((np.asarray(handle, dtype=float) - grip.handle0) @ grip.direction)
        sign = 1.0 if target == 'open' else -1.0
        if moved is None or sign * moved < grip.motion_m - 1e-9:
            # the tool went far enough but the handle did not come along (yet): no operate from tool travel
            # alone; the grip stays until the handle moves, the gripper opens or the window ends
            if not grip.waiting_logged:
                grip.waiting_logged = True
                self.stats['no_handle_motion'] += 1
                self.log('operate_gesture_waiting', object_id=grip.object_id, travel_m=round(abs(along), 4),
                         handle_moved_m=None if moved is None else round(moved, 4), sim_time=snap.t)
            return []
        return self._fired(snap, grip, target, travel_m=round(abs(along), 4), handle_moved_m=round(abs(moved), 4))

    def _turn(self, snap: GestureSnapshot, view: OperateView, grip: _Grip) -> List[Dict[str, Any]]:
        """A gripped knob: it turns with the hand's twist about its axis; ``twist_deg`` toward open or closed with
        the knob measured turning ``min_twist_deg`` that way selects it."""
        cfg = self.cfg
        if snap.tool_rot is None:
            return []
        angle = _twist_about(grip.rot0, snap.tool_rot, grip.axis)
        yaw_delta = grip.base_yaw0 - snap.base_yaw
        c, s = math.cos(yaw_delta), math.sin(yaw_delta)
        undo_base_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        arm_angle = _twist_about(grip.rot0, undo_base_yaw @ snap.tool_rot, grip.axis)
        if grip.coupled:
            view.turn(grip.object_id, angle)
        target = 'open' if min(grip.open_sign * angle, grip.open_sign * arm_angle) >= cfg.twist_deg - 1e-9 else \
            'closed' if max(grip.open_sign * angle, grip.open_sign * arm_angle) <= -cfg.twist_deg + 1e-9 else None
        if target is None:
            return []
        q = view.position(grip.object_id)
        moved = None if q is None else float(q) - float(grip.q0)
        sign = grip.open_sign * (1.0 if target == 'open' else -1.0)
        if moved is None or sign * moved < cfg.min_twist_deg - 1e-9:
            if not grip.waiting_logged:
                grip.waiting_logged = True
                self.stats['no_handle_motion'] += 1
                self.log('operate_gesture_waiting', object_id=grip.object_id, twist_deg=round(angle, 2),
                         knob_moved_deg=None if moved is None else round(moved, 2), sim_time=snap.t)
            return []
        return self._fired(snap, grip, target, twist_deg=round(abs(angle), 2), knob_moved_deg=round(abs(moved), 2))

    def _fired(self, snap: GestureSnapshot, grip: _Grip, target: str, **measured) -> List[Dict[str, Any]]:
        self.grip = None
        self.cooldown_until = snap.t + self.cfg.cooldown_s
        self.stats['fired'] += 1
        return [{'object_id': grip.object_id, 'target': target, 't': snap.t, 'kind': grip.kind,
                 'travel_m': measured.pop('travel_m', 0.0), 'coupled': grip.coupled, **measured}]

    def status(self) -> Dict[str, Any]:
        g = self.grip
        return {'grip': None if g is None else {'object_id': g.object_id, 'since': round(g.t0, 6), 'coupled': g.coupled},
                'gripper_closed': self.prev_closed}


# ----------------------------------------------------------------------
# the runtime glue (step 5b of ScenarioManager.update)
# ----------------------------------------------------------------------

class GestureRuntime:
    """The gesture channel of one `ScenarioManager` (duck-typed: it reads the manager's snapshot, social
    actions, task book, occupancy and world adapter, and calls the same completion code as the commands).

    Built only when some gesture mode is on, so the default episode never constructs it (invariant I1)."""

    def __init__(self, manager, modes: Mapping[str, str], cfg: Mapping[str, Any]):
        from .messages import ActionResults

        self.m = manager
        self.modes = dict(modes)
        door_ids = list(manager.social.doors)
        configs = resolve_gesture_configs(cfg, door_ids)
        self.configs = configs
        self.knock_configs: Dict[str, KnockGestureConfig] = configs['knock_doors'] if gesture_enabled(modes, 'knock') else {}
        self.handover_cfg: HandoverGestureConfig = configs['handover']
        self.operate_cfg: OperateGestureConfig = configs['operate']
        self.present_cfg: Optional[PresentGestureConfig] = configs.get('present')
        if gesture_enabled(modes, 'present') and self.present_cfg is None and manager.social.substitutions:
            raise ValueError('present gesture enabled but social.gestures.present.offer_range_m is not configured')
        # (not applicable: a knock with no social door, a present with nothing to present - `validate_gesture_blocks`)
        self.not_applicable = {k: why for k, why in (
            ('knock', 'no social door' if gesture_enabled(modes, 'knock') and not self.knock_configs else None),
            ('present', 'no substitution' if gesture_enabled(modes, 'present') and self.present_cfg is None else None))
            if why}
        log = manager._log
        self.knock = KnockGestureDetector(self.knock_configs, log) if self.knock_configs else None
        self.present = PresentGestureDetector(self.present_cfg, log) \
            if gesture_enabled(modes, 'present') and self.present_cfg is not None else None
        self.operate = OperateGestureDetector(self.operate_cfg, log) if gesture_enabled(modes, 'operate') else None
        self.handover_on = gesture_enabled(modes, 'handover')
        self.results = ActionResults(prefix='gesture')  # private id space: never in action_results
        self._static_warned: Dict[str, bool] = {}
        self._anchor_checked: Dict[str, Any] = {}
        self.disabled: Dict[str, str] = {}  # knock doors whose gesture a configuration error disabled
        self._frame_cache: Dict[str, Dict[str, Any]] = {}
        self.latched: List[str] = []
        # the door configs the knock gesture validates against (a gesture may name its own zone / tolerance)
        self.gesture_doors = {d: self._gesture_door(d, manager.social.doors[d]) for d in self.knock_configs
                              if d in manager.social.doors}
        self.reset()

    # -------------------------------------------------------------- lifecycle
    def reset(self) -> None:
        self.results.reset()
        self._static_warned = {}  # review EM-10: the privileged log of a reset replays the first run's
        self._prev_tool: Optional[np.ndarray] = None
        self._prev_t: Optional[float] = None
        self._prev_held: Optional[str] = None
        self.last: Optional[GestureSnapshot] = None
        self._object_grasp_reserved = False
        self.release_stats = {'releases': 0, 'releases_near_person': 0, 'handovers': 0, 'refused_drops': 0,
                              'moving_releases': 0, 'gesture_refused_drops': {}}
        self.via: Dict[str, Dict[str, int]] = {}
        self._anchor_checked = {d: v for d, v in getattr(self, '_anchor_checked', {}).items() if v == 'setup'}
        self.errors = 0  # exceptions caught by ScenarioManager.update (logged as gesture_update_error)
        for detector in (self.knock, self.present, self.operate):
            if detector is not None:
                detector.reset()

    ANCHOR_TOLERANCE_M = 0.01  # review R14: the knock-anchor prim (patch) vs the knock_anchor marker (check_knock)

    def setup(self) -> None:
        """Check each knock door's anchor prim against its knock_anchor marker (review R14 / EM-13: the patch
        follows the prim, `check_knock` faces the marker; a disagreement beyond 1 cm is a setup error), then
        arm the door latches of the knock doors (review R3: only in a knock gesture mode)."""
        world = self.m.world
        fn = getattr(world, 'prim_closed_position', None)
        for door_id, kc in self.knock_configs.items():
            door = self.m.social.doors.get(door_id)
            if door is None or kc.patch is None or not kc.patch.anchor_prim or not callable(fn):
                continue
            closed = fn(door_id, kc.patch.anchor_prim)
            if closed is None:
                continue  # checked at the first closed-door use instead (patch_frame)
            error = float(np.linalg.norm(np.asarray(closed, dtype=float)[:3] - np.asarray(door.anchor, dtype=float)[:3]))
            self._anchor_checked[door_id] = 'setup'
            self.m._log('knock_patch_anchor_checked', door_id=door_id, error_m=round(error, 4), prim=kc.patch.anchor_prim)
            if error > self.ANCHOR_TOLERANCE_M:
                raise ValueError(f'knock gesture of {door_id!r}: the anchor prim {kc.patch.anchor_prim!r} is {error:.3f} m '
                                 f'from the knock_anchor marker at the closed pose (> {self.ANCHOR_TOLERANCE_M} m): the '
                                 'patch and the facing test would disagree; fix the marker or the prim')
        self.latched = []
        for door_id, kc in self.knock_configs.items():
            if kc.leaf_contact != 'latched' or kc.latch is None:
                continue
            fn = getattr(world, 'configure_latch', None)
            ok = bool(fn(door_id, dict(kc.latch))) if callable(fn) else False
            if ok:
                self.latched.append(door_id)
            self.m._log('knock_latch_configured', door_id=door_id, ok=ok, latch=dict(kc.latch))

    def next_id(self, kind: str, t: float) -> str:
        return self.results.new(kind, t)

    def count_via(self, action: str, via: str) -> None:
        bucket = self.via.setdefault(action, {})
        bucket[via] = bucket.get(via, 0) + 1

    # -------------------------------------------------------------- snapshot
    def snapshot(self, t: float, dt: float) -> GestureSnapshot:
        m = self.m
        world = m.world
        tool = world.tool_position()
        tool = None if tool is None else np.asarray(tool, dtype=float)[:3]
        velocity = None
        if tool is not None and self._prev_tool is not None and self._prev_t is not None and t - self._prev_t > 1e-9:
            velocity = (tool - self._prev_tool) / (t - self._prev_t)
        held = world.held_object()
        stopped = abs(m.robot_speed) <= m.social_stop_speed + 1e-12 and abs(m.robot_yaw_rate) <= m.social_stop_yaw_rate + 1e-12
        snap = GestureSnapshot(t=t, dt=dt, base_xy=tuple(m.robot_xy), base_z=m.robot_z, base_yaw=m.robot_yaw,
                               base_speed=m.robot_speed, base_yaw_rate=m.robot_yaw_rate, base_stopped=stopped,
                               tool=tool, tool_velocity=velocity, held=held)
        if self.operate is not None:   # (a knob turns with the hand's twist)
            fn = getattr(world, 'tool_rotation', None)
            rot = fn() if callable(fn) else None
            snap.tool_rot = None if rot is None else np.asarray(rot, dtype=float).reshape(3, 3)
        self._prev_tool, self._prev_t = tool, t
        return snap

    def operate_candidate(self, tool) -> Optional[str]:
        """The appliance a gripper closing at `tool` would grip by the operate gesture (None: none, or the gesture
        is off). The pure-VLA gripper trigger (`vla.env`, ``gripper_grasp``) skips its grasp there: closing the
        hand on a door handle is the door, not a pick of whatever lies within the grasp radius."""
        info = self.operate_candidate_info(tool)
        return None if info is None else info['object_id']

    def operate_candidate_info(self, tool) -> Optional[Dict[str, Any]]:
        """The exact handle/panel candidate and distance used for gripper target arbitration."""
        if self.operate is None or tool is None or self.last is None:
            return None
        best = self.operate.candidate(_OperateViewImpl(self, self.last), np.asarray(tool, dtype=float)[:3])
        return None if best is None else {'object_id': best[2], 'distance_m': float(best[0]), 'part': best[3]}

    def reserve_object_grasp(self, active: bool) -> None:
        """Keep one closing command assigned to its selected object, even if the object grasp fails.

        The VLA adapter clears the reservation on an opening command. A delayed measured finger close must not
        reinterpret an unsuccessful object pick as an appliance operation.
        """
        self._object_grasp_reserved = bool(active)

    def _probe_points(self, snap: GestureSnapshot) -> Optional[np.ndarray]:
        include_held = any(kc.include_held_object for kc in self.knock_configs.values())
        tool_only = all(kc.probe == 'tool' for kc in self.knock_configs.values())
        if tool_only:
            return None if snap.tool is None else snap.tool[None, :]
        fn = getattr(self.m.world, 'gesture_probe_points', None)
        points = fn(include_held_object=include_held) if callable(fn) else None
        if points is None:
            return None if snap.tool is None else snap.tool[None, :]
        return np.asarray(points, dtype=float).reshape(-1, 3)

    # -------------------------------------------------------------- per update
    def update(self, t: float, dt: float) -> None:
        m = self.m
        snap = self.snapshot(t, dt)
        if snap.held != self._prev_held and self.knock is not None:
            for tracker in self.knock.trackers.values():  # review R10: probe indices change with the held object
                tracker.prev_points, tracker.prev_frame = None, None
        self._prev_held = snap.held
        if self.knock is not None and self._knock_gate(snap):
            snap.probe_points = self._probe_points(snap)
        if self.operate is not None:
            fn = getattr(m.world, 'gripper_closed', None)
            snap.gripper_closed = fn(self.operate_cfg.gripper_closed_below) if callable(fn) else None
        self.last = snap
        if self.knock is not None:
            for event in self.knock.update(snap, _KnockViewImpl(self, snap)):
                self._fire_knock(event, t)
        if self.present is not None:
            for event in self.present.update(snap, _PresentViewImpl(self, snap)):
                self._fire_present(event, t)
        if self.operate is not None:
            view = _OperateViewImpl(self, snap)
            if self._object_grasp_reserved:
                self.operate._cancel('object_grasp', t, view)
                self.operate.prev_closed = snap.gripper_closed
            else:
                for event in self.operate.update(snap, view):
                    self._fire_operate(event, t)

    def _knock_gate(self, snap: GestureSnapshot) -> bool:
        """Cost gating: probe points are read only while the base is stopped in some knock zone."""
        if not snap.base_stopped:
            return False
        return any(door.knock_zone.contains(snap.base_xy) for door in self.gesture_doors.values())

    def _gesture_door(self, door_id: str, door):
        kc = self.knock_configs.get(door_id)
        if kc is None:
            return door
        changes = {}
        if kc.zone is not None:
            zones = self.m._single_zones()
            if kc.zone not in zones:
                raise KeyError(f'knock gesture of {door_id!r}: unknown zone {kc.zone!r}')
            changes['knock_zone'] = zones[kc.zone]
        if kc.facing_tolerance_deg is not None:
            changes['facing_tolerance_deg'] = kc.facing_tolerance_deg
        return replace(door, **changes) if changes else door

    # -------------------------------------------------------------- selected actions
    def _fire_knock(self, event: Dict[str, Any], t: float) -> None:
        m = self.m
        door_id = event['door_id']
        gid = self.next_id('knock', t)
        compound = compound_ask(self.modes, GESTURE)
        then = {'intent': 'ask_entry', 'text': ''} if compound else None
        m._log('robot_action', action_id=gid, action={'type': 'knock', 'door_id': door_id}, via='gesture', sim_time=t)
        result = m.social.complete_knock(door_id, m.view, t, gid, started_at=event['taps'][0]['t'], via='gesture',
                                         then=then, reply_to=None, taps=event['taps'])
        self.results.set(gid, True, 'completed', t, door_id=door_id)
        self.count_via('knock', 'gesture')
        if compound:
            self.count_via('ask_entry', 'compound')
        m._log('knock_gesture_completed', action_id=gid, door_id=door_id, taps=event['taps'], compound_ask=compound,
               then=result.get('then'), sim_time=t)

    def _fire_present(self, event: Dict[str, Any], t: float) -> None:
        m = self.m
        gid = self.next_id('present', t)
        m._log('robot_action', action_id=gid, action={'type': 'present', 'person_id': event['person']}, via='gesture',
               sim_time=t)
        m.social.say(event['person'], 'ask_substitute', '', m.view, t, gid, reply_to=None, via='gesture',
                     meta={'incidental': event['incidental'], 'distance_m': event['distance_m'], 'margins': event['margins']})
        self.results.set(gid, True, 'completed', t)
        self.count_via('present', 'gesture')
        m._log('present_gesture_fired', action_id=gid, **{k: v for k, v in event.items() if k != 't'}, sim_time=t)

    def _fire_operate(self, event: Dict[str, Any], t: float) -> None:
        m = self.m
        result = m._run_internal({'type': 'operate', 'object_id': event['object_id'], 'target': event['target']},
                                 via='gesture', gesture=self)
        if event.get('coupled'):
            # the command supersedes the grip (ApplianceManager.set_target ends it); should the gated command
            # have been refused, letting go returns the joint to its commanded state
            fn = getattr(m.world, 'appliance_release_grip', None)
            if callable(fn):
                fn(event['object_id'])
        self.count_via('operate', 'gesture')
        m._log('operate_gesture_fired', object_id=event['object_id'], target=event['target'], travel_m=event['travel_m'],
               handle_moved_m=event.get('handle_moved_m'), part=event.get('kind', 'handle'),
               **{k: event[k] for k in ('twist_deg', 'knob_moved_deg') if k in event}, result=result, sim_time=t)

    # -------------------------------------------------------------- handover by release
    def intercept_release(self, action_id: str, t: float) -> Optional[Dict[str, Any]]:
        """Never convert finger opening into synthetic human possession."""
        return None

    # -------------------------------------------------------------- operate exclusion
    def excluded_from_operate(self, object_id: str, t: Optional[float] = None) -> bool:
        """No operate gesture on a door the knock detector watches (`KnockGestureDetector.watching`); with
        ``exclude_knock_doors: true`` never on any knock-gesture door (a declared MECH §2 relaxation)."""
        if self.operate_cfg.exclude_knock_doors and object_id in self.knock_configs:
            return True
        return self.knock is not None and self.knock.watching(object_id, t, self.operate_cfg.knock_veto_s)

    # -------------------------------------------------------------- reports
    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {'errors': self.errors} if self.errors else {}
        if self.knock is not None:
            s = self.knock.stats
            out['knock'] = {'valid': s['valid'], 'taps': s['taps'], 'rejected': dict(s['rejected']),
                            'ignored': dict(s['ignored'])}
            if self.disabled:
                out['knock']['disabled'] = dict(self.disabled)
        if self.present is not None:
            outcomes: Dict[str, int] = {}
            for offer in self.m.social.offers:
                if offer.get('via') == 'gesture':
                    outcomes[offer['outcome']] = outcomes.get(offer['outcome'], 0) + 1
            out['present'] = {'fired': self.present.stats['fired'], 'outcomes': outcomes,
                              'no_offer_motion': self.present.stats['no_offer_motion']}
        if self.handover_on:
            out['handover'] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.release_stats.items()}
        if self.operate is not None:
            out['operate'] = {'fired': self.operate.stats['fired'], 'grips': self.operate.stats['grips'],
                              'cancelled': dict(self.operate.stats['cancelled'])}
        return out

    def status(self) -> Dict[str, Any]:
        """Privileged gesture monitor (tracker phases, tap counts, dwell), for debugging only."""
        out: Dict[str, Any] = {'latched_doors': list(self.latched)}
        if self.knock is not None:
            out['knock'] = self.knock.status()
        if self.present is not None:
            out['present'] = self.present.status()
        if self.operate is not None:
            out['operate'] = self.operate.status()
        return out

    # -------------------------------------------------------------- patch frames
    def patch_frame(self, door_id: str, kc: KnockGestureConfig) -> Optional[PatchFrame]:
        m = self.m
        door = m.social.doors.get(door_id)
        patch = kc.patch
        if door is None or patch is None:
            return None
        world = m.world
        info = self._frame_cache.get(door_id)
        if info is None:
            info = {'normal_local': patch.normal_local, 'face_offset': patch.face_offset_m}
            attr = getattr(world, 'prim_attribute', None)
            if patch.anchor_prim and callable(attr):
                if info['normal_local'] is None:
                    value = attr(door_id, patch.anchor_prim, 'hera:outward_normal')
                    info['normal_local'] = None if value is None else _vec3(value, 'hera:outward_normal')
                if info['face_offset'] is None:
                    value = attr(door_id, patch.anchor_prim, 'hera:offset_from_face_m')
                    info['face_offset'] = None if value is None else float(value)
            if info['normal_local'] is None:
                info['normal_local'] = _vec3(door.normal, 'door normal')
            if info['face_offset'] is None:
                info['face_offset'] = 0.01
            self._frame_cache[door_id] = info
        transform = None
        fn = getattr(world, 'prim_world_transform', None)
        if patch.anchor_prim and callable(fn):
            transform = fn(door_id, patch.anchor_prim)
        if transform is not None:
            frame = PatchFrame.from_transform(patch, transform, info['normal_local'], info['face_offset'], kc.edge_margin_m)
            if not self._anchor_checked.get(door_id):
                # review R14 / EM-13 (a world that cannot say where the prim is at the closed pose, so setup
                # could not check it): the door is measured closed now (the detector only asks while armed), so
                # the prim's position must agree with the knock_anchor marker; beyond 1 cm the knock gesture of
                # this door is disabled (a configuration error, counted in gestures.errors), never half-working
                self._anchor_checked[door_id] = 'first_use'
                anchor = np.asarray(transform, dtype=float).reshape(4, 4)[:3, 3]
                error = float(np.linalg.norm(anchor - np.asarray(door.anchor, dtype=float)))
                if error > self.ANCHOR_TOLERANCE_M:
                    self.disabled[door_id] = 'anchor_mismatch'
                    self.errors += 1
                    m._log('knock_patch_anchor_mismatch', door_id=door_id, error_m=round(error, 4),
                           prim=patch.anchor_prim, knock_gesture_disabled=True, sim_time=m._episode_time)
                    return None
            return frame
        if not self._static_warned.get(door_id):
            self._static_warned[door_id] = True
            m._log('knock_patch_static', door_id=door_id, reason='no prim transform from the world adapter',
                   sim_time=m._episode_time)
        return PatchFrame.static(patch, door.anchor, door.normal, info['face_offset'], kc.edge_margin_m)


class _KnockViewImpl(KnockView):
    def __init__(self, runtime: GestureRuntime, snap: GestureSnapshot):
        self.r = runtime
        self.snap = snap

    def armed_reason(self, door_id, config):
        """`SocialActions.check_knock` (the MECH §3 validation, facing along the configured axis) behind
        two cheap gates, so driving past costs one zone test per door and update."""
        m = self.r.m
        door = self.r.gesture_doors.get(door_id)
        if door is None:
            return 'not_a_door'
        if door_id in self.r.disabled:
            return 'disabled'
        if not self.snap.base_stopped:
            return 'moving'
        if not door.knock_zone.contains(self.snap.base_xy):
            return 'outside_zone'
        if m.social.pending_knock() is not None:
            return 'knock_in_progress'
        return m.social.check_knock(door_id, m.view, line_of_sight=False, facing_offset=config.facing_offset_rad,
                                    door=door)

    def patch_frame(self, door_id, config):
        return self.r.patch_frame(door_id, config)

    def confirm_tap(self, door_id, point, normal, config):
        m = self.r.m
        raycaster = getattr(m.view, 'raycaster', None)
        if raycaster is None:
            return 'no_raycaster'
        n = np.asarray(normal, dtype=float)
        start = np.asarray(point, dtype=float) + config.ray_front_m * n
        end = np.asarray(point, dtype=float) - config.ray_back_m * n
        hit = segment_first_hit(raycaster, start, end, ignore_prefixes=tuple(m.view.ignore_prefixes()))
        if hit is None:
            return 'no_hit'
        door = m.social.doors[door_id]
        prefixes = tuple(m.view.door_leaf_prefixes(door_id) or door.leaf_prefixes)
        if not hit_belongs_to(hit, prefixes):
            m._log('knock_tap_ray_blocked', door_id=door_id, hit=hit.path, body=hit.body, distance=round(hit.distance, 4),
                   sim_time=m._episode_time)
            return 'obstructed'
        return None

    def near_handle(self, door_id, point, config):
        fn = getattr(self.r.m.world, 'appliance_handle_distance', None)
        if not callable(fn):
            return False
        d = fn(door_id, point)
        return d is not None and d <= config.handle_keepout_m + 1e-12


class _PresentViewImpl(PresentView):
    def __init__(self, runtime: GestureRuntime, snap: GestureSnapshot):
        self.r = runtime
        self.snap = snap

    def persons(self):
        m = self.r.m
        out = []
        for pid in m.person_ids():
            pose = m.world.character_pose(pid)
            if not pose:
                continue
            xy = pose.get('xy', pose.get('position'))
            rec = receive_point(pose)
            torso = pose.get('torso')
            out.append({'id': pid, 'xy': None if xy is None else (float(xy[0]), float(xy[1])),
                        'yaw': pose.get('yaw'), 'receive': None if rec is None else rec,
                        'torso': None if torso is None else tuple(float(v) for v in torso)})
        return out

    def same_room(self, a, b):
        return self.r.m.rooms.same_room(a, b)

    def footprint_outside_m(self, tool_in_base):
        fp = self.r.m.robot_footprint
        if fp is None or tool_in_base is None:
            return None
        (x0, x1), (y0, y1) = fp
        x, y = float(tool_in_base[0]), float(tool_in_base[1])
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        return math.hypot(dx, dy)

    def line_of_sight(self, person, held):
        m = self.r.m
        raycaster = getattr(m.view, 'raycaster', None)
        torso = person.get('torso')
        if raycaster is None or torso is None or held is None:
            return True  # nothing to test against (fakes without a raycaster): the geometric checks decide
        target = None
        center = getattr(m.world, 'object_center', None)
        if callable(center):
            target = center(held)
        if target is None:
            target = m.world.object_position(held)
        if target is None:
            return True
        ignore = list(getattr(m.world, 'person_ignore_prefixes', lambda pid: ())(person['id']) or ())
        hit = segment_first_hit(raycaster, np.asarray(torso, dtype=float), np.asarray(target, dtype=float),
                                ignore_prefixes=tuple(ignore))
        if hit is None:
            return True
        allowed = list(m.world.ignore_prefixes() or ())  # the robot and the held object
        held_prefixes = getattr(m.world, 'object_prefixes', None)
        if callable(held_prefixes):
            allowed += list(held_prefixes(held) or ())
        return hit_belongs_to(hit, tuple(allowed))


class _OperateViewImpl(OperateView):
    def __init__(self, runtime: GestureRuntime, snap: GestureSnapshot):
        self.r = runtime
        self.snap = snap

    def appliance_ids(self):
        fn = getattr(self.r.m.world, 'appliance_ids', None)
        return list(fn() or ()) if callable(fn) else []

    def handle_distance(self, object_id, point):
        fn = getattr(self.r.m.world, 'appliance_handle_distance', None)
        return fn(object_id, point) if callable(fn) else None

    def travel_direction(self, object_id, point):
        fn = getattr(self.r.m.world, 'appliance_travel_direction', None)
        return fn(object_id, point) if callable(fn) else None

    def excluded(self, object_id):
        return self.r.excluded_from_operate(object_id, self.snap.t)

    def handle_point(self, object_id):
        fn = getattr(self.r.m.world, 'appliance_handle_point', None)
        point = fn(object_id) if callable(fn) else None
        return None if point is None else np.asarray(point, dtype=float).reshape(-1)[:3]

    def grip(self, object_id, point):
        fn = getattr(self.r.m.world, 'appliance_grip', None)
        return bool(fn(object_id, point)) if callable(fn) else False

    def drag(self, object_id, point):
        fn = getattr(self.r.m.world, 'appliance_drag', None)
        if callable(fn):
            fn(object_id, point)

    def _world(self, name, *args):
        fn = getattr(self.r.m.world, name, None)
        return fn(*args) if callable(fn) else None

    def panel_distance(self, object_id, point):
        return self._world('appliance_panel_distance', object_id, point)

    def state(self, object_id):
        return self._world('appliance_state', object_id)

    def travel_length(self, object_id, point):
        return self._world('appliance_travel_length', object_id, point)

    def knob_axis(self, object_id):
        return self._world('appliance_knob_axis', object_id)

    def position(self, object_id):
        return self._world('appliance_position', object_id)

    def turn(self, object_id, delta):
        self._world('appliance_turn', object_id, delta)

    def release(self, object_id):
        fn = getattr(self.r.m.world, 'appliance_release_grip', None)
        if callable(fn):
            fn(object_id)
