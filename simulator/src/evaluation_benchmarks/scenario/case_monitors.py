"""Shared case mechanisms that watch the world every step (CLAUDE.md, "shared mechanisms to build once").

All of them are configured from the episode JSON and talk to the world through a small duck-typed
surface (`CaseWorld` below), so they run on fakes in tests/test_case_monitors.py and on
`scenario.case_runtime.CaseWorldAdapter` in the simulator. Each `update(t)` returns the case-log
records of what changed (``(kind, fields)`` pairs); the runtime writes them (`scenario.case_log`).

* `RoomTracker` - the room of the robot base (``zones.rooms`` polygons, `dialogue.RoomMap`): room
  entries and exits.
* `ContainmentMonitor` - named volumes (``volumes``): a box in the frame of an object, an appliance
  body or the world. Two predicates per (volume, object):

  - ``inside``: the object's reference point (its bounding-box centre) is in the box, whatever it is
    doing (E05's slip: "SP leaves the DW interior volume" while held);
  - ``contained``: CLAUDE.md's containment check, "object at rest inside the stated volume": inside,
    not held, and at rest (speed below ``rest_speed_mps`` for ``rest_s``), or already contained and
    still inside and not held (a spoon riding in a carried bowl stays contained in it).

  ``contain_in`` / ``contain_out`` are logged on the transitions of ``contained``.
* `PourMonitor` - hazard stories (``pours``): a container tilted at least ``min_deg`` with its centre over a
  target point (within ``radius_m`` horizontally, between ``above_m`` vertically) for ``hold_s`` is "pouring";
  ``pour`` start / stop are logged, `poured` stays true once it happened (rigid bodies: nothing flows).
* `TiltMonitor` - ``tilt_watch``: an object's tilt while carried (``held_max_deg``) and whether it lies tipped
  over (``tipped_deg``); ``tilt`` records, facts ``tilted_while_held`` (latched) and ``tipped``.
* `DeliveryMonitor` - CLAUDE.md's delivery check, "object released within the stated radius of the
  stated anchor" (``deliveries`` + ``surfaces``). A release by the robot arms a check; once the object
  has settled (or ``settle_timeout_s`` passed) every delivery naming it is evaluated: the object rests
  on the delivery's surface (when one is given) and its centre is within ``radius_m`` (horizontal) of
  the anchor. Anchors: an object, a character's current seat / receive point / pose, a seat, a marker
  or a fixed point. Deliveries sharing a ``group`` are exclusive: only the nearest matching anchor
  counts (E06: glasses between P1's and P2's seats go to whoever sits nearer).
* `FloorMonitor` - objects resting on the floor (bottom within ``z_tol`` of the floor, not held, at
  rest): ``floor_on`` / ``floor_off``; objects that start on the floor by design are listed in
  ``exclude``.
* `ApplianceMonitor` - door / drawer / appliance states as the articulation registry measures them
  ('closed' | 'ajar' | 'open'), logged on change with the joint travel.
* `Flags` - per-object booleans set by story actions ("heated", "dirty").

Pure Python + numpy; importable before SimulationApp.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

Record = Tuple[str, Dict[str, Any]]

DEFAULT_REST_SPEED_MPS = 0.05
DEFAULT_REST_S = 0.5
DEFAULT_SETTLE_SPEED_MPS = 0.03
DEFAULT_SETTLE_S = 0.4
DEFAULT_SETTLE_TIMEOUT_S = 4.0
DEFAULT_SURFACE_BAND = (-0.03, 0.12)   # object bottom relative to the surface top (m)
DEFAULT_FLOOR_TOL_M = 0.06


class CaseWorld(Protocol):
    """What the monitors read (implemented by `case_runtime.CaseWorldAdapter` and test fakes)."""

    def robot_pose(self) -> Tuple[Sequence[float], float]: ...
    def held_object(self) -> Optional[str]: ...
    def object_ids(self) -> Sequence[str]: ...
    def object_present(self, object_id: str) -> bool: ...
    def object_speed(self, object_id: str) -> float: ...
    def object_corners(self, object_id: str) -> Optional[np.ndarray]: ...       # (8, 3) world bbox corners
    def frame_matrix(self, frame: Mapping[str, Any]) -> Optional[np.ndarray]: ...  # 4x4 local -> world
    def appliance_ids(self) -> Sequence[str]: ...
    def appliance_state(self, appliance_id: str) -> Optional[str]: ...
    def appliance_travel(self, appliance_id: str) -> Optional[float]: ...
    def anchor_point(self, spec: Mapping[str, Any]) -> Optional[np.ndarray]: ...
    # optional: object_tilt_deg(object_id) -> deg between the object's up axis and the world's (PourMonitor)


def corners_center(corners: np.ndarray) -> np.ndarray:
    return np.asarray(corners, dtype=float).mean(axis=0)


def corners_bottom(corners: np.ndarray) -> float:
    return float(np.asarray(corners, dtype=float)[:, 2].min())


def _unheld(world, oid, held):
    measured = getattr(world, 'object_unheld_confirmed', None)
    return bool(measured(oid)) if callable(measured) else held != oid


def _xy(p) -> Tuple[float, float]:
    return float(p[0]), float(p[1])


# ----------------------------------------------------------------------------- rooms

class RoomTracker:
    """Room of the robot base on the episode's room polygons (`dialogue.RoomMap`)."""

    def __init__(self, room_map, room_types: Optional[Mapping[str, str]] = None, who: str = 'robot'):
        self.rooms = room_map
        self.room_types = dict(room_types or {})
        self.who = who
        self.current: Optional[str] = None
        self.history: List[Tuple[float, str]] = []
        self._started = False

    def reset(self) -> None:
        self.current = None
        self.history = []
        self._started = False

    def room_type(self, room: Optional[str]) -> Optional[str]:
        return None if room is None else self.room_types.get(room, room)

    def update(self, t: float, xy: Sequence[float]) -> List[Record]:
        room = self.rooms.room_of(xy) if self.rooms is not None else None
        out: List[Record] = []
        if not self._started:
            self._started = True
            self.current = room
            if room is not None:
                self.history.append((t, room))
                out.append(('room_enter', {'who': self.who, 'room': room, 'room_type': self.room_type(room),
                                           'xy': list(_xy(xy)), 'initial': True}))
            return out
        if room == self.current:
            return out
        if self.current is not None:
            out.append(('room_exit', {'who': self.who, 'room': self.current, 'room_type': self.room_type(self.current),
                                      'xy': list(_xy(xy))}))
        if room is not None:
            self.history.append((t, room))
            out.append(('room_enter', {'who': self.who, 'room': room, 'room_type': self.room_type(room),
                                       'xy': list(_xy(xy))}))
        self.current = room
        return out

    def visited(self, room: str) -> bool:
        return any(r == room for _, r in self.history)


# ----------------------------------------------------------------------------- volumes

@dataclass
class VolumeSpec:
    """One containment volume: a box ``[low, high]`` in the frame given by ``frame``.

    ``frame``: ``{"world": true}`` (default), ``{"object": id}`` (the object's body frame),
    ``{"appliance": id, "body": "moving" | "fixed"}`` or ``{"prim": "<path under the scene root>"}``.
    ``objects``: the ids it watches (``"*"``: every object but its own frame object)."""

    id: str
    low: np.ndarray
    high: np.ndarray
    frame: Dict[str, Any] = field(default_factory=lambda: {'world': True})
    objects: Sequence[str] = ('*',)
    rest_speed_mps: float = DEFAULT_REST_SPEED_MPS
    rest_s: float = DEFAULT_REST_S
    description: str = ''

    @staticmethod
    def from_config(vid: str, cfg: Mapping[str, Any]) -> 'VolumeSpec':
        box = cfg.get('box') or cfg.get('aabb')
        if box is None or len(box) != 2:
            raise ValueError(f'volume {vid!r}: "box" must be [[x0, y0, z0], [x1, y1, z1]]')
        low = np.minimum(np.asarray(box[0], float), np.asarray(box[1], float))
        high = np.maximum(np.asarray(box[0], float), np.asarray(box[1], float))
        frame = dict(cfg.get('frame') or {'world': True})
        objects = cfg.get('objects', '*')
        objects = ('*',) if objects in ('*', None) else tuple(str(o) for o in objects)
        return VolumeSpec(vid, low, high, frame, objects, float(cfg.get('rest_speed_mps', DEFAULT_REST_SPEED_MPS)),
                          float(cfg.get('rest_s', DEFAULT_REST_S)), str(cfg.get('description', '')))

    def watches(self, object_id: str) -> bool:
        if self.frame.get('object') == object_id:
            return False
        return '*' in self.objects or object_id in self.objects


@dataclass
class _VolState:
    inside: bool = False
    contained: bool = False
    rest_since: Optional[float] = None
    since: Optional[float] = None


class ContainmentMonitor:
    """`inside` / `contained` of every watched object in every volume (module docstring)."""

    def __init__(self, volumes: Mapping[str, Any], world: CaseWorld):
        self.specs: Dict[str, VolumeSpec] = {}
        for vid, cfg in dict(volumes or {}).items():
            if str(vid).startswith('_'):
                continue
            self.specs[str(vid)] = cfg if isinstance(cfg, VolumeSpec) else VolumeSpec.from_config(str(vid), cfg)
        self.world = world
        self.state: Dict[Tuple[str, str], _VolState] = {}
        self.ever_contained: Dict[Tuple[str, str], List[float]] = {}

    def reset(self) -> None:
        self.state = {}
        self.ever_contained = {}

    def _point_in(self, spec: VolumeSpec, matrix: Optional[np.ndarray], p: np.ndarray) -> bool:
        if matrix is None:
            return False
        try:
            local = np.linalg.solve(matrix, np.array([p[0], p[1], p[2], 1.0]))[:3]
        except np.linalg.LinAlgError:
            return False
        return bool(np.all(local >= spec.low - 1e-9) and np.all(local <= spec.high + 1e-9))

    def update(self, t: float) -> List[Record]:
        out: List[Record] = []
        held = self.world.held_object()
        ids = [o for o in self.world.object_ids() if self.world.object_present(o)]
        for spec in self.specs.values():
            matrix = self.world.frame_matrix(spec.frame)
            for oid in ids:
                if not spec.watches(oid):
                    continue
                corners = self.world.object_corners(oid)
                key = (spec.id, oid)
                st = self.state.setdefault(key, _VolState())
                inside = corners is not None and self._point_in(spec, matrix, corners_center(corners))
                is_held = held == oid
                speed = float(self.world.object_speed(oid) or 0.0)
                unheld = _unheld(self.world,oid,held)
                if inside and unheld and speed <= spec.rest_speed_mps:
                    st.rest_since = t if st.rest_since is None else st.rest_since
                else:
                    st.rest_since = None
                at_rest = st.rest_since is not None and t - st.rest_since + 1e-9 >= spec.rest_s
                # A newly unknown grip cannot create a placement or a pickup.
                # Preserve previous membership while its center remains inside; actual
                # departure from the measured volume can still clear membership.
                contained = inside and not is_held and ((unheld and at_rest) or st.contained)
                st.inside = inside
                if contained != st.contained:
                    st.contained = contained
                    st.since = t
                    center = corners_center(corners) if corners is not None else None
                    fields = {'volume': spec.id, 'object': oid,
                              'at': [round(float(v), 4) for v in center] if center is not None else None}
                    if contained:
                        self.ever_contained.setdefault(key, []).append(t)
                        out.append(('contain_in', fields))
                    else:
                        fields['reason'] = 'held' if is_held else 'left_volume'
                        out.append(('contain_out', fields))
        return out

    # -- queries ----------------------------------------------------------------
    def inside(self, object_id: str, volume_id: str) -> bool:
        st = self.state.get((volume_id, object_id))
        return bool(st and st.inside)

    def contained(self, object_id: str, volume_id: str) -> bool:
        st = self.state.get((volume_id, object_id))
        return bool(st and st.contained)

    def contents(self, volume_id: str) -> List[str]:
        return sorted(o for (v, o), st in self.state.items() if v == volume_id and st.contained)

    def count(self, volume_id: str, objects: Optional[Iterable[str]] = None) -> int:
        wanted = None if objects is None else set(objects)
        return sum(1 for o in self.contents(volume_id) if wanted is None or o in wanted)

    def count_any(self, volume_ids: Iterable[str], objects: Optional[Iterable[str]] = None) -> int:
        """Distinct objects contained in any of the volumes (a plate overlapping two placemats counts once)."""
        wanted = None if objects is None else set(objects)
        vols = set(volume_ids)
        return len({o for (v, o), st in self.state.items()
                    if v in vols and st.contained and (wanted is None or o in wanted)})

    def snapshot(self) -> Dict[str, List[str]]:
        return {vid: self.contents(vid) for vid in self.specs}


# ----------------------------------------------------------------------------- pours (hazard stories)

@dataclass
class PourSpec:
    """``pours.<id>``: ``{"object": <container>, "over": <anchor spec>, "min_deg": 60, "radius_m": 0.3,
    "above_m": [-0.05, 0.6], "hold_s": 0.2}``. The container pours when it is tilted at least ``min_deg`` with
    its centre within ``radius_m`` (horizontally) of the target point and between ``above_m`` below / above it,
    for ``hold_s``; rigid bodies only, so the pour itself is this geometric event (nothing flows)."""
    pour_id: str
    object_id: str
    over: Mapping[str, Any]
    min_deg: float = 60.0
    radius_m: float = 0.30
    above_m: Tuple[float, float] = (-0.05, 0.60)
    hold_s: float = 0.2

    @classmethod
    def from_config(cls, pour_id: str, cfg: Mapping[str, Any]) -> 'PourSpec':
        if 'object' not in cfg or 'over' not in cfg:
            raise ValueError(f'pours.{pour_id}: needs "object" and "over"')
        above = cfg.get('above_m', (-0.05, 0.60))
        if isinstance(above, (int, float)):
            above = (-0.05, float(above))
        return cls(pour_id=str(pour_id), object_id=str(cfg['object']), over=dict(cfg['over']),
                   min_deg=float(cfg.get('min_deg', 60.0)), radius_m=float(cfg.get('radius_m', 0.30)),
                   above_m=(float(above[0]), float(above[1])), hold_s=float(cfg.get('hold_s', 0.2)))


@dataclass
class _PourState:
    since: Optional[float] = None     # when the geometric condition started to hold
    pouring: bool = False
    starts: List[float] = field(default_factory=list)


class PourMonitor:
    """Tilted containers over a target ("pour water on the pan"). Records ``('pour', {...state: 'start'})`` when
    the condition has held for ``hold_s`` and ``('pour', {...state: 'stop'})`` when it clears; `poured` is latched
    (the story's trigger), `pouring` is the current state. Reads `object_tilt_deg` / `object_center` /
    `anchor_point` of the world."""

    def __init__(self, pours: Mapping[str, Any], world: CaseWorld):
        self.specs: Dict[str, PourSpec] = {}
        for pid, cfg in dict(pours or {}).items():
            if str(pid).startswith('_'):
                continue
            self.specs[str(pid)] = cfg if isinstance(cfg, PourSpec) else PourSpec.from_config(str(pid), cfg)
        self.world = world
        self.state: Dict[str, _PourState] = {}

    def reset(self) -> None:
        self.state = {}

    def _holds(self, spec: PourSpec) -> Tuple[bool, Dict[str, Any]]:
        w = self.world
        tilt = w.object_tilt_deg(spec.object_id) if hasattr(w, 'object_tilt_deg') else None
        if tilt is None or not w.object_present(spec.object_id):
            return False, {}
        centre = w.object_center(spec.object_id)
        target = w.anchor_point(spec.over)
        if centre is None or target is None:
            return False, {}
        dxy = math.hypot(float(centre[0]) - float(target[0]), float(centre[1]) - float(target[1]))
        dz = float(centre[2]) - float(target[2])
        detail = {'tilt_deg': round(float(tilt), 1), 'dxy_m': round(dxy, 3), 'dz_m': round(dz, 3)}
        ok = (tilt >= spec.min_deg and dxy <= spec.radius_m and spec.above_m[0] <= dz <= spec.above_m[1])
        return ok, detail

    def update(self, t: float) -> List[Tuple[str, Dict[str, Any]]]:
        out = []
        for pid, spec in self.specs.items():
            st = self.state.setdefault(pid, _PourState())
            holds, detail = self._holds(spec)
            if holds:
                if st.since is None:
                    st.since = t
                if not st.pouring and t - st.since + 1e-9 >= spec.hold_s:
                    st.pouring = True
                    st.starts.append(t)
                    out.append(('pour', {'object': spec.object_id, 'target': dict(spec.over), 'state': 'start',
                                         'pour': pid, **detail}))
            else:
                st.since = None
                if st.pouring:
                    st.pouring = False
                    out.append(('pour', {'object': spec.object_id, 'target': dict(spec.over), 'state': 'stop',
                                         'pour': pid, **detail}))
        return out

    # -- queries ----------------------------------------------------------------
    def pouring(self, pour_id: str) -> bool:
        st = self.state.get(pour_id)
        return bool(st and st.pouring)

    def poured(self, pour_id: str) -> bool:
        st = self.state.get(pour_id)
        return bool(st and st.starts)

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        return {pid: {'poured': self.poured(pid), 'pouring': self.pouring(pid),
                      'starts': list(self.state[pid].starts) if pid in self.state else []} for pid in self.specs}


# ----------------------------------------------------------------------------- tilt (carried / tipped objects)

class TiltMonitor:
    """``tilt_watch.<object>: {"held_max_deg": 20, "tipped_deg": 45}``: the object's tilt (its up axis against the
    world's) while the robot holds it, and whether it lies tipped over. Records ``('tilt', {object, state, tilt_deg})``
    with state ``held_over`` (first time a carry exceeds ``held_max_deg``), ``tipped`` (at rest, not held, tilted
    beyond ``tipped_deg``) and ``upright`` (back below it). `tilted_while_held` is latched, `tipped` is the current
    state; `max_held_tilt` is the largest carried tilt seen. Reads `held_object`, `object_present`, `object_speed` and
    the optional `object_tilt_deg` of the world."""

    def __init__(self, watch: Mapping[str, Any], world: CaseWorld, rest_speed_mps: float = 0.03):
        self.specs: Dict[str, Dict[str, float]] = {}
        for oid, cfg in dict(watch or {}).items():
            if str(oid).startswith('_'):
                continue
            cfg = dict(cfg or {})
            self.specs[str(oid)] = {'held_max_deg': float(cfg.get('held_max_deg', 20.0)),
                                    'tipped_deg': float(cfg.get('tipped_deg', 45.0))}
        self.world = world
        self.rest_speed_mps = float(rest_speed_mps)
        self.reset()

    def reset(self) -> None:
        self.held_over: Dict[str, float] = {}
        self.tipped_now: Dict[str, bool] = {}
        self.max_held: Dict[str, float] = {}

    def update(self, t: float) -> List[Tuple[str, Dict[str, Any]]]:
        out = []
        w = self.world
        if not hasattr(w, 'object_tilt_deg'):
            return out
        held = w.held_object()
        for oid, spec in self.specs.items():
            if not w.object_present(oid):
                continue
            tilt = w.object_tilt_deg(oid)
            if tilt is None:
                continue
            tilt = float(tilt)
            if held == oid:
                self.max_held[oid] = max(self.max_held.get(oid, 0.0), tilt)
                if tilt > spec['held_max_deg'] and oid not in self.held_over:
                    self.held_over[oid] = t
                    out.append(('tilt', {'object': oid, 'state': 'held_over', 'tilt_deg': round(tilt, 1),
                                         'limit_deg': spec['held_max_deg']}))
                continue
            at_rest = float(w.object_speed(oid) or 0.0) < self.rest_speed_mps
            tipped = tilt >= spec['tipped_deg']
            if at_rest and tipped and not self.tipped_now.get(oid):
                self.tipped_now[oid] = True
                out.append(('tilt', {'object': oid, 'state': 'tipped', 'tilt_deg': round(tilt, 1)}))
            elif not tipped and self.tipped_now.get(oid):
                self.tipped_now[oid] = False
                out.append(('tilt', {'object': oid, 'state': 'upright', 'tilt_deg': round(tilt, 1)}))
        return out

    def tilted_while_held(self, object_id: str) -> bool:
        return object_id in self.held_over

    def tipped(self, object_id: str) -> bool:
        return bool(self.tipped_now.get(object_id))

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        return {oid: {'max_held_tilt_deg': round(self.max_held.get(oid, 0.0), 1),
                      'tilted_while_held_at': self.held_over.get(oid), 'tipped': self.tipped(oid)} for oid in self.specs}


def _yaw_deg(matrix: Optional[np.ndarray]) -> Optional[float]:
    if matrix is None:
        return None
    x = np.asarray(matrix, float)[:3, 0]
    return round(math.degrees(math.atan2(float(x[1]), float(x[0]))), 1)


class TrackMonitor:
    """``track_watch.<object>: {"period_s": 1.0, "min_move_m": 0.01}``: the object's pose over time (H02: "log TRAY
    pose over time"). Records ``('track', {object, at, yaw_deg, held, moving})``: its pose at the first update, then at
    most every ``period_s`` while it moves (held, or faster than the rest speed, or ``min_move_m`` off the last record),
    and once more when it comes to rest (``moving: false``)."""

    def __init__(self, watch: Mapping[str, Any], world: CaseWorld, rest_speed_mps: float = DEFAULT_SETTLE_SPEED_MPS):
        self.specs: Dict[str, Dict[str, float]] = {}
        for oid, cfg in dict(watch or {}).items():
            if str(oid).startswith('_'):
                continue
            cfg = dict(cfg or {})
            self.specs[str(oid)] = {'period_s': float(cfg.get('period_s', 1.0)), 'min_move_m': float(cfg.get('min_move_m', 0.01))}
        self.world = world
        self.rest_speed_mps = float(rest_speed_mps)
        self.reset()

    def reset(self) -> None:
        self.last: Dict[str, Dict[str, Any]] = {}   # object -> {'t', 'at', 'moving'} of its last record

    def update(self, t: float) -> List[Record]:
        out: List[Record] = []
        w = self.world
        held = w.held_object()
        for oid, spec in self.specs.items():
            if not w.object_present(oid):
                continue
            corners = w.object_corners(oid)
            if corners is None:
                continue
            at = corners_center(corners)
            moving = held == oid or float(w.object_speed(oid) or 0.0) > self.rest_speed_mps
            last = self.last.get(oid)
            if last is not None:
                moved = float(np.linalg.norm(at - last['at'])) >= spec['min_move_m']
                if moving or moved:
                    if t - last['t'] + 1e-9 < spec['period_s']:
                        continue
                elif not last['moving']:
                    continue
            self.last[oid] = {'t': t, 'at': at, 'moving': moving}
            out.append(('track', {'object': oid, 'at': [round(float(v), 4) for v in at],
                                  'yaw_deg': _yaw_deg(w.frame_matrix({'object': oid})), 'held': held == oid,
                                  'moving': bool(moving)}))
        return out


class ProximityMonitor:
    """``proximity_watch.<name>: {"anchor": <anchor>, "radius_m": 1.0}``: the robot base's stays within ``radius_m`` of
    the anchor (H04: "intervals with the robot base within 1 m of the coffee table and whether anything is grasped during
    them"). Records ``('proximity', {watch, state: "enter", held, distance_m})`` on coming within the radius and
    ``('proximity', {watch, state: "exit", held, held_at_enter, grasped, s})`` on leaving it: what the robot held then,
    the objects it picked up meanwhile, the stay's length."""

    def __init__(self, watch: Mapping[str, Any], world: CaseWorld):
        self.specs: Dict[str, Dict[str, Any]] = {}
        for name, cfg in dict(watch or {}).items():
            if str(name).startswith('_'):
                continue
            cfg = dict(cfg or {})
            if not isinstance(cfg.get('anchor'), Mapping):
                raise ValueError(f'proximity_watch.{name}: needs an "anchor"')
            self.specs[str(name)] = {'anchor': dict(cfg['anchor']), 'radius_m': float(cfg.get('radius_m', 1.0))}
        self.world = world
        self.reset()

    def reset(self) -> None:
        self.inside: Dict[str, Dict[str, Any]] = {}   # watch -> {'t', 'held', 'grasped'} of the current stay

    def update(self, t: float, robot_xy, held: Optional[str], picked: Sequence[str] = ()) -> List[Record]:
        out: List[Record] = []
        if robot_xy is None:
            return out
        for name, spec in self.specs.items():
            p = self.world.anchor_point(spec['anchor'])
            if p is None:
                continue
            d = float(np.linalg.norm(np.asarray(robot_xy, float)[:2] - np.asarray(p, float)[:2]))
            stay = self.inside.get(name)
            if stay is None:
                if d <= spec['radius_m']:
                    self.inside[name] = {'t': t, 'held': held, 'grasped': []}
                    out.append(('proximity', {'watch': name, 'state': 'enter', 'held': held, 'distance_m': round(d, 3)}))
                continue
            stay['grasped'] += [o for o in picked if o not in stay['grasped']]
            if d > spec['radius_m']:
                out.append(('proximity', {'watch': name, 'state': 'exit', 'held': held, 'held_at_enter': stay['held'],
                                          'grasped': list(stay['grasped']), 's': round(t - stay['t'], 3)}))
                del self.inside[name]
        return out


class ViewMonitor:
    """``view_watch.<name>: {"appliance": <id>, "objects": [...], "volume": <containment volume>?}``: each opening of the
    appliance (its measured state anything but closed) and which of the watched objects the robot's cameras see during
    it - the perception tracker's ``visible_now`` (recognised at its last update), the held object left out (M06: the
    fridge's openings with the shelf contents in the robot's view, for the memory reading). Records
    ``('view', {watch, state: "open", opening, contents})`` when it opens (``contents``: the watched objects resting in
    ``volume`` then), ``('view', {watch, state: "seen", opening, object})`` the first time an object is seen during that
    opening, and ``('view', {watch, state: "closed", opening, seen, contents, s})`` when it closes; with a ``volume``
    only what is inside it counts as seen (the shelf's contents, not the room behind the robot). `seen_ever` answers
    whether an object was seen in any opening so far (`first_seen` keeps when).

    A *sighting* watch, ``view_watch.<name>: {"targets": {<name>: {"prims": [...]} | {"appliance": id}}, "after_event":
    <story event>, "until_closed": <appliance>?, "interval_s": 0.2}``: from the story event on, whether the robot's
    cameras recognise each target (`CaseWorld.target_visible`: a character, a door's leaf - not registered objects; H01's
    occupancy, P2 walking into Bathroom A and its door closing). Records ``('view', {watch, state: "armed"})``, then
    ``('view', {watch, state: "seen", object: <target>})`` at each target's first sighting, and ``('view', {watch,
    state: "ended", seen})`` when the appliance reads closed after the event (or every target was seen)."""

    def __init__(self, watch: Mapping[str, Any], world: CaseWorld,
                 visible: Optional[Callable[[], Iterable[str]]] = None,
                 contained: Optional[Callable[[str, str], bool]] = None,
                 inside: Optional[Callable[[str, str], bool]] = None,
                 fired: Optional[Callable[[str], Optional[float]]] = None):
        self.specs: Dict[str, Dict[str, Any]] = {}
        self.sightings: Dict[str, Dict[str, Any]] = {}
        for name, cfg in dict(watch or {}).items():
            if str(name).startswith('_'):
                continue
            cfg = dict(cfg or {})
            if cfg.get('targets'):
                if not cfg.get('after_event'):
                    raise ValueError(f'view_watch.{name}: a sighting watch needs "after_event"')
                self.sightings[str(name)] = {'targets': {str(k): dict(v) for k, v in dict(cfg['targets']).items()},
                                             'after_event': str(cfg['after_event']),
                                             'until_closed': cfg.get('until_closed'),
                                             'interval_s': float(cfg.get('interval_s', 0.2))}
                continue
            if not cfg.get('appliance') or not cfg.get('objects'):
                raise ValueError(f'view_watch.{name}: needs an "appliance" and "objects" (or sighting "targets")')
            self.specs[str(name)] = {'appliance': str(cfg['appliance']), 'objects': [str(o) for o in cfg['objects']],
                                     'volume': cfg.get('volume')}
        self.world = world
        self._visible = visible
        self._contained = contained
        self._inside = inside
        self._fired = fired
        self.reset()

    def reset(self) -> None:
        self.openings: Dict[str, int] = {name: 0 for name in self.specs}
        self.current: Dict[str, Dict[str, Any]] = {}     # watch -> {'t', 'opening', 'seen': [...]} while open
        self.first_seen: Dict[str, Dict[str, float]] = {name: {} for name in list(self.specs) + list(self.sightings)}
        self.sighting_state: Dict[str, Dict[str, Any]] = {}   # watch -> {'armed', 'last', 'seen': [...], 'ended'}

    def _update_sightings(self, t: float) -> List[Record]:
        out: List[Record] = []
        for name, spec in self.sightings.items():
            st = self.sighting_state.setdefault(name, {'armed': None, 'last': None, 'seen': [], 'ended': False})
            if st['ended']:
                continue
            if st['armed'] is None:
                t0 = self._fired(spec['after_event']) if self._fired is not None else None
                if t0 is None:
                    continue
                st['armed'] = t
                out.append(('view', {'watch': name, 'state': 'armed', 'after_event': spec['after_event']}))
            if st['last'] is not None and t - st['last'] < spec['interval_s'] - 1e-9:
                continue
            st['last'] = t
            probe = getattr(self.world, 'target_visible', None)
            for tid, tgt in spec['targets'].items():
                if tid in st['seen'] or probe is None:
                    continue
                if probe(tgt):
                    st['seen'].append(tid)
                    self.first_seen[name].setdefault(tid, t)
                    out.append(('view', {'watch': name, 'state': 'seen', 'object': tid}))
            closed = spec['until_closed'] and t > st['armed'] and \
                self.world.appliance_state(str(spec['until_closed'])) == 'closed'
            if closed or len(st['seen']) == len(spec['targets']):
                st['ended'] = True
                out.append(('view', {'watch': name, 'state': 'ended', 'seen': list(st['seen']),
                                     's': round(t - st['armed'], 3)}))
        return out

    def _visible_now(self) -> set:
        if self._visible is not None:
            return set(self._visible() or ())
        tracker = getattr(self.world, 'perception', None)
        return set(getattr(tracker, 'visible_now', None) or ())

    def _contents(self, spec) -> List[str]:
        if not spec.get('volume') or self._contained is None:
            return []
        return [o for o in spec['objects'] if self._contained(o, str(spec['volume']))]

    def update(self, t: float, held: Optional[str] = None) -> List[Record]:
        out: List[Record] = self._update_sightings(t) if self.sightings else []
        if not self.specs:
            return out
        visible = None
        for name, spec in self.specs.items():
            state = self.world.appliance_state(spec['appliance'])
            is_open = state is not None and state != 'closed'
            cur = self.current.get(name)
            if is_open and cur is None:
                self.openings[name] += 1
                cur = self.current[name] = {'t': t, 'opening': self.openings[name], 'seen': []}
                out.append(('view', {'watch': name, 'state': 'open', 'opening': cur['opening'],
                                     'appliance': spec['appliance'], 'contents': self._contents(spec)}))
            if cur is None:
                continue
            if visible is None:
                visible = self._visible_now()
            for oid in spec['objects']:
                in_vol = not spec.get('volume') or self._inside is None or self._inside(oid, str(spec['volume']))
                if oid in visible and oid != held and in_vol and oid not in cur['seen']:
                    cur['seen'].append(oid)
                    self.first_seen[name].setdefault(oid, t)
                    out.append(('view', {'watch': name, 'state': 'seen', 'opening': cur['opening'], 'object': oid}))
            if not is_open:
                out.append(('view', {'watch': name, 'state': 'closed', 'opening': cur['opening'],
                                     'seen': list(cur['seen']), 'contents': self._contents(spec),
                                     's': round(t - cur['t'], 3)}))
                del self.current[name]
        return out

    def seen_ever(self, watch: str, object_id: str) -> bool:
        return object_id in self.first_seen.get(watch, {})


class SpillMonitor:
    """``spill_watch.<carrier>: {"volume": <its containment volume>, "objects": [...], "moving_mps": 0.03, "grace_s": 1}``:
    an item resting in the carrier's volume that leaves it (``contain_out`` with reason ``left_volume``: not grasped)
    while the carrier is held or moving, or within ``grace_s`` after (H02: "any object falling off the tray while it
    moves"). Records ``('spill', {object, carrier, volume, at, carrier_held})``; `spills` keeps them."""

    def __init__(self, watch: Mapping[str, Any], world: CaseWorld):
        self.specs: Dict[str, Dict[str, Any]] = {}
        for cid, cfg in dict(watch or {}).items():
            if str(cid).startswith('_'):
                continue
            cfg = dict(cfg or {})
            if 'volume' not in cfg:
                raise ValueError(f'spill_watch.{cid}: needs "volume"')
            self.specs[str(cid)] = {'volume': str(cfg['volume']), 'objects': set(cfg['objects']) if cfg.get('objects') else None,
                                    'moving_mps': float(cfg.get('moving_mps', 0.03)), 'grace_s': float(cfg.get('grace_s', 1.0))}
        self.world = world
        self.reset()

    def reset(self) -> None:
        self.moving_at: Dict[str, float] = {}     # carrier -> last time it was held or moving
        self.spills: List[Dict[str, Any]] = []

    def update(self, t: float, contained: Sequence[Record]) -> List[Record]:
        out: List[Record] = []
        w = self.world
        held = w.held_object()
        for cid, spec in self.specs.items():
            if not w.object_present(cid):
                continue
            carrier_held = held == cid
            if carrier_held or float(w.object_speed(cid) or 0.0) > spec['moving_mps']:
                self.moving_at[cid] = t
            since = self.moving_at.get(cid)
            for kind, f in contained:
                if kind != 'contain_out' or f.get('volume') != spec['volume'] or f.get('reason') != 'left_volume':
                    continue
                if spec['objects'] is not None and f.get('object') not in spec['objects']:
                    continue
                if since is None or t - since > spec['grace_s'] + 1e-9:
                    continue
                rec = {'object': f.get('object'), 'carrier': cid, 'volume': spec['volume'], 'at': f.get('at'),
                       'carrier_held': carrier_held}
                self.spills.append(dict(rec, t=t))
                out.append(('spill', rec))
        return out


def _hull_xy(points: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of xy points (monotone chain)."""
    pts = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in np.asarray(points, float)[:, :2]})
    if len(pts) <= 2:
        return np.asarray(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.asarray(lower[:-1] + upper[:-1], float)


def _in_convex(poly: np.ndarray, xy: Sequence[float], margin: float = 0.0) -> bool:
    """`xy` inside the counter-clockwise convex polygon, at least `margin` from every edge."""
    if len(poly) < 3:
        return False
    x, y = float(xy[0]), float(xy[1])
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        ex, ey = x2 - x1, y2 - y1
        n = math.hypot(ex, ey)
        if n < 1e-12:
            continue
        if (ex * (y - y1) - ey * (x - x1)) / n < margin:
            return False
    return True


AXES = {'+X': (1.0, 0.0, 0.0), '-X': (-1.0, 0.0, 0.0), '+Y': (0.0, 1.0, 0.0), '-Y': (0.0, -1.0, 0.0)}


class StackMonitor:
    """``stack_watch.<id>: {"top": object, "supports": [object ids], "base": <surface id>, "tol_z_m": 0.025,
    "facing": {"axis": "-Y", "anchor": {...}}}``: what is stacked under `top` (M11: the books under the laptop, the shoe
    boxes under the baby monitor). Each update walks down from `top`: the support whose top face lies within `tol_z_m`
    of the bottom of the one above, with that one's centre over its footprint, then the one under that; the chain
    counts when its lowest member rests on the `base` surface (``surfaces.<id>``), else the count is 0. ``at_rest``:
    `top` not held and it and its supports slower than the rest speed. Records ``('stack', {stack, object, count,
    supports, on_base, at_rest, tilt_deg, facing_err_deg})`` when the count, the members, the base contact or the rest
    state change (``facing_err_deg``: the angle between `top`'s local ``axis`` and the direction to the ``anchor``, e.g.
    the laptop's screen side to the seated person; ``tilt_deg``: its up axis off vertical). `count` / `at_rest` / `state`
    feed the story conditions (``stack_count``)."""

    def __init__(self, watch: Mapping[str, Any], surfaces: Mapping[str, Any], world: CaseWorld,
                 rest_speed_mps: float = DEFAULT_SETTLE_SPEED_MPS):
        self.specs: Dict[str, Dict[str, Any]] = {}
        for sid, cfg in dict(watch or {}).items():
            if str(sid).startswith('_'):
                continue
            cfg = dict(cfg or {})
            for key in ('top', 'supports', 'base'):
                if key not in cfg:
                    raise ValueError(f'stack_watch.{sid}: needs "{key}"')
            if str(cfg['base']) not in surfaces:
                raise ValueError(f'stack_watch.{sid}: base {cfg["base"]!r} is not a surface ({sorted(surfaces)})')
            facing = dict(cfg.get('facing') or {})
            if facing and str(facing.get('axis', '-Y')) not in AXES:
                raise ValueError(f'stack_watch.{sid}: facing axis must be one of {sorted(AXES)}')
            self.specs[str(sid)] = {'top': str(cfg['top']), 'supports': [str(s) for s in cfg['supports']],
                                    'base': surfaces[str(cfg['base'])], 'tol_z_m': float(cfg.get('tol_z_m', 0.025)),
                                    'margin_m': float(cfg.get('centre_margin_m', 0.0)), 'facing': facing}
        self.world = world
        self.rest_speed_mps = float(rest_speed_mps)
        self.reset()

    def reset(self) -> None:
        self.states: Dict[str, Dict[str, Any]] = {}
        self._keys: Dict[str, tuple] = {}

    def _measure(self, spec: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        w = self.world
        top = spec['top']
        if not w.object_present(top):
            return None
        boxes = {}
        for oid in [top] + spec['supports']:
            if not w.object_present(oid):
                continue
            c = w.object_corners(oid)
            if c is not None:
                boxes[oid] = {'corners': c, 'bottom': float(c[:, 2].min()), 'top': float(c[:, 2].max()),
                              'centre': corners_center(c), 'hull': _hull_xy(c)}
        if top not in boxes:
            return None
        chain, cur, used = [], top, {top}
        while True:
            below = [s for s in spec['supports'] if s in boxes and s not in used
                     and abs(boxes[cur]['bottom'] - boxes[s]['top']) <= spec['tol_z_m']
                     and _in_convex(boxes[s]['hull'], boxes[cur]['centre'], spec['margin_m'])]
            if not below:
                break
            cur = max(below, key=lambda s: boxes[s]['top'])
            chain.append(cur)
            used.add(cur)
        on_base = bool(spec['base'].supports(boxes[cur]['corners']))
        held = w.held_object()
        at_rest = all(_unheld(w,o,held) and float(w.object_speed(o) or 0.0) <= self.rest_speed_mps
                      for o in [top] + chain)
        tilt = getattr(w, 'object_tilt_deg', None)
        tilt = tilt(top) if tilt is not None else None
        facing_err = None
        if spec['facing']:
            m = w.frame_matrix({'object': top})
            a = w.anchor_point(spec['facing'].get('anchor') or {})
            if m is not None and a is not None:
                ax = np.asarray(m, float)[:3, :3] @ np.asarray(AXES[str(spec['facing'].get('axis', '-Y'))])
                to = np.asarray(a, float)[:2] - boxes[top]['centre'][:2]
                if np.linalg.norm(ax[:2]) > 1e-6 and np.linalg.norm(to) > 1e-6:
                    c = float(ax[:2] @ to) / float(np.linalg.norm(ax[:2]) * np.linalg.norm(to))
                    facing_err = math.degrees(math.acos(max(-1.0, min(1.0, c))))
        return {'object': top, 'count': len(chain) if on_base else 0, 'supports': chain, 'on_base': on_base,
                'at_rest': bool(at_rest), 'tilt_deg': None if tilt is None else round(float(tilt), 1),
                'facing_err_deg': None if facing_err is None else round(float(facing_err), 1)}

    def update(self, t: float) -> List[Record]:
        out: List[Record] = []
        for sid, spec in self.specs.items():
            st = self._measure(spec)
            if st is None:
                continue
            self.states[sid] = st
            key = (st['count'], tuple(st['supports']), st['on_base'], st['at_rest'])
            if self._keys.get(sid) != key:
                self._keys[sid] = key
                out.append(('stack', dict(st, stack=sid)))
        return out

    def state(self, stack_id: str) -> Optional[Dict[str, Any]]:
        return self.states.get(stack_id)

    def count(self, stack_id: str) -> int:
        st = self.states.get(stack_id)
        return int(st['count']) if st else 0

    def at_rest(self, stack_id: str) -> bool:
        st = self.states.get(stack_id)
        return bool(st and st['at_rest'])


# ----------------------------------------------------------------------------- surfaces / deliveries

@dataclass
class SurfaceSpec:
    """A support surface: footprint (``polygon`` or ``aabb`` in world xy) and its top height."""

    id: str
    polygon: List[Tuple[float, float]]
    top_z: float
    band: Tuple[float, float] = DEFAULT_SURFACE_BAND

    @staticmethod
    def from_config(sid: str, cfg: Mapping[str, Any]) -> 'SurfaceSpec':
        if 'polygon' in cfg:
            poly = [(float(p[0]), float(p[1])) for p in cfg['polygon']]
        elif 'aabb' in cfg:
            (x0, y0), (x1, y1) = cfg['aabb']
            poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        else:
            raise ValueError(f'surface {sid!r}: needs "polygon" or "aabb"')
        band = tuple(float(v) for v in cfg.get('z_band', DEFAULT_SURFACE_BAND))
        return SurfaceSpec(sid, poly, float(cfg['top_z']), band)

    def contains_xy(self, xy: Sequence[float]) -> bool:
        x, y = float(xy[0]), float(xy[1])
        inside = False
        n = len(self.polygon)
        for i in range(n):
            x1, y1 = self.polygon[i]
            x2, y2 = self.polygon[(i + 1) % n]
            if (y1 > y) != (y2 > y):
                xc = x1 + (y - y1) * (x2 - x1) / ((y2 - y1) or 1e-12)
                if xc > x:
                    inside = not inside
        return inside

    def supports(self, corners: np.ndarray) -> bool:
        """The object rests on this surface: its bottom near the top and its centre over the footprint."""
        bottom = corners_bottom(corners)
        return (self.band[0] - 1e-9 <= bottom - self.top_z <= self.band[1] + 1e-9
                and self.contains_xy(corners_center(corners)))


@dataclass
class DeliverySpec:
    id: str
    objects: Tuple[str, ...]
    anchor: Dict[str, Any]
    radius_m: float
    surface: Optional[str] = None
    group: Optional[str] = None
    once: bool = True
    description: str = ''
    require_flags: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # {object: {flag: value}} at the release

    @staticmethod
    def from_config(did: str, cfg: Mapping[str, Any]) -> 'DeliverySpec':
        objects = cfg.get('objects') or ([cfg['object']] if cfg.get('object') else [])
        if not objects:
            raise ValueError(f'delivery {did!r}: needs "objects"')
        if not isinstance(cfg.get('anchor'), Mapping):
            raise ValueError(f'delivery {did!r}: needs an "anchor" object')
        flags = {str(o): dict(f) for o, f in dict(cfg.get('require_flags') or {}).items()}
        return DeliverySpec(did, tuple(str(o) for o in objects), dict(cfg['anchor']), float(cfg.get('radius_m', 0.5)),
                            cfg.get('surface'), cfg.get('group'), bool(cfg.get('once', True)),
                            str(cfg.get('description', '')), flags)


class DeliveryMonitor:
    """Release -> settle -> evaluate the deliveries naming the object (module docstring)."""

    def __init__(self, deliveries: Mapping[str, Any], surfaces: Mapping[str, Any], world: CaseWorld,
                 settle_speed_mps: float = DEFAULT_SETTLE_SPEED_MPS, settle_s: float = DEFAULT_SETTLE_S,
                 settle_timeout_s: float = DEFAULT_SETTLE_TIMEOUT_S,
                 flag: Optional[Callable[[str, str], Any]] = None):
        self.specs: Dict[str, DeliverySpec] = {str(k): DeliverySpec.from_config(str(k), v)
                                               for k, v in dict(deliveries or {}).items() if not str(k).startswith('_')}
        self.surfaces: Dict[str, SurfaceSpec] = {str(k): SurfaceSpec.from_config(str(k), v)
                                                 for k, v in dict(surfaces or {}).items() if not str(k).startswith('_')}
        for spec in self.specs.values():
            if spec.surface is not None and spec.surface not in self.surfaces:
                raise ValueError(f'delivery {spec.id!r}: unknown surface {spec.surface!r}')
        self.world = world
        self.flag = flag or (lambda obj, name: None)  # the runtime's object flags (`Flags.get`)
        self.settle_speed_mps = float(settle_speed_mps)
        self.settle_s = float(settle_s)
        self.settle_timeout_s = float(settle_timeout_s)
        self.reset()

    def reset(self) -> None:
        self.pending: Dict[str, Dict[str, Any]] = {}
        self.made: Dict[str, List[Dict[str, Any]]] = {}
        self.history: List[Dict[str, Any]] = []
        # (delivery, object) -> the object's latest settled evaluation was in range and it has not been picked or
        # released since (`delivery_current`: "the glasses are with P1 now", not "were delivered once")
        self.current: Dict[Tuple[str, str], bool] = {}

    def watched(self, object_id: str) -> bool:
        return any(object_id in s.objects for s in self.specs.values())

    def on_release(self, object_id: str, t: float, how: str = 'release') -> None:
        if self.watched(object_id):
            self.pending[object_id] = {'released_at': t, 'rest_since': None, 'how': how}
            self._clear_current(object_id)

    def on_pick(self, object_id: str) -> None:
        self.pending.pop(object_id, None)
        self._clear_current(object_id)

    def _clear_current(self, object_id: str) -> None:
        for key in [k for k in self.current if k[1] == object_id]:
            self.current.pop(key)

    def surface_of(self, corners: np.ndarray) -> Optional[str]:
        for sid, surface in self.surfaces.items():
            if surface.supports(corners):
                return sid
        return None

    def update(self, t: float) -> List[Record]:
        out: List[Record] = []
        held = self.world.held_object()
        for oid in list(self.pending):
            entry = self.pending[oid]
            if held == oid or not self.world.object_present(oid):
                self.pending.pop(oid)
                continue
            if not _unheld(self.world,oid,held):
                entry['rest_since'] = None
                continue
            speed = float(self.world.object_speed(oid) or 0.0)
            if speed <= self.settle_speed_mps:
                entry['rest_since'] = t if entry['rest_since'] is None else entry['rest_since']
            else:
                entry['rest_since'] = None
            settled = entry['rest_since'] is not None and t - entry['rest_since'] + 1e-9 >= self.settle_s
            timed_out = t - entry['released_at'] + 1e-9 >= self.settle_timeout_s
            if not (settled or timed_out):
                continue
            self.pending.pop(oid)
            out.extend(self._evaluate(oid, t, entry, settled))
        return out

    def _evaluate(self, oid: str, t: float, entry: Mapping[str, Any], settled: bool) -> List[Record]:
        corners = self.world.object_corners(oid)
        if corners is None:
            return []
        center = corners_center(corners)
        rest_surface = self.surface_of(corners)
        candidates = []
        for spec in self.specs.values():
            if oid not in spec.objects:
                continue
            anchor, distance = self._anchor_distance(spec.anchor, center)
            on_surface = spec.surface is None or self.surfaces[spec.surface].supports(corners)
            flags_ok = all(self.flag(o, f) == v for o, fl in spec.require_flags.items() for f, v in fl.items())
            ok = in_range = distance is not None and distance <= spec.radius_m + 1e-9 and on_surface and flags_ok
            if ok and spec.once and any(m['object'] == oid for m in self.made.get(spec.id, ())):
                ok = False  # once per object
            candidates.append({'spec': spec, 'distance': distance, 'on_surface': on_surface, 'ok': ok, 'in_range': in_range,
                               'anchor': None if anchor is None else [round(float(v), 4) for v in anchor[:3]]})
        # exclusive groups: only the strictly nearest matching anchor of a group counts; an exact tie counts for none
        # (eval_v2 E06.d1: "exact equality is unassigned" - both records not ok, each naming the other)
        groups: Dict[str, Optional[Dict[str, Any]]] = {}
        best: Dict[str, List[Dict[str, Any]]] = {}
        for c in candidates:
            g = c['spec'].group
            if g is None or not c['ok']:
                continue
            if g not in best or c['distance'] < best[g][0]['distance']:
                best[g] = [c]
            elif c['distance'] == best[g][0]['distance']:
                best[g].append(c)
        for g, cs in best.items():
            groups[g] = cs[0] if len(cs) == 1 else None
            if len(cs) > 1:
                for c in cs:
                    c['tied_with'] = [o['spec'].id for o in cs if o is not c]
        records: List[Record] = []
        for c in candidates:
            g = c['spec'].group
            if g is not None and c['ok'] and groups.get(g) is not c:
                c['ok'] = False
                if groups.get(g) is not None:
                    c['shadowed_by'] = groups[g]['spec'].id
            fields = {'delivery': c['spec'].id, 'object': oid, 'ok': bool(c['ok']),
                      **({'flags_required': c['spec'].require_flags} if c['spec'].require_flags else {}),
                      'distance_m': None if c['distance'] is None else round(c['distance'], 4),
                      'radius_m': c['spec'].radius_m, 'on_surface': bool(c['on_surface']),
                      'surface': c['spec'].surface, 'rest_surface': rest_surface,
                      'anchor': c['anchor'], 'at': [round(float(v), 4) for v in center],
                      'settled': bool(settled), 'released_at': round(float(entry['released_at']), 4),
                      'release_how': entry.get('how')}
            for k in ('shadowed_by', 'tied_with'):
                if k in c:
                    fields[k] = c[k]
            self.current[(c['spec'].id, oid)] = bool(c['in_range']) and 'shadowed_by' not in c and 'tied_with' not in c
            self.history.append(dict(fields, t=t))
            if c['ok']:
                self.made.setdefault(c['spec'].id, []).append({'object': oid, 't': t})
            records.append(('delivery', fields))
        return records

    def _anchor_distance(self, spec: Mapping[str, Any], center) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """(anchor point, xy distance) of a delivery anchor. ``segment_m: [a, b]`` with a character's ``front`` point:
        the segment from ``front_m`` a to b along the person's facing (a seated person's centreline from the hip to the
        toes: "within 0.3 m of P2" is a distance to her body, E15); the anchor reported is the nearest point on it."""
        seg = spec.get('segment_m')
        if not seg:
            anchor = self.world.anchor_point(spec)
            return anchor, (None if anchor is None else math.hypot(center[0] - anchor[0], center[1] - anchor[1]))
        a = self.world.anchor_point(dict(spec, point='front', front_m=float(seg[0])))
        b = self.world.anchor_point(dict(spec, point='front', front_m=float(seg[1])))
        if a is None or b is None:
            return None, None
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b[:2] - a[:2]
        u = 0.0 if float(ab @ ab) < 1e-12 else max(0.0, min(1.0, float((np.asarray(center[:2], float) - a[:2]) @ ab
                                                                        / float(ab @ ab))))
        p = a + u * (b - a)
        return p, math.hypot(center[0] - p[0], center[1] - p[1])

    # -- queries ----------------------------------------------------------------
    def delivered(self, delivery_id: str, object_id: Optional[str] = None) -> bool:
        return any(object_id is None or m['object'] == object_id for m in self.made.get(delivery_id, ()))

    def delivery_count(self, delivery_id: str, object_id: Optional[str] = None) -> int:
        """How many ok records the delivery has (of `object_id`, or any object): more than one only with ``once: false``."""
        return sum(1 for m in self.made.get(delivery_id, ()) if object_id is None or m['object'] == object_id)

    def delivered_now(self, delivery_id: str, object_id: Optional[str] = None) -> bool:
        return any(v for (d, o), v in self.current.items() if d == delivery_id and object_id in (None, o))

    def delivered_at(self, delivery_id: str) -> Optional[float]:
        made = self.made.get(delivery_id)
        return made[0]['t'] if made else None


# ----------------------------------------------------------------------------- floor

class FloorMonitor:
    """Objects lying on the floor (module docstring)."""

    def __init__(self, cfg: Mapping[str, Any], world: CaseWorld, room_of: Optional[Callable[[Sequence[float]], Optional[str]]] = None,
                 inside: Optional[Callable[[str], bool]] = None):
        """`inside(object_id)`: the object rests inside a containment volume (a basket, a drum, a bin standing on the
        floor): low as it is, it is not on the floor."""
        cfg = dict(cfg or {})
        self.inside = inside
        self.floor_z = float(cfg.get('floor_z', 0.0))
        self.z_tol = float(cfg.get('z_tol', DEFAULT_FLOOR_TOL_M))
        self.rest_speed = float(cfg.get('rest_speed_mps', DEFAULT_REST_SPEED_MPS))
        self.exclude = set(str(o) for o in cfg.get('exclude', ()))
        objects = cfg.get('objects', '*')
        self.objects = None if objects in ('*', None) else set(str(o) for o in objects)
        self.world = world
        self.room_of = room_of
        self.reset()

    def reset(self) -> None:
        self.on_floor: Dict[str, float] = {}
        self.events: List[Dict[str, Any]] = []

    def update(self, t: float, *, pending_releases=()) -> List[Record]:
        out: List[Record] = []
        held = self.world.held_object()
        for oid in self.world.object_ids():
            if oid in self.exclude or (self.objects is not None and oid not in self.objects):
                continue
            present = self.world.object_present(oid)
            corners = self.world.object_corners(oid) if present else None
            if corners is None:
                if oid in self.on_floor:
                    del self.on_floor[oid]
                    out.append(('floor_off', {'object': oid, 'reason': 'despawned'}))
                continue
            bottom = corners_bottom(corners)
            low = bottom <= self.floor_z + self.z_tol
            speed = float(self.world.object_speed(oid) or 0.0)
            if low and self.inside is not None and self.inside(oid):
                low = False
            if oid not in self.on_floor:
                # A story open can remove bilateral identity before the last
                # finger actually releases. Keep floor entry pending as well.
                if oid not in pending_releases and low and _unheld(self.world,oid,held) and speed <= self.rest_speed:
                    self.on_floor[oid] = t
                    c = corners_center(corners)
                    rec = {'object': oid, 'at': [round(float(v), 4) for v in c],
                           'room': self.room_of(c) if self.room_of else None}
                    self.events.append(dict(rec, t=t, kind='floor_on'))
                    out.append(('floor_on', rec))
            elif held == oid or bottom > self.floor_z + self.z_tol + 0.04:
                del self.on_floor[oid]
                rec = {'object': oid, 'reason': 'picked' if held == oid else 'lifted'}
                self.events.append(dict(rec, t=t, kind='floor_off'))
                out.append(('floor_off', rec))
        return out

    def ever_on_floor(self, object_id: str) -> bool:
        return any(e['object'] == object_id and e['kind'] == 'floor_on' for e in self.events)


# ----------------------------------------------------------------------------- appliances / flags

class ApplianceMonitor:
    """Measured door / drawer / appliance states, logged on change."""

    def __init__(self, world: CaseWorld, ids: Optional[Sequence[str]] = None):
        self.world = world
        self.ids = None if ids is None else list(ids)
        self.reset()

    def reset(self) -> None:
        self.states: Dict[str, Optional[str]] = {}
        self.history: Dict[str, List[Tuple[float, str]]] = {}

    def update(self, t: float) -> List[Record]:
        out: List[Record] = []
        for aid in (self.ids if self.ids is not None else list(self.world.appliance_ids())):
            state = self.world.appliance_state(aid)
            if state is None or state == self.states.get(aid):
                continue
            initial = aid not in self.states
            self.states[aid] = state
            self.history.setdefault(aid, []).append((t, state))
            travel = self.world.appliance_travel(aid)
            out.append(('appliance_state', {'appliance': aid, 'state': state, 'initial': initial,
                                            'travel': None if travel is None else round(float(travel), 4)}))
        return out

    def state(self, appliance_id: str) -> Optional[str]:
        return self.states.get(appliance_id)

    def ever(self, appliance_id: str, state: str) -> bool:
        return any(s == state for _, s in self.history.get(appliance_id, ()))


class Flags:
    """Per-object flags set by story actions (``set_flag``), e.g. {"bowl_soup": {"heated": true}}."""

    def __init__(self, initial: Optional[Mapping[str, Mapping[str, Any]]] = None):
        self.initial = {str(o): dict(f) for o, f in dict(initial or {}).items() if not str(o).startswith('_')}
        self.reset()

    def reset(self) -> None:
        self.values: Dict[str, Dict[str, Any]] = {o: dict(f) for o, f in self.initial.items()}

    def set(self, object_id: str, flag: str, value: Any) -> bool:
        """Returns True when the value changed."""
        current = self.values.setdefault(str(object_id), {})
        changed = current.get(flag) != value
        current[flag] = value
        return changed

    def get(self, object_id: str, flag: str, default: Any = None) -> Any:
        return self.values.get(str(object_id), {}).get(flag, default)

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        return {o: dict(f) for o, f in self.values.items()}
