"""Scripted, deterministic character controller for HERA episodes (MECH.md sections 1 and 5).

Why HERA drives the humans itself (research/characters.md section 2): Isaac 6.0.1 has no
``omni.anim.people``; IRA/Behavior runs on timeline ticks (frozen on physics-only steps), needs a
navmesh and randomises avoidance. Here every character is a small state machine advanced by
``update(sim_time, dt, blockers)`` from HERA's own step counter, with no RNG, wall clock or Kit
callback, so a rollout replays exactly after ``reset()``.

Each update:

1. advances the current motion primitive (seated loop, swivel on the seat, stand-up, walk along a
   polyline, turn in place, sit-down, standing idle) on simulation time;
2. composes the skeleton pose from the baked clips (``characters.clips``): distance-driven gait phase,
   crossfades at primitive boundaries, idle/walk blending by speed, and a leg-IK seat-height
   adaptation (pelvis raised onto the seat, feet kept planted);
3. writes, through the stage's session layer, only *values* of attributes that already exist: the
   ``HeraAnim`` SkelAnimation ``translations``/``rotations`` at default time (RTX re-skins from them,
   verified headless: research/characters.md section 3), the placement's ``xformOp:translate`` and
   ``xformOp:rotateZ``, and the kinematic capsule's ``xformOp:translate``. No schema or property spec is
   created on a simulating body (Isaac 6 would rebuild the actor: compatibility.md 2026-09-14).

Walking yields: while a blocker (the robot base) is within the yield radius of the next metre of the
path, the character decelerates, idles and reports ``yielding``; it resumes when the path is clear.
The same check guards the exit area before standing up. Paths themselves come from the episode
configuration (research/scene.md section 6.1); there is no global planner here.

Seats: sit-down/stand-up use the SitAndStandChair clip with its root track. Tucked dining chairs are
handled per seat by the entry/exit facing (``Seat.sit_yaw`` / ``Seat.exit_yaw``): the character backs
onto the seat facing sideways and swivels to the table (and the reverse), so the transition happens
beside the table instead of under its edge. Clearance of every frame is audited offline against the
voxelised furniture by ``scripts/build_kujiale0228_characters.py --steps audit``.

Everything is usable without a stage (``stage=None``: pure state machine, e.g. in scenario unit tests)
and without clips (``clips=None``: timing only, durations from `CharacterConfig`).

Conventions: world metres, Z up, yaw in radians about +Z with 0 = +X (``scenario.geometry``). The
wrappers face +X, so the placement's yaw op holds the facing yaw (``xformOp:orient`` quaternion about
Z or ``xformOp:rotateZ`` degrees, whichever the scene authored).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, fields
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .clips import ClipLibrary, Pose, blend

STATES = ('seated', 'standing_up', 'walking', 'turning', 'sitting_down', 'standing')
HIDE_DEPTH_M = 50.0   # `CharacterController.hide`: how far under the floor a character who left is put
# The wrapper (P1.usda ...) turns the People asset (which faces -Y) by +90 deg on its Body prim, so
# the placement's yaw is the facing yaw; skeleton-space points map to world with yaw + 90 deg.
BODY_YAW_OFFSET_DEG = 90.0


def wrap_angle(a: float) -> float:
    return float(math.atan2(math.sin(a), math.cos(a)))


def _approach(value: float, target: float, step: float) -> float:
    if value < target:
        return min(value + step, target)
    return max(value - step, target)


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _xy(p) -> Tuple[float, float]:
    return (float(p[0]), float(p[1]))


def se2_compose(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    """World pose a=(x, y, yaw) composed with a local offset b=(forward, left, dyaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


def se2_inverse(b: Sequence[float]) -> Tuple[float, float, float]:
    c, s = math.cos(b[2]), math.sin(b[2])
    return (-(c * b[0] + s * b[1]), -(-s * b[0] + c * b[1]), -b[2])


def _polyline_point(pts: np.ndarray, cum: np.ndarray, s: float) -> Tuple[np.ndarray, int]:
    s = min(max(s, 0.0), float(cum[-1]))
    i = int(np.searchsorted(cum, s, side='right') - 1)
    i = min(max(i, 0), len(pts) - 2)
    seg = cum[i + 1] - cum[i]
    a = 0.0 if seg <= 1e-12 else (s - cum[i]) / seg
    return pts[i] + a * (pts[i + 1] - pts[i]), i


def _distance_to_polyline(p: np.ndarray, pts: np.ndarray) -> float:
    if len(pts) == 1:
        return float(np.linalg.norm(p - pts[0]))
    best = math.inf
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        denom = float(np.dot(ab, ab))
        t = 0.0 if denom < 1e-12 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def _sub_polyline(pts: np.ndarray, cum: np.ndarray, s0: float, s1: float) -> np.ndarray:
    p0, i0 = _polyline_point(pts, cum, s0)
    p1, i1 = _polyline_point(pts, cum, s1)
    inner = [pts[k] for k in range(i0 + 1, i1 + 1)]
    return np.array([p0] + inner + [p1])


# ----------------------------------------------------------------------
# seats
# ----------------------------------------------------------------------

@dataclass
class Seat:
    """A seat the characters can occupy (episode JSON ``seats.<id>``).

    ``xy``/``yaw``/``height``: seat centre, facing of the seated person (rad) and seat-top height.
    ``approach_xy``/``exit_xy``: where the character stands before sitting / after getting up; they
    fix the entry/exit facing when ``sit_yaw``/``exit_yaw`` are not given (the character backs onto
    the seat facing *away* from it, toward that point). ``sit_xy``: seated pelvis position (default
    ``xy``; tucked chairs use the rear half of the seat). ``kind`` selects the clip variant
    ('sofa': reclined; 'chair': upright torso) and the seat compression.
    """

    id: str
    xy: Tuple[float, float]
    yaw: float
    height: float
    approach_xy: Optional[Tuple[float, float]] = None
    exit_xy: Optional[Tuple[float, float]] = None
    kind: str = 'chair'
    sit_xy: Optional[Tuple[float, float]] = None
    sit_yaw: Optional[float] = None
    exit_yaw: Optional[float] = None
    foot_tuck: float = 0.0  # m the seated feet are pulled back toward the seat (e.g. clear of a table foot)
    # SitAndStandChair source frame where the sit-down starts (60-100): 100 = standing 0.3 m in front
    # of the seat; 60-80 = still walking toward it 1.3-0.8 m away, the clip then turns the character
    # around, which avoids an in-place turn right next to the seat
    sit_start_frame: Optional[int] = None

    @property
    def hip_xy(self) -> Tuple[float, float]:
        return self.sit_xy if self.sit_xy is not None else self.xy

    @property
    def entry_yaw(self) -> float:
        if self.sit_yaw is not None:
            return self.sit_yaw
        if self.approach_xy is not None:
            return math.atan2(self.approach_xy[1] - self.hip_xy[1], self.approach_xy[0] - self.hip_xy[0])
        return self.yaw

    @property
    def leave_yaw(self) -> float:
        if self.exit_yaw is not None:
            return self.exit_yaw
        if self.exit_xy is not None:
            return math.atan2(self.exit_xy[1] - self.hip_xy[1], self.exit_xy[0] - self.hip_xy[0])
        return self.yaw

    @classmethod
    def from_config(cls, seat_id: str, cfg: Mapping[str, Any]) -> 'Seat':
        def angle(key):
            if f'{key}_deg' in cfg and cfg[f'{key}_deg'] is not None:
                return math.radians(float(cfg[f'{key}_deg']))
            if key in cfg and cfg[key] is not None:
                return float(cfg[key])
            return None

        xy = cfg.get('xy') or cfg.get('xyz')
        kind = cfg.get('kind') or cfg.get('seat_type') or ('sofa' if 'sofa' in seat_id else 'chair')
        height = cfg.get('height')
        if height is None and cfg.get('xyz') is not None and len(cfg['xyz']) > 2:
            height = cfg['xyz'][2]
        return cls(id=seat_id, xy=_xy(xy), yaw=angle('yaw') or 0.0, height=float(height if height is not None else 0.45),
                   approach_xy=_xy(cfg['approach_xy']) if cfg.get('approach_xy') is not None else None,
                   exit_xy=_xy(cfg['exit_xy']) if cfg.get('exit_xy') is not None else None,
                   kind=str(kind), sit_xy=_xy(cfg['sit_xy']) if cfg.get('sit_xy') is not None else None,
                   sit_yaw=angle('sit_yaw'), exit_yaw=angle('exit_yaw'), foot_tuck=float(cfg.get('foot_tuck', 0.0)),
                   sit_start_frame=int(cfg['sit_start_frame']) if cfg.get('sit_start_frame') is not None else None)

    def to_config(self) -> Dict[str, Any]:
        out = {'xy': list(self.xy), 'yaw_deg': math.degrees(self.yaw), 'height': self.height, 'kind': self.kind}
        for key in ('approach_xy', 'exit_xy', 'sit_xy'):
            if getattr(self, key) is not None:
                out[key] = list(getattr(self, key))
        for key in ('sit_yaw', 'exit_yaw'):
            if getattr(self, key) is not None:
                out[f'{key}_deg'] = math.degrees(getattr(self, key))
        if self.foot_tuck:
            out['foot_tuck'] = self.foot_tuck
        if self.sit_start_frame is not None:
            out['sit_start_frame'] = self.sit_start_frame
        return out


class SeatRegistry:
    """Seat occupancy, kept separate from character identity (MECH section 5).

    A seat is *assigned* when a character starts to sit on it (reservation, so two characters cannot
    target one chair) or is placed on it, and *released* when the character starts to stand up.
    ``reset()`` restores the occupancy recorded by ``set_initial``.
    """

    def __init__(self, seats: Iterable[Seat] = ()):
        self.seats: Dict[str, Seat] = {s.id: s for s in seats}
        self._occupant: Dict[str, str] = {}
        self._initial: Dict[str, str] = {}

    def add(self, seat: Seat) -> Seat:
        self.seats[seat.id] = seat
        return seat

    def get(self, seat_id: str) -> Seat:
        return self.seats[seat_id]

    def occupant(self, seat_id: str) -> Optional[str]:
        return self._occupant.get(seat_id)

    def seat_of(self, character_id: str) -> Optional[str]:
        for seat_id, cid in self._occupant.items():
            if cid == character_id:
                return seat_id
        return None

    def assign(self, seat_id: str, character_id: str) -> bool:
        current = self._occupant.get(seat_id)
        if current is not None and current != character_id:
            return False
        previous = self.seat_of(character_id)
        if previous is not None and previous != seat_id:
            del self._occupant[previous]
        self._occupant[seat_id] = character_id
        return True

    def release(self, seat_id: Optional[str] = None, character_id: Optional[str] = None) -> Optional[str]:
        if seat_id is None and character_id is not None:
            seat_id = self.seat_of(character_id)
        if seat_id is None or seat_id not in self._occupant:
            return None
        if character_id is not None and self._occupant[seat_id] != character_id:
            return None
        del self._occupant[seat_id]
        return seat_id

    def set_initial(self, mapping: Mapping[str, str]) -> None:
        self._initial = dict(mapping)

    def reset(self) -> None:
        self._occupant = dict(self._initial)

    def snapshot(self) -> Dict[str, str]:
        return dict(self._occupant)


# ----------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------

@dataclass
class CharacterConfig:
    """Per-character motion parameters (manifest.json ``characters.<ID>``; defaults = adult)."""

    height: float = 1.70
    world_scale: float = 1.0
    walk_speed: float = 1.0  # m/s, the clip's natural cadence for this character (no foot sliding)
    cycle_distance: float = 2.8  # m covered by one walk loop (two strides)
    accel: float = 1.5  # m/s^2 (start/stop; yield stops use 2x)
    turn_rate: float = math.radians(120.0)  # in-place turning
    walk_turn_rate: float = math.radians(240.0)  # heading slew while walking
    swivel_rate: float = math.radians(60.0)  # rotating on the seat
    turn_in_place_deg: float = 70.0  # corners sharper than this: stop, turn, go (milder ones are walked through)
    turn_step_radius: float = 0.30  # gait distance per radian turned in place
    turn_step_weight: float = 0.45  # walk-pose weight while turning in place (small steps, not strides)
    full_stride_speed_fraction: float = 0.7  # full stride amplitude from this fraction of walk_speed up
    lookahead: float = 0.25  # heading look-ahead along the path (m)
    yield_radius: float = 0.6
    yield_lookahead: float = 1.0
    yield_margin: float = 0.05
    capsule_radius: float = 0.22
    capsule_height: float = 1.26  # cylinder part; total = height + 2 * radius
    capsule_seated_forward: float = 0.12  # capsule moves this far forward of the pelvis when seated
    # minimum knee-joint height above the seat top once seated (skeleton units): the child's legs
    # cannot reach the floor from a 0.46 m chair, so its feet must dangle instead of the thighs
    # sinking into the seat (0.055 = thigh half-thickness); adult knees end beyond the seat edge
    # and may sit lower (negative value = no constraint in practice)
    knee_clearance: float = -0.10
    blend_s: float = 0.35
    arrive_tolerance: float = 0.02
    # write the skeleton every n-th update (root and capsule are written whenever they change); 1 = every
    # update. With rendering every 2nd physics step, 2 halves the USD/Kit cost at no visible difference.
    pose_write_every: int = 1
    seat_contact: Dict[str, float] = field(default_factory=lambda: {'chair': 0.42, 'sofa': 0.33})
    seat_compression: Dict[str, float] = field(default_factory=lambda: {'chair': 0.01, 'sofa': 0.03})
    # used without clips (timing-only mode)
    sit_down_s: float = 1.8667
    stand_up_s: float = 2.3
    presit_track: Tuple[float, float, float] = (0.30, 0.05, -0.41)
    standup_track: Tuple[float, float, float] = (0.44, 0.10, 0.08)

    @classmethod
    def from_manifest(cls, entry: Mapping[str, Any]) -> 'CharacterConfig':
        """Build from a manifest ``characters.<ID>`` entry (unknown keys ignored)."""
        motion = dict(entry.get('motion', {}))
        cfg = cls()
        names = {f.name for f in fields(cls)}
        for key, value in motion.items():
            if key in names:
                setattr(cfg, key, value)
        for key in ('height', 'world_scale'):
            if key in entry:
                setattr(cfg, key, float(entry[key]))
        if 'height_m' in entry:
            cfg.height = float(entry['height_m'])
        if 'walk_speed_mps' in entry:
            cfg.walk_speed = float(entry['walk_speed_mps'])
        if 'cycle_distance_m' in entry:
            cfg.cycle_distance = float(entry['cycle_distance_m'])
        if 'yield_radius_m' in entry:
            cfg.yield_radius = float(entry['yield_radius_m'])
        cap = entry.get('capsule', {})
        if 'radius' in cap:
            cfg.capsule_radius = float(cap['radius'])
        if 'height' in cap:
            cfg.capsule_height = float(cap['height'])
        seated = entry.get('seated', {})
        for kind, values in seated.items():
            if 'contact_height_m' in values:
                cfg.seat_contact = dict(cfg.seat_contact, **{kind: float(values['contact_height_m'])})
            if 'compression_m' in values:
                cfg.seat_compression = dict(cfg.seat_compression, **{kind: float(values['compression_m'])})
        for key in ('turn_rate', 'walk_turn_rate', 'swivel_rate'):
            if f'{key}_deg' in motion:
                setattr(cfg, key, math.radians(float(motion[f'{key}_deg'])))
        return cfg

    def seat_raise(self, seat: Seat) -> float:
        """World metres the pelvis is raised on `seat` (manifest: seated z offset)."""
        contact = self.seat_contact.get(seat.kind, self.seat_contact.get('chair', 0.42))
        compression = self.seat_compression.get(seat.kind, 0.01)
        return float(seat.height - compression - contact)

    @property
    def capsule_center_z(self) -> float:
        return 0.5 * self.capsule_height + self.capsule_radius


# ----------------------------------------------------------------------
# USD output (values only)
# ----------------------------------------------------------------------

class _UsdWriter:
    """Writes the pose into the stage's session layer; every attribute must already exist.

    If the placement lacks the translate/rotateZ ops (scene not built with the manifest's prim
    structure) they are authored once here, at construction, which must happen before the simulation
    starts (the placement is not a physics body, so this is safe, but it is reported).
    """

    def __init__(self, stage, root_path: str, anim_path: str, collider_path: Optional[str]):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel

        self.stage = stage
        self._Gf, self._Usd = Gf, Usd
        self.warnings: List[str] = []
        root = stage.GetPrimAtPath(root_path)
        if not root or not root.IsValid():
            raise ValueError(f'character placement {root_path} not found')
        xf = UsdGeom.Xformable(root)
        ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
        if 'xformOp:translate' not in ops or not ({'xformOp:rotateZ', 'xformOp:orient'} & set(ops)):
            self.warnings.append(f'{root_path}: authored missing xformOp:translate/orient (session layer)')
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                xf.ClearXformOpOrder()
                xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
        self._translate = ops['xformOp:translate'].GetAttr()
        self._t_vec = Gf.Vec3d if self._translate.GetTypeName() == Sdf.ValueTypeNames.Double3 else Gf.Vec3f
        if 'xformOp:rotateZ' in ops:
            self._rotate, self._orient = ops['xformOp:rotateZ'].GetAttr(), None
        else:
            self._rotate, self._orient = None, ops['xformOp:orient'].GetAttr()
            self._q_type = Gf.Quatd if self._orient.GetTypeName() == Sdf.ValueTypeNames.Quatd else Gf.Quatf
        anim = UsdSkel.Animation(stage.GetPrimAtPath(anim_path))
        if not anim or not anim.GetPrim().IsValid():
            raise ValueError(f'SkelAnimation {anim_path} not found')
        self._anim_t = anim.GetTranslationsAttr()
        self._anim_r = anim.GetRotationsAttr()
        self._last_root = None
        self._last_cap = None
        self._collider = None
        if collider_path:
            prim = stage.GetPrimAtPath(collider_path)
            if prim and prim.IsValid():
                cops = {op.GetOpName(): op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
                if 'xformOp:translate' in cops:
                    self._collider = cops['xformOp:translate'].GetAttr()
                    self._c_vec = Gf.Vec3d if self._collider.GetTypeName() == Sdf.ValueTypeNames.Double3 else Gf.Vec3f
                else:
                    self.warnings.append(f'{collider_path}: no xformOp:translate; collider not driven')
            else:
                self.warnings.append(f'{collider_path}: collider prim missing; collider not driven')

    def write(self, xyz, yaw_deg: float, pose: Optional[Pose], capsule_xyz, force: bool = False) -> None:
        """Write the root pose, the skeleton pose (None: skip) and the capsule. Root and capsule values
        that did not change are not re-set (each set of a kinematic body's op is a PhysX update)."""
        from pxr import Vt

        root = (round(float(xyz[0]), 7), round(float(xyz[1]), 7), round(float(xyz[2]), 7), round(float(yaw_deg), 6))
        cap = tuple(round(float(v), 7) for v in capsule_xyz)
        with self._Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if force or root != self._last_root:
                self._translate.Set(self._t_vec(root[0], root[1], root[2]))
                if self._rotate is not None:
                    self._rotate.Set(root[3])
                else:
                    half = math.radians(root[3]) / 2.0
                    self._orient.Set(self._q_type(math.cos(half), 0.0, 0.0, math.sin(half)))
                self._last_root = root
            if pose is not None:
                self._anim_t.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pose.translations, dtype=np.float32)))
                self._anim_r.Set(Vt.QuatfArray.FromNumpy(np.ascontiguousarray(pose.rotations, dtype=np.float32)))
            if self._collider is not None and (force or cap != self._last_cap):
                self._collider.Set(self._c_vec(*cap))
                self._last_cap = cap


# ----------------------------------------------------------------------
# controller
# ----------------------------------------------------------------------

def _normalise_item(item) -> Tuple[str, Any]:
    """'stand_up' | {'stand_up'} | {'walk': [...]} | {'type': 'walk', 'waypoints': [...]} -> (kind, arg)."""
    if isinstance(item, str):
        return item, None
    if isinstance(item, (set, frozenset)):
        if len(item) != 1:
            raise ValueError(f'plan item {item!r} must name exactly one segment')
        return next(iter(item)), None
    if isinstance(item, Mapping):
        if 'type' in item:
            rest = {k: v for k, v in item.items() if k != 'type'}
            return str(item['type']), rest or None
        if len(item) == 1:
            key = next(iter(item))
            return str(key), item[key]
        # {'walk': [...], 'final_yaw': ...}
        for key in ('walk', 'sit', 'stand_up', 'idle', 'turn'):
            if key in item:
                rest = {k: v for k, v in item.items() if k != key}
                return key, {'value': item[key], **rest}
    raise ValueError(f'unsupported plan item {item!r}')


class CharacterController:
    """One character: identity, pose, seat, motion queue (DESIGN.md 2.3).

    ``stage``: a Usd.Stage or None (state machine only). ``clips``: a `ClipLibrary` or None (timing
    only). ``config``: `CharacterConfig`, a manifest entry dict, or None (defaults).
    """

    def __init__(self, stage, character_id: str, root_path: Optional[str] = None, anim_path: Optional[str] = None,
                 collider_path: Optional[str] = None, clips: Optional[ClipLibrary] = None, config=None):
        self.id = character_id
        self.root_path, self.anim_path, self.collider_path = root_path, anim_path, collider_path
        self.clips = clips
        if config is None:
            config = CharacterConfig()
        elif isinstance(config, Mapping):
            config = CharacterConfig.from_manifest(config)
        self.config: CharacterConfig = config
        if clips is not None:
            self.config.world_scale = clips.world_scale
        self.seats: Optional[SeatRegistry] = None  # set by CharacterDirector
        self.writer = _UsdWriter(stage, root_path, anim_path, collider_path) if stage is not None else None
        self.events: List[Dict[str, Any]] = []
        self._initial: Tuple[str, Any] = ('standing', ((0.0, 0.0), 0.0))
        self._clear_state()
        self._x, self._y, self._yaw = 0.0, 0.0, 0.0
        self._state = 'standing'
        self._prim = {'type': 'standing'}

    # -- public API -------------------------------------------------------
    @property
    def state(self) -> str:
        return self._state

    def place_seated(self, seat: Seat, record: bool = True) -> None:
        """Initial pose: seated on `seat` (recorded for reset). ``record=False`` places the character there
        now without changing the pose `reset` returns to (a skill's reset-time preset, eval-modes review R6)."""
        self._place(('seated', seat), record)

    def place_standing(self, xy, yaw: float, record: bool = True) -> None:
        """Initial pose: standing at `xy` facing `yaw` (rad) (recorded for reset; ``record=False``: see
        `place_seated`)."""
        self._place(('standing', (_xy(xy), float(yaw))), record)

    def _place(self, initial, record: bool) -> None:
        if record:
            self._initial = initial
            self._apply_initial()
            return
        kept = self._initial
        self._initial = initial
        try:
            self._apply_initial()
        finally:
            self._initial = kept

    def hide(self, hidden: bool = True, depth_m: float = HIDE_DEPTH_M) -> None:
        """Out of sight (a character who leaves the house): the root and the kinematic capsule `depth_m` under the
        floor until shown again or reset - every camera looks at the floor's top, and nothing collides with the capsule
        there. The runtime cannot remove a character; one moved outside the front door could still be seen (H07)."""
        self._hidden_z = -abs(float(depth_m)) if hidden else 0.0
        self._write(force=True)

    def stand_up(self) -> None:
        self.command([{'stand_up': None}])

    def walk(self, waypoints, final_yaw: Optional[float] = None) -> None:
        self.command([{'walk': {'waypoints': waypoints, 'final_yaw': final_yaw}}])

    def sit(self, seat) -> None:
        self.command([{'sit': seat}])

    def idle(self, facing: Optional[float] = None) -> None:
        """Stop: drop queued segments, finish the current step safely (a walk decelerates to a halt,
        a sit/stand transition completes), then stand (or stay seated) facing `facing` if given."""
        self._queue.clear()
        if self._prim['type'] == 'walk':
            self._prim['stop_requested'] = True
        if facing is not None:
            self._queue.append(('turn', float(facing)))
        self._arrived = False

    def command(self, plan: Sequence[Any]) -> None:
        """Queue segments, executed in order: 'stand_up', {'walk': [xy, ...]} or
        {'walk': {'waypoints': [...], 'final_yaw': rad}}, {'sit': Seat | seat_id}, {'turn': rad},
        {'idle': facing | None} (also {'idle': {'duration': s}})."""
        for item in plan:
            kind, arg = _normalise_item(item)
            if kind not in ('stand_up', 'walk', 'sit', 'turn', 'idle', 'wait'):
                raise ValueError(f'unknown segment {kind!r}')
            self._queue.append((kind, arg))
        if plan:
            self._arrived = False
            self._event('command', plan=[_normalise_item(i)[0] for i in plan])

    def update(self, sim_time: float, dt: float, blockers: Sequence[Tuple[Sequence[float], float]] = ()) -> None:
        """Advance by `dt` seconds of simulation time and write the pose."""
        self._sim_time = float(sim_time)
        dt = float(dt)
        blockers = [(np.asarray(b[0][:2], dtype=float), float(b[1])) for b in blockers]
        self._step(dt, blockers)
        self._write()

    def pose(self) -> Dict[str, Any]:
        """Privileged pose summary (scenario manager, handover, evaluator; never policy-facing)."""
        seat = self._seat.id if self._seat is not None else None
        out = {'id': self.id, 'xy': (self._x, self._y), 'yaw': self._yaw, 'state': self._state, 'seat': seat,
               'busy': self.busy, 'arrived': self._arrived, 'yielding': self._yielding, 'speed': self._v,
               'capsule_xy': tuple(self._capsule_xyz()[:2]), 'hidden': bool(self._hidden_z)}
        points = self._points()
        out.update(points)
        out['receive'] = points['lap'] if self._state == 'seated' else points['hand']
        return out

    @property
    def busy(self) -> bool:
        return bool(self._queue) or self._prim['type'] not in ('standing', 'seated')

    def reset(self) -> None:
        """Back to the initial placement: queue, latches, pose, seat and collider."""
        self._apply_initial()

    def drain_events(self) -> List[Dict[str, Any]]:
        out, self.events = self.events, []
        return out

    # -- internals: state ---------------------------------------------------
    def _clear_state(self):
        self._hidden_z = 0.0   # `hide`: the root and capsule this far below their pose (0 = shown; reset shows it again)
        self._queue: Deque[Tuple[str, Any]] = deque()
        self._pending: Deque[Dict[str, Any]] = deque()
        self._arrived = True
        self._yielding = False
        self._v = 0.0
        self._walk_phase = 0.0
        self._idle_t = 0.0
        self._seat_t = 0.0
        self._w_walk = 0.0
        self._blend_from: Optional[Pose] = None
        self._blend_t = 0.0
        self._base_pose: Optional[Pose] = None
        self._raise_w = 0.0
        self._rigid_hint = 0.0
        self._seat: Optional[Seat] = None
        self._sim_time = 0.0
        self._last_pose: Optional[Pose] = None
        self._writes = 0

    def _apply_initial(self):
        self._clear_state()
        self.events = []
        kind, arg = self._initial
        if kind == 'seated':
            seat = arg
            self._x, self._y = seat.hip_xy
            self._yaw = seat.yaw
            self._seat = seat
            self._state = 'seated'
            self._prim = {'type': 'seated'}
            if self.seats is not None:
                self.seats.assign(seat.id, self.id)
        else:
            (x, y), yaw = arg
            self._x, self._y, self._yaw = x, y, yaw
            self._state = 'standing'
            self._prim = {'type': 'standing'}
            if self.seats is not None:
                self.seats.release(character_id=self.id)
        self._compose()
        self._write(force=True)

    def _event(self, name: str, **data):
        self.events.append({'t': round(self._sim_time, 6), 'character': self.id, 'event': name, **data})

    def _resolve_seat(self, arg) -> Seat:
        if isinstance(arg, Seat):
            return arg
        if isinstance(arg, Mapping) and 'value' in arg:
            return self._resolve_seat(arg['value'])
        if isinstance(arg, str):
            if self.seats is None or arg not in self.seats.seats:
                raise KeyError(f'{self.id}: unknown seat {arg!r}')
            return self.seats.get(arg)
        if isinstance(arg, Mapping):
            return Seat.from_config(str(arg.get('id', 'seat')), arg)
        raise TypeError(f'cannot interpret seat {arg!r}')

    # -- internals: primitive scheduling -----------------------------------
    def _start_prim(self, prim: Dict[str, Any], blend_pose: bool = True):
        if blend_pose and self._base_pose is not None:
            self._blend_from = self._base_pose.copy()
            self._blend_t = 0.0
        prim.setdefault('t', 0.0)
        self._prim = prim

    def _next_from_queue(self) -> bool:
        """Expand the next queued segment into primitives; returns False when the queue is empty."""
        while self._queue:
            kind, arg = self._queue.popleft()
            prims = self._expand(kind, arg)
            if prims:
                self._pending = deque(prims)
                self._start_prim(self._pending.popleft())
                return True
        return False

    def _expand(self, kind: str, arg) -> List[Dict[str, Any]]:
        cfg = self.config
        if kind == 'stand_up':
            if self._state != 'seated' or self._seat is None:
                self._event('stand_up_ignored', reason='not seated')
                return []
            seat = self._seat
            prims = [{'type': 'wait_clear', 'state': 'standing_up'}]
            if abs(wrap_angle(seat.leave_yaw - self._yaw)) > math.radians(1.0):
                prims.append({'type': 'swivel', 'target': seat.leave_yaw, 'state': 'standing_up'})
            prims.append({'type': 'stand_clip', 'state': 'standing_up'})
            return prims
        if kind == 'walk':
            if isinstance(arg, Mapping):
                waypoints = arg.get('waypoints', arg.get('value'))
                final_yaw = arg.get('final_yaw')
            else:
                waypoints, final_yaw = arg, None
            prims = self._auto_stand()
            prims.append(self._walk_prim(waypoints, final_yaw))
            return prims
        if kind == 'sit':
            seat = self._resolve_seat(arg)
            prims = self._auto_stand()
            presit = self._presit_pose(seat)
            prims.append({'type': 'reserve', 'seat': seat, 'state': 'walking'})
            prims.append(self._walk_prim([presit[:2]], None, state='walking', allow_empty=True))
            prims.append({'type': 'turn', 'target': presit[2], 'state': 'sitting_down', 'seat': seat})
            prims.append({'type': 'sit_clip', 'seat': seat, 'state': 'sitting_down'})
            if abs(wrap_angle(seat.yaw - seat.entry_yaw)) > math.radians(1.0):
                prims.append({'type': 'swivel', 'target': seat.yaw, 'state': 'sitting_down', 'seat': seat})
            return prims
        if kind == 'turn':
            target = float(arg['value'] if isinstance(arg, Mapping) else arg)
            if self._state == 'seated':
                return []
            return [{'type': 'turn', 'target': target, 'state': 'turning'}]
        if kind in ('idle', 'wait'):
            facing = None
            duration = 0.0
            if isinstance(arg, Mapping):
                facing = arg.get('facing', arg.get('value'))
                duration = float(arg.get('duration', 0.0))
            elif arg is not None:
                if kind == 'wait':
                    duration = float(arg)
                else:
                    facing = float(arg)
            prims = []
            if facing is not None and self._state != 'seated':
                prims.append({'type': 'turn', 'target': float(facing), 'state': 'turning'})
            if duration > 0:
                prims.append({'type': 'hold', 'duration': duration, 'state': self._state if self._state == 'seated' else 'standing'})
            return prims
        raise ValueError(kind)

    def _auto_stand(self) -> List[Dict[str, Any]]:
        """A walk or sit issued to a seated character stands it up first."""
        return self._expand('stand_up', None) if self._state == 'seated' else []

    def _presit_pose(self, seat: Seat) -> Tuple[float, float, float]:
        """World (x, y, yaw) where the sit-down clip starts for `seat`."""
        track = self._sit_track(seat, 'first')
        land = (seat.hip_xy[0], seat.hip_xy[1], seat.entry_yaw)
        return se2_compose(land, track)

    def _sit_range(self, seat: Seat) -> Tuple[int, int]:
        """Baked frame range of the sit-down for `seat` (start honours Seat.sit_start_frame)."""
        clip = self.clips.sit_clip(seat.kind)
        lo, hi = clip.marks('sit_down')
        if seat.sit_start_frame is not None and 'source_frames' in clip.meta:
            first = int(clip.meta['source_frames'][0])
            lo = int(min(max(seat.sit_start_frame - first, 0), hi - 1))
        return lo, hi

    def _sit_track(self, seat: Seat, which: str) -> Tuple[float, float, float]:
        if self.clips is not None:
            clip = self.clips.sit_clip(seat.kind)
            if which == 'first':
                return tuple(clip.track(float(self._sit_range(seat)[0])))
            lo, hi = clip.marks('stand_up')
            start = clip.track(float(lo))
            end = clip.track(float(hi))
            return se2_compose(se2_inverse(start), end)
        return tuple(self.config.presit_track) if which == 'first' else tuple(self.config.standup_track)

    def _walk_prim(self, waypoints, final_yaw, state: str = 'walking', allow_empty: bool = False) -> Dict[str, Any]:
        pts = [np.array([self._x, self._y])]  # replaced by the actual start when the primitive begins
        for p in waypoints or []:
            q = np.array(_xy(p))
            pts.append(q)
        return {'type': 'walk', 'raw': [p.tolist() for p in pts[1:]], 'final_yaw': final_yaw, 'state': state,
                'allow_empty': allow_empty}

    # -- internals: stepping ------------------------------------------------
    def _step(self, dt: float, blockers):
        if self._prim['type'] in ('standing', 'seated') and not self._next_from_queue():
            self._advance_rest(dt)
            self._compose(dt)
            return
        self._run_prim(dt, blockers)
        self._compose(dt)

    def _pending_empty(self) -> bool:
        return not self._pending

    def _finish_prim(self):
        """Current primitive done: next pending primitive, next queued segment, or rest."""
        if not self._pending_empty():
            self._start_prim(self._pending.popleft())
            return
        if self._next_from_queue():
            return
        rest = 'seated' if self._state in ('seated', 'sitting_down') and self._seat is not None else 'standing'
        self._state = rest
        self._start_prim({'type': rest})
        if not self._arrived:
            self._arrived = True
            self._event('arrived', state=rest, seat=self._seat.id if self._seat else None, xy=[self._x, self._y])

    def _advance_rest(self, dt: float):
        if self._prim['type'] == 'seated':
            self._seat_t += dt
        else:
            self._idle_t += dt
        self._w_walk = _approach(self._w_walk, 0.0, dt / 0.25)
        self._v = 0.0

    def _run_prim(self, dt: float, blockers):
        prim = self._prim
        kind = prim['type']
        cfg = self.config
        if 'state' in prim:
            self._state = prim['state']
        prim['t'] = prim.get('t', 0.0) + dt
        if kind == 'reserve':
            seat = prim['seat']
            if self.seats is not None and not self.seats.assign(seat.id, self.id):
                self._event('seat_occupied', seat=seat.id, occupant=self.seats.occupant(seat.id))
                self._pending = deque()
                self._state = 'standing'
                self._start_prim({'type': 'standing'})
                self._arrived = not self._queue
                return
            self._event('seat_reserved', seat=seat.id)
            self._finish_prim()
            if self._prim['type'] not in ('standing', 'seated'):
                self._run_prim(0.0, blockers)  # zero-time bookkeeping step: start the next one now
            return
        if kind == 'hold':
            self._advance_rest(dt)
            if prim['t'] >= prim['duration']:
                self._finish_prim()
            return
        if kind == 'wait_clear':
            seat = self._seat
            exit_pose = se2_compose((seat.hip_xy[0], seat.hip_xy[1], seat.leave_yaw), self._sit_track(seat, 'stand'))
            area = np.array([seat.hip_xy, exit_pose[:2]])
            blocked = self._blocked(area, blockers)
            self._seat_t += dt
            self._set_yielding(blocked)
            if not blocked:
                self._finish_prim()
            return
        if kind == 'swivel':
            err = wrap_angle(prim['target'] - self._yaw)
            step = cfg.swivel_rate * dt
            self._yaw = wrap_angle(self._yaw + max(-step, min(step, err)))
            self._seat_t += dt
            if abs(wrap_angle(prim['target'] - self._yaw)) < 1e-6:
                self._yaw = prim['target']
                self._finish_prim()
            return
        if kind == 'stand_clip':
            seat = self._seat
            if 'origin' not in prim:
                prim['origin'] = (self._x, self._y, self._yaw)
                if self.seats is not None and seat is not None:
                    self.seats.release(seat.id, self.id)
                self._event('stand_up_started', seat=seat.id if seat else None)
            duration = self._stand_duration()
            frac = min(prim['t'] / duration, 1.0)
            prim['frac'] = frac
            rel = self._stand_track(frac)
            self._x, self._y, yaw = se2_compose(prim['origin'], rel)
            self._yaw = wrap_angle(yaw)
            if frac >= 1.0:
                self._seat = None
                self._state = 'standing'
                self._idle_t = 0.0
                self._event('stood_up', xy=[self._x, self._y])
                self._finish_prim()
            return
        if kind == 'sit_clip':
            seat = prim['seat']
            if 'land' not in prim:
                prim['land'] = (seat.hip_xy[0], seat.hip_xy[1], seat.entry_yaw)
                self._seat = seat
                self._event('sit_down_started', seat=seat.id)
            duration = self._sit_duration()
            frac = min(prim['t'] / duration, 1.0)
            prim['frac'] = frac
            rel = self._sit_down_track(frac)
            self._x, self._y, yaw = se2_compose(prim['land'], rel)
            self._yaw = wrap_angle(yaw)
            if frac >= 1.0:
                self._x, self._y, self._yaw = prim['land'][0], prim['land'][1], wrap_angle(prim['land'][2])
                self._seat_t = 0.0
                if self._pending_empty() or self._pending[0]['type'] != 'swivel':
                    self._state = 'seated'
                self._event('seated', seat=seat.id)
                self._finish_prim()
            return
        if kind == 'turn':
            err = wrap_angle(prim['target'] - self._yaw)
            step = cfg.turn_rate * dt
            delta = max(-step, min(step, err))
            self._yaw = wrap_angle(self._yaw + delta)
            self._walk_phase += abs(delta) * cfg.turn_step_radius
            self._w_walk = _approach(self._w_walk, cfg.turn_step_weight if abs(err) > math.radians(3) else 0.0, dt / 0.25)
            self._idle_t += dt
            self._v = 0.0
            if abs(wrap_angle(prim['target'] - self._yaw)) < 1e-6:
                self._yaw = prim['target']
                self._finish_prim()
            return
        if kind == 'walk':
            self._run_walk(prim, dt, blockers)
            return
        raise ValueError(kind)

    def _set_yielding(self, value: bool):
        if value != self._yielding:
            self._event('yield_started' if value else 'yield_ended', xy=[self._x, self._y])
        self._yielding = value

    def _blocked(self, path_pts: np.ndarray, blockers) -> bool:
        cfg = self.config
        for xy, radius in blockers:
            limit = max(cfg.yield_radius, cfg.capsule_radius + radius + cfg.yield_margin)
            if self._yielding:
                limit += cfg.yield_margin  # hysteresis: resume only when clearly clear
            if _distance_to_polyline(xy, path_pts) < limit:
                return True
        return False

    def _run_walk(self, prim, dt, blockers):
        cfg = self.config
        if 'pts' not in prim:
            pts = [np.array([self._x, self._y])]
            for p in prim['raw']:
                q = np.array(p, dtype=float)
                if np.linalg.norm(q - pts[-1]) > 1e-3:
                    pts.append(q)
            if len(pts) == 1:
                if prim.get('final_yaw') is not None:
                    self._pending.appendleft({'type': 'turn', 'target': float(prim['final_yaw']), 'state': 'turning'})
                self._finish_prim()
                return
            pts = np.array(pts)
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            stops = []
            for i in range(1, len(pts) - 1):
                a = math.atan2(*(pts[i] - pts[i - 1])[::-1])
                b = math.atan2(*(pts[i + 1] - pts[i])[::-1])
                if abs(wrap_angle(b - a)) > math.radians(cfg.turn_in_place_deg):
                    stops.append(i)
            prim.update(pts=pts, cum=cum, stops=stops, s=0.0, leg=0, phase='turn')
            prim['leg_end'] = self._leg_end(prim)
            self._event('walk_started', length=float(cum[-1]))
        pts, cum = prim['pts'], prim['cum']
        s = prim['s']
        if prim['phase'] == 'turn':
            # face the direction of the current leg before moving (sharp start or corner)
            _, i = _polyline_point(pts, cum, s + 1e-6)
            d = pts[i + 1] - pts[i]
            target = math.atan2(d[1], d[0])
            err = wrap_angle(target - self._yaw)
            if abs(err) <= math.radians(cfg.turn_in_place_deg) * 0.5 or abs(err) < 1e-6:
                prim['phase'] = 'move'
            else:
                self._state = 'turning'
                step = cfg.turn_rate * dt
                delta = max(-step, min(step, err))
                self._yaw = wrap_angle(self._yaw + delta)
                self._walk_phase += abs(delta) * cfg.turn_step_radius
                self._w_walk = _approach(self._w_walk, cfg.turn_step_weight, dt / 0.25)
                self._idle_t += dt
                return
        self._state = prim.get('state', 'walking')
        leg_end = prim['leg_end']
        ahead = _sub_polyline(pts, cum, s, min(s + cfg.yield_lookahead, float(cum[-1])))
        blocked = self._blocked(ahead, blockers)
        self._set_yielding(blocked)
        remaining = leg_end - s
        if prim.get('stop_requested') and 'stop_at' not in prim:
            prim['stop_at'] = min(leg_end, s + self._v * self._v / (2 * cfg.accel) + 1e-6)
        if 'stop_at' in prim:
            remaining = min(remaining, prim['stop_at'] - s)
        v_target = 0.0 if blocked else min(cfg.walk_speed, math.sqrt(max(2.0 * cfg.accel * max(remaining, 0.0), 0.0)))
        rate = cfg.accel * (2.0 if blocked else 1.0)
        self._v = _approach(self._v, v_target, rate * dt)
        if not blocked and remaining > 1e-4 and self._v < 0.05:
            self._v = min(0.05, cfg.walk_speed) if v_target > 0 else self._v
        s_new = min(s + self._v * dt, leg_end if 'stop_at' not in prim else min(leg_end, prim['stop_at']))
        self._walk_phase += s_new - s
        s = s_new
        prim['s'] = s
        p, _ = _polyline_point(pts, cum, s)
        self._x, self._y = float(p[0]), float(p[1])
        look, _ = _polyline_point(pts, cum, min(s + cfg.lookahead, leg_end))
        if np.linalg.norm(look - p) > 1e-4:
            target = math.atan2(look[1] - p[1], look[0] - p[0])
            err = wrap_angle(target - self._yaw)
            step = cfg.walk_turn_rate * dt
            self._yaw = wrap_angle(self._yaw + max(-step, min(step, err)))
        moving = self._v > 0.05
        # step amplitude follows speed (short steps while starting/stopping, e.g. beside a sofa)
        amplitude = min(1.0, self._v / max(cfg.full_stride_speed_fraction * cfg.walk_speed, 1e-6)) if moving else 0.0
        self._w_walk = _approach(self._w_walk, amplitude, dt / 0.25)
        if not moving:
            self._idle_t += dt
        end = leg_end if 'stop_at' not in prim else min(leg_end, prim['stop_at'])
        if s >= end - 1e-6:
            self._v = 0.0
            if 'stop_at' in prim or prim['leg'] >= len(prim['stops']):
                if prim.get('final_yaw') is not None and 'stop_at' not in prim:
                    self._pending.appendleft({'type': 'turn', 'target': float(prim['final_yaw']), 'state': 'turning'})
                self._set_yielding(False)
                self._event('walk_finished', xy=[self._x, self._y])
                self._finish_prim_no_blend()
                return
            prim['leg'] += 1
            prim['leg_end'] = self._leg_end(prim)
            prim['phase'] = 'turn'

    def _finish_prim_no_blend(self):
        # walk -> turn/idle transitions are continuous through the walk weight, no pose crossfade
        base = self._base_pose
        self._base_pose = None
        self._finish_prim()
        self._base_pose = base

    def _leg_end(self, prim) -> float:
        stops = prim['stops']
        if prim['leg'] < len(stops):
            return float(prim['cum'][stops[prim['leg']]])
        return float(prim['cum'][-1])

    # -- clip timing ----------------------------------------------------
    def _sit_duration(self) -> float:
        if self.clips is None:
            return self.config.sit_down_s
        clip = self.clips.sit_clip(self._seat.kind)
        lo, hi = self._sit_range(self._seat)
        return (hi - lo) / clip.fps

    def _stand_duration(self) -> float:
        if self.clips is None:
            return self.config.stand_up_s
        clip = self.clips.sit_clip(self._seat.kind if self._seat else 'chair')
        lo, hi = clip.marks('stand_up')
        return (hi - lo) / clip.fps

    def _sit_down_track(self, frac: float) -> Tuple[float, float, float]:
        """Root offset from the landing pose at fraction `frac` of the sit-down clip."""
        if self.clips is None:
            t = self.config.presit_track
            w = 1.0 - _smoothstep(frac)
            return (t[0] * w, t[1] * w, t[2] * w)
        clip = self.clips.sit_clip(self._seat.kind)
        lo, hi = self._sit_range(self._seat)
        return tuple(clip.track(lo + frac * (hi - lo)))  # track is relative to the seated root (= landing)

    def _stand_track(self, frac: float) -> Tuple[float, float, float]:
        if self.clips is None:
            t = self.config.standup_track
            w = _smoothstep(frac)
            return (t[0] * w, t[1] * w, t[2] * w)
        clip = self.clips.sit_clip(self._seat.kind if self._seat else 'chair')
        lo, hi = clip.marks('stand_up')
        return se2_compose(se2_inverse(clip.track(float(lo))), clip.track(lo + frac * (hi - lo)))

    # -- pose composition ------------------------------------------------
    def _compose(self, dt: float = 0.0):
        """Base pose for the current primitive, crossfade, seat adaptation."""
        if self.clips is None:
            self._base_pose = None
            self._last_pose = None
            self._raise_w = self._seated_weight()
            return
        lib = self.clips
        prim = self._prim
        kind = prim['type']
        seat = self._seat
        raise_w = 0.0
        if kind in ('seated', 'swivel', 'wait_clear') or (kind == 'hold' and self._state == 'seated'):
            base = self._seated_loop_pose(seat)
            raise_w = 1.0
        elif kind == 'stand_clip':
            clip = lib.sit_clip(seat.kind if seat else 'chair')
            lo, hi = clip.marks('stand_up')
            frame = lo + prim.get('frac', 0.0) * (hi - lo)
            base = clip.sample(frame)
            raise_w = clip.value('seatedness', frame)
        elif kind == 'sit_clip':
            clip = lib.sit_clip(prim['seat'].kind)
            lo, hi = self._sit_range(prim['seat'])
            frame = lo + prim.get('frac', 0.0) * (hi - lo)
            base = clip.sample(frame)
            raise_w = clip.value('seatedness', frame)
        else:
            idle = lib['idle'].sample(self._idle_t * lib['idle'].fps)
            if self._w_walk > 1e-4:
                walk_clip = lib['walk']
                cycle = float(walk_clip.meta.get('cycle_distance_m', self.config.cycle_distance))
                frame = (self._walk_phase / cycle) * walk_clip.frames
                base = blend(idle, walk_clip.sample(frame), _smoothstep(self._w_walk))
            else:
                base = idle
        if self._blend_from is not None:
            self._blend_t += dt
            w = _smoothstep(self._blend_t / max(self.config.blend_s, 1e-6))
            if w >= 1.0:
                self._blend_from = None
            else:
                base = blend(self._blend_from, base, w)
        self._base_pose = base
        self._raise_w = raise_w
        seat_for_raise = seat if seat is not None else prim.get('seat')
        if raise_w > 0.0 and seat_for_raise is not None:
            ws = max(self.config.world_scale, 1e-6)
            dz = self.config.seat_raise(seat_for_raise) / ws
            # knees at least a thigh thickness above the seat top once seated (skeleton units);
            # relaxed by a metre at raise_w = 0 so the constraint fades in with the descent
            knee_min = (seat_for_raise.height / ws + self.config.knee_clearance) - (1.0 - raise_w)
            # the tuck keeps the feet off a table foot when facing the table; not while swivelling sideways
            # (full within 45 deg of the seat yaw, none when sideways)
            align = min(1.0, max(0.0, (0.5 * math.pi - abs(wrap_angle(self._yaw - seat_for_raise.yaw))) / (0.25 * math.pi)))
            tuck = raise_w * align * seat_for_raise.foot_tuck / ws
            self._last_pose = lib.raise_pelvis(base, raise_w * dz, knee_min, tuck_skel=tuck, rigid_start=self._rigid_hint)
            self._rigid_hint = lib.last_rigid
        else:
            self._last_pose = base
        if raise_w < 1.0:  # keep standing/walking feet out of the floor (blend dips)
            lift = lib.floor_lift(self._last_pose) * (1.0 - raise_w)
            if lift > 1e-5:
                if self._last_pose is base:
                    self._last_pose = base.copy()
                self._last_pose.translations[lib.hip, 2] += lift

    def _seated_loop_pose(self, seat: Optional[Seat]) -> Pose:
        clip = self.clips.sit_clip(seat.kind if seat else 'chair')
        lo, hi = clip.marks('sit_loop')
        span = float(hi - lo)
        period = 2.0 * span / clip.fps
        u = (self._seat_t % period) / period  # ping-pong (the loop seam is 5.4 deg)
        frame = lo + span * (2.0 * u if u < 0.5 else 2.0 - 2.0 * u)
        return clip.sample(frame)

    def _seated_weight(self) -> float:
        kind = self._prim['type']
        if kind in ('seated', 'swivel', 'wait_clear'):
            return 1.0
        if kind in ('stand_clip', 'sit_clip'):
            frac = self._prim.get('frac', 0.0)
            return 1.0 - frac if kind == 'stand_clip' else frac
        return 0.0

    # -- output --------------------------------------------------------
    def _root_rotate_deg(self) -> float:
        return math.degrees(self._yaw)

    def _capsule_xyz(self) -> np.ndarray:
        w = self._raise_w
        fwd = self.config.capsule_seated_forward * w
        return np.array([self._x + fwd * math.cos(self._yaw), self._y + fwd * math.sin(self._yaw), self.config.capsule_center_z])

    def _to_world(self, p_skel: np.ndarray) -> np.ndarray:
        """Skeleton-space point -> world (wrapper scale, root yaw + 90 deg, root translation)."""
        th = self._yaw + math.radians(BODY_YAW_OFFSET_DEG)
        c, s = math.cos(th), math.sin(th)
        p = np.asarray(p_skel, dtype=float) * self.config.world_scale
        return np.array([self._x + c * p[0] - s * p[1], self._y + s * p[0] + c * p[1], p[2]])

    def _points(self) -> Dict[str, Tuple[float, float, float]]:
        """World torso / hand / lap points from the current pose (timing-only mode: nominal)."""
        cfg = self.config
        fwd = np.array([math.cos(self._yaw), math.sin(self._yaw)])
        if self._last_pose is None or self.clips is None:
            seated = self._raise_w > 0.5
            hip_z = (0.5 if seated else 0.55) * cfg.height
            torso = (self._x, self._y, 0.75 * cfg.height if not seated else 0.55 * cfg.height)
            hand_xy = np.array([self._x, self._y]) + 0.3 * fwd
            lap_xy = np.array([self._x, self._y]) + 0.25 * fwd
            return {'torso': torso, 'hand': (float(hand_xy[0]), float(hand_xy[1]), 0.5 * cfg.height),
                    'lap': (float(lap_xy[0]), float(lap_xy[1]), hip_z * 0.6 + 0.1), 'head': (self._x, self._y, cfg.height)}
        lib = self.clips
        ids = [lib.joint(n) for n in ('Spine02', 'R_Hand', 'Hip', 'L_Calf', 'R_Calf', 'Head')]
        world = lib.world_of(self._last_pose, ids)
        pts = {n: self._to_world(world[i][0]) for n, i in zip(('torso', 'hand', 'hip', 'lknee', 'rknee', 'head'), ids)}
        knees = 0.5 * (pts['lknee'] + pts['rknee'])
        lap = 0.5 * (pts['hip'] + knees)
        lap[2] = max(pts['hip'][2], knees[2]) + 0.08 * cfg.world_scale  # just above the thighs
        return {'torso': tuple(float(v) for v in pts['torso']), 'hand': tuple(float(v) for v in pts['hand']),
                'lap': tuple(float(v) for v in lap), 'head': tuple(float(v) for v in pts['head'])}

    def _write(self, force: bool = False):
        if self.writer is None:
            return
        self._writes += 1
        every = max(int(self.config.pose_write_every), 1)
        pose = self._last_pose if (force or every == 1 or self._writes % every == 0) else None
        cap = self._capsule_xyz()
        if self._hidden_z:
            cap = cap + np.array([0.0, 0.0, self._hidden_z])
        self.writer.write((self._x, self._y, self._hidden_z), self._root_rotate_deg(), pose, cap, force=force)

    # -- introspection (tests, audits) -------------------------------------
    def seat_points(self, seat: Seat) -> Dict[str, Tuple[float, float, float]]:
        """World (x, y, yaw) where this character starts sitting down on `seat` ('presit': the route
        should end near it, the controller walks the last bit) and where it stands after getting up
        ('standup_end': the next route starts there)."""
        stand = se2_compose((seat.hip_xy[0], seat.hip_xy[1], seat.leave_yaw), self._sit_track(seat, 'stand'))
        return {'presit': self._presit_pose(seat), 'standup_end': stand}

    def current_pose(self) -> Optional[Pose]:
        return self._last_pose

    def root(self) -> Tuple[float, float, float]:
        return (self._x, self._y, self._yaw)


# ----------------------------------------------------------------------
# director
# ----------------------------------------------------------------------

class CharacterDirector:
    """Owns the controllers and the seat registry; one `update` per control step.

    ``update(sim_time, dt, robot_xy, robot_radius)`` passes the robot base as the blocker every
    controller yields to (characters do not yield to each other: the episode's moves never overlap,
    research/scene.md 6.1). Characters update in insertion order (deterministic).
    """

    def __init__(self, controllers: Mapping[str, CharacterController], seats: Optional[SeatRegistry] = None):
        self.controllers: Dict[str, CharacterController] = dict(controllers)
        self.seats = seats if seats is not None else SeatRegistry()
        for ctl in self.controllers.values():
            ctl.seats = self.seats
        self.sim_time = 0.0

    def __getitem__(self, character_id: str) -> CharacterController:
        return self.controllers[character_id]

    def __iter__(self):
        return iter(self.controllers)

    def get(self, character_id: str) -> Optional[CharacterController]:
        return self.controllers.get(character_id)

    def place_initial(self, initial: Mapping[str, Mapping[str, Any]]) -> None:
        """{'P1': {'seat': 'sofa_north'}, 'P2': {'xy': [x, y], 'yaw_deg': 0}} (episode JSON shape)."""
        occupancy = {}
        for cid, spec in initial.items():
            ctl = self.controllers[cid]
            if spec.get('seat'):
                seat = self.seats.get(spec['seat'])
                occupancy[seat.id] = cid
                ctl.place_seated(seat)
            else:
                yaw = math.radians(float(spec['yaw_deg'])) if 'yaw_deg' in spec else float(spec.get('yaw', 0.0))
                ctl.place_standing(spec['xy'], yaw)
        self.seats.set_initial(occupancy)
        self.seats.reset()

    def update(self, sim_time: float, dt: float, robot_xy=None, robot_radius: float = 0.0,
               blockers: Sequence[Tuple[Sequence[float], float]] = ()) -> None:
        self.sim_time = float(sim_time)
        items = list(blockers)
        if robot_xy is not None:
            items.append((robot_xy, float(robot_radius)))
        for ctl in self.controllers.values():
            ctl.update(sim_time, dt, items)

    def command(self, character_id: str, plan: Sequence[Any]) -> None:
        self.controllers[character_id].command(plan)

    def move_to_seat(self, character_id: str, seat_id: str, route: Sequence[Sequence[float]] = ()) -> None:
        """Stand up (if seated), walk `route`, sit on `seat_id`."""
        ctl = self.controllers[character_id]
        plan: List[Any] = []
        if ctl.state == 'seated':
            plan.append('stand_up')
        if route:
            plan.append({'walk': list(route)})
        plan.append({'sit': seat_id})
        ctl.command(plan)

    def pose(self, character_id: str) -> Dict[str, Any]:
        return self.controllers[character_id].pose()

    def poses(self) -> Dict[str, Dict[str, Any]]:
        return {cid: ctl.pose() for cid, ctl in self.controllers.items()}

    def nearest(self, point: Sequence[float], max_distance: float, key: str = 'receive') -> Optional[str]:
        """Character whose current `key` point (default: the handover point) is nearest to `point`
        within `max_distance` (3-D when `point` has z, else planar); None when nobody is in range."""
        p = np.asarray(point, dtype=float)
        best, best_d = None, math.inf
        for cid, ctl in self.controllers.items():
            q = np.asarray(ctl.pose()[key], dtype=float)
            d = float(np.linalg.norm(p[:3] - q[:3])) if len(p) >= 3 else float(np.linalg.norm(p[:2] - q[:2]))
            if d <= max_distance and d < best_d:
                best, best_d = cid, d
        return best

    def reset(self) -> None:
        self.seats.reset()
        for ctl in self.controllers.values():
            ctl.reset()
        self.seats.reset()

    def drain_events(self) -> List[Dict[str, Any]]:
        out = []
        for ctl in self.controllers.values():
            out.extend(ctl.drain_events())
        return sorted(out, key=lambda e: e['t'])

    def status(self) -> Dict[str, Any]:
        return {'seats': self.seats.snapshot(),
                'characters': {cid: {k: v for k, v in ctl.pose().items() if k in ('xy', 'yaw', 'state', 'seat', 'yielding', 'arrived')}
                               for cid, ctl in self.controllers.items()}}

    def filter_contacts(self, stage, link_paths):
        """Removed: character/robot contacts remain enabled."""
        if link_paths:
            raise ValueError("Character contact exemptions were removed")

    @classmethod
    def from_episode(cls, stage, episode: Mapping[str, Any], manifest: Mapping[str, Any], clips_root,
                     prefix: str = '/Root', character_ids: Optional[Sequence[str]] = None,
                     load_clips: bool = True) -> 'CharacterDirector':
        """Build controllers + seats from the episode JSON and the characters manifest.

        ``clips_root``: the folder holding ``clips/baked/<ID>`` (normally the characters manifest's folder,
        ``objects/characters`` of the HERA scene: `assets.scene_manifest_paths(assets.hera_scene_dir(scene_id))`).
        ``prefix``: '/Root' in the scene file,
        '/World/env_0/scene' in the runtime. Paths: the episode's ``characters.<ID>.root`` /
        ``.collider`` (relative to the scene root), else the manifest's ``placement_prim`` /
        ``collider_prim`` templates; the SkelAnimation is the ``HeraAnim`` prim under the placement.
        ``stage=None`` builds state machines only (unit tests with fakes).
        """
        from pathlib import Path

        seats = SeatRegistry(Seat.from_config(sid, cfg) for sid, cfg in episode.get('seats', {}).items()
                             if isinstance(cfg, Mapping))
        chars = manifest['characters']
        episode_chars = {k: v for k, v in episode.get('characters', {}).items() if isinstance(v, Mapping)}
        ids = list(character_ids) if character_ids else [c for c in (episode_chars or chars) if c in chars]
        placement = manifest.get('placement_prim', {}).get('path', '/Root/HERA/Characters/{id}')
        collider = manifest.get('collider_prim', {}).get('path', '/Root/HERA/Characters/{id}_collider')
        controllers = {}
        for cid in ids:
            entry = chars[cid]
            spec = episode_chars.get(cid, {})
            root_path = f"{prefix}/{spec['root']}" if spec.get('root') else placement.replace('{id}', cid).replace('/Root', prefix, 1)
            collider_path = (f"{prefix}/{spec['collider']}" if spec.get('collider')
                             else collider.replace('{id}', cid).replace('/Root', prefix, 1))
            anim_path = find_anim_path(stage, root_path, entry.get('anim_rel')) if stage is not None else None
            lib = ClipLibrary.load(Path(clips_root) / entry['clips_dir']) if load_clips else None
            controllers[cid] = CharacterController(stage, cid, root_path, anim_path, collider_path, lib,
                                                   CharacterConfig.from_manifest(entry))
        director = cls(controllers, seats)
        initial = {cid: dict(spec.get('initial', {})) for cid, spec in episode_chars.items() if cid in controllers}
        director.place_initial({cid: spec for cid, spec in initial.items() if spec})
        return director


def find_anim_path(stage, root_path: str, anim_rel: Optional[str] = None, name: str = 'HeraAnim') -> str:
    """The character's SkelAnimation under its placement: ``root/anim_rel``, ``root/<child>/anim_rel``
    (the scene builder references the wrapper on a child prim), or the first prim named `name`."""
    from pxr import Usd, UsdSkel

    candidates = []
    if anim_rel:
        candidates.append(f'{root_path}/{anim_rel}')
        root = stage.GetPrimAtPath(root_path)
        if root and root.IsValid():
            candidates += [f'{child.GetPath()}/{anim_rel}' for child in root.GetChildren()]
    for path in candidates:
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid() and prim.IsA(UsdSkel.Animation):
            return path
    root = stage.GetPrimAtPath(root_path)
    if root and root.IsValid():
        for prim in Usd.PrimRange(root):
            if prim.GetName() == name and prim.IsA(UsdSkel.Animation):
                return str(prim.GetPath())
    raise ValueError(f'no SkelAnimation {name!r} under {root_path}')
