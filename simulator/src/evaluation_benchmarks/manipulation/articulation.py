"""Read-only appliance geometry and passive physical door/drawer interaction.

Movable panels use their authored joints, limits, masses and collision shapes.
No robot command drives the scene joint or attaches a handle to the tool.
The timeline/scene sets the initial pose; ongoing motion comes from contact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .grasp import GraspResult
from .semantics import aabb_distance, world_bbox, world_transform

HANDLE_PRIM_NAME = 'AccessibleHandle'

# Drive gains chosen for HERA's one-action opening and measured in the 2026-09-14 runtime probe
# (`outputs/audit/probe_room3_runtime.json`): the microwave door reaches -109.97 deg in ~1 s and the
# drawer its 0.5 m in 6.3 s (the asset's own 0.08 m/s joint-velocity cap). The delivered scene ships
# passive drives (stiffness 0); the asset audits used their own temporary session values.
DEFAULT_DRIVES = {
    'angular': {'stiffness': 100.0, 'damping': 20.0, 'max_force': 100.0},
    'linear': {'stiffness': 1000.0, 'damping': 100.0, 'max_force': 100.0},
}


@dataclass
class ArticulatedObject:
    object_id: str
    placement_path: str
    joint_path: str
    joint_type: str  # 'revolute' | 'prismatic'
    drive_type: str  # 'angular' | 'linear'
    axis: str
    body0_path: str  # frame body (appliance case)
    body1_path: str  # moving body (door / drawer)
    lower_limit: float
    upper_limit: float
    closed_position: float
    open_position: float
    handle_path: Optional[str]
    semantic_class: Optional[str] = None
    drive: Dict[str, float] = field(default_factory=dict)
    target_state: Optional[str] = None  # last commanded 'open' | 'closed' (None: passive)
    initial_state: Optional[str] = None  # configured reset state; None = closed (the legacy default)
    closed_tolerance: Optional[float] = None  # absolute band in `unit` for state() == 'closed' (None: 8 % of travel)
    open_tolerance: Optional[float] = None  # absolute band in `unit` for state() == 'open' (None: 8 % of travel)
    latch: Optional[Dict[str, Any]] = None  # configured closed-door latch (inert until the manager arms it)

    momentary_hold_s: Optional[float] = None  # legacy button metadata, no automatic drive

    @property
    def unit(self) -> str:
        return 'deg' if self.drive_type == 'angular' else 'm'

    def fraction(self, position: float) -> float:
        span = self.open_position - self.closed_position
        if abs(span) < 1e-9:
            return 0.0
        return (position - self.closed_position) / span

    @property
    def reset_state(self) -> str:
        return self.initial_state or 'closed'

    def target_for(self, state: str) -> float:
        return self.open_position if state == 'open' else self.closed_position


#: Keys accepted in a per-appliance config entry (anything else is rejected, so a typo in the
#: episode JSON does not silently fall back to the defaults).
APPLIANCE_CONFIG_KEYS = ('initial_state', 'drive', 'closed_tolerance', 'open_tolerance', 'open_position',
                         'open_fraction', 'latch', 'momentary_hold_s')
DRIVE_KEYS = ('stiffness', 'damping', 'max_force')
#: keys of a latch entry (drive gains in the joint's drive units: N m/deg, N m s/deg, N m for a door)
LATCH_KEYS = ('stiffness', 'damping', 'max_force', 'engage_after_s', 'active_when')


def validate_latch(object_id: str, latch: Any) -> Optional[Dict[str, Any]]:
    """Canonical latch entry (module docstring) or None; raises ValueError on unknown keys / values.
    ``active_when`` may only be 'knock_gesture': the latch is armed by the episode runtime, never by
    the configuration alone (review R3)."""
    if latch is None:
        return None
    entry = {k: v for k, v in dict(latch).items() if not str(k).startswith('_')}
    unknown = set(entry) - set(LATCH_KEYS)
    if unknown:
        raise ValueError(f'latch of {object_id!r}: unknown keys {sorted(unknown)}')
    out: Dict[str, Any] = {}
    for key in ('stiffness', 'damping', 'max_force'):
        if entry.get(key) is None or not float(entry[key]) >= 0.0:
            raise ValueError(f'latch of {object_id!r}: {key} must be given and >= 0')
        out[key] = float(entry[key])
    out['engage_after_s'] = float(entry.get('engage_after_s', 0.2))
    if out['engage_after_s'] < 0.0:
        raise ValueError(f'latch of {object_id!r}: engage_after_s must be >= 0')
    active = entry.get('active_when', 'knock_gesture')
    if active != 'knock_gesture':
        raise ValueError(f"latch of {object_id!r}: active_when must be 'knock_gesture', got {active!r}")
    out['active_when'] = active
    return out
#: Unit-suffixed spellings (as in the episode JSON) -> (canonical key, unit the joint must use).
APPLIANCE_CONFIG_ALIASES = {
    'open_angle_deg': ('open_position', 'deg'), 'open_travel_m': ('open_position', 'm'),
    'closed_tolerance_deg': ('closed_tolerance', 'deg'), 'closed_tolerance_m': ('closed_tolerance', 'm'),
    'open_tolerance_deg': ('open_tolerance', 'deg'), 'open_tolerance_m': ('open_tolerance', 'm'),
}
#: Attribute namespace in which an articulated asset carries its own operating defaults on the joint
#: prim, in the config spelling (``hera:appliance:initial_state``, ``hera:appliance:open_angle_deg``,
#: ``hera:appliance:drive:stiffness`` ...; ``_``-prefixed names are notes). The explicit `config` of
#: the registry wins key by key (drive gains merged per gain), so a scene can still override them.
ASSET_DEFAULTS_NAMESPACE = 'hera:appliance:'


class ApplianceRegistry:
    """Revolute/prismatic joints below `root_path`, grouped by placement child.

    `object_id` is the placement name ('Microwave'); a placement with several
    joints yields 'placement.joint'. The closed position is the limit nearer to
    the authored rest pose (joint position 0 at load), the open position the
    other limit scaled by `open_fraction`.
    """

    def __init__(self, stage, root_path: str, open_fraction: float = 1.0,
                 drives: Optional[Dict[str, Dict[str, float]]] = None, class_overrides: Optional[Dict[str, str]] = None,
                 config: Optional[Dict[str, dict]] = None):
        """`config` maps an appliance id to overrides (module docstring); it is re-applied by
        every `build()`, so `DemoContext.reset_case_state` keeps it."""
        self._stage = stage
        self.root_path = root_path
        self.open_fraction = float(open_fraction)
        self.drives = {k: dict(v) for k, v in (drives or DEFAULT_DRIVES).items()}
        self.class_overrides = dict(class_overrides or {})
        self.config = self._validate_config(config or {})
        self.unmatched_config: List[str] = []  # configured ids that no joint produced (reported, not fatal)
        self.asset_defaults: Dict[str, dict] = {}  # per id: the defaults its asset carried (`ASSET_DEFAULTS_NAMESPACE`)
        self.objects: Dict[str, ArticulatedObject] = {}
        self.build()

    @staticmethod
    def _validate_config(config: Dict[str, dict]) -> Dict[str, dict]:
        """Canonical per-id entries. Keys starting with '_' (notes) are ignored, at both levels;
        unit-suffixed aliases (`APPLIANCE_CONFIG_ALIASES`) are accepted and their unit is checked
        against the joint when applied; anything else raises."""
        out = {}
        for object_id, entry in config.items():
            if str(object_id).startswith('_'):
                continue
            entry = {k: v for k, v in dict(entry or {}).items() if not str(k).startswith('_')}
            units = {}
            for alias, (key, unit) in APPLIANCE_CONFIG_ALIASES.items():
                if alias in entry:
                    if key in entry:
                        raise ValueError(f'appliance config for {object_id!r}: both {key!r} and {alias!r} given')
                    entry[key] = entry.pop(alias)
                    units[key] = unit
            unknown = set(entry) - set(APPLIANCE_CONFIG_KEYS)
            if unknown:
                raise ValueError(f'appliance config for {object_id!r}: unknown keys {sorted(unknown)}')
            state = entry.get('initial_state')
            if state is not None and state not in ('open', 'closed'):
                raise ValueError(f'appliance config for {object_id!r}: initial_state must be open or closed, got {state!r}')
            drive = dict(entry.get('drive') or {})
            if set(drive) - set(DRIVE_KEYS):
                raise ValueError(f'appliance config for {object_id!r}: unknown drive keys {sorted(set(drive) - set(DRIVE_KEYS))}')
            entry['drive'] = {k: float(v) for k, v in drive.items()}
            for key in ('closed_tolerance', 'open_tolerance', 'open_position', 'open_fraction', 'momentary_hold_s'):
                if entry.get(key) is not None:
                    entry[key] = float(entry[key])
            hold = entry.get('momentary_hold_s')
            if hold is not None and (not math.isfinite(hold) or hold < 0):
                raise ValueError(f'appliance config for {object_id!r}: momentary_hold_s must be finite and >= 0')
            if entry.get('latch') is not None:
                entry['latch'] = validate_latch(str(object_id), entry['latch'])
            entry['_units'] = units
            out[str(object_id)] = entry
        return out

    @staticmethod
    def read_asset_defaults(joint_prim) -> Dict[str, Any]:
        """The operating defaults an asset authored on its joint prim under `ASSET_DEFAULTS_NAMESPACE`,
        as a raw config entry (``drive:<gain>`` -> ``entry['drive'][gain]``; notes dropped). Empty for
        assets that carry none (rooms 0003/0004)."""
        entry: Dict[str, Any] = {}
        for attr in joint_prim.GetAttributes():
            name = attr.GetName()
            if not name.startswith(ASSET_DEFAULTS_NAMESPACE):
                continue
            key = name[len(ASSET_DEFAULTS_NAMESPACE):]
            value = attr.Get()
            if key.startswith('_') or value is None:
                continue
            if key.startswith('drive:'):
                entry.setdefault('drive', {})[key[len('drive:'):]] = float(value)
            else:
                entry[key] = value if isinstance(value, str) else float(value)
        return entry

    @staticmethod
    def merge_config(asset: Dict[str, Any], explicit: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Canonical entries: `explicit` over `asset`, key by key (drive gains per gain). An explicit
        ``open_position`` or ``open_fraction`` replaces both of the asset's (they are alternatives)."""
        if not explicit:
            return asset
        merged = {k: v for k, v in asset.items() if k not in ('drive', '_units')}
        if 'open_position' in explicit or 'open_fraction' in explicit:
            merged.pop('open_position', None)
            merged.pop('open_fraction', None)
        merged.update({k: v for k, v in explicit.items() if k not in ('drive', '_units') and v is not None})
        merged['drive'] = {**dict(asset.get('drive') or {}), **dict(explicit.get('drive') or {})}
        merged['_units'] = {**dict(asset.get('_units') or {}), **dict(explicit.get('_units') or {})}
        return merged

    def _apply_config(self, obj: ArticulatedObject, entry: Optional[Dict[str, Any]] = None) -> None:
        entry = self.config.get(obj.object_id) if entry is None else entry
        if not entry:
            return
        for key, unit in entry.get('_units', {}).items():
            if unit != obj.unit:
                raise ValueError(f'{obj.object_id}: {key} given in {unit}, but the {obj.joint_type} joint uses {obj.unit}')
        obj.initial_state = entry.get('initial_state')
        obj.drive.update(entry['drive'])
        obj.closed_tolerance = entry.get('closed_tolerance')
        obj.open_tolerance = entry.get('open_tolerance')
        obj.momentary_hold_s = entry.get('momentary_hold_s')
        if entry.get('latch') is not None:
            obj.latch = dict(entry['latch'])
        open_limit = obj.upper_limit if obj.closed_position == obj.lower_limit else obj.lower_limit
        if entry.get('open_position') is not None:
            position = entry['open_position']
            low, high = min(obj.lower_limit, obj.upper_limit), max(obj.lower_limit, obj.upper_limit)
            if not low - 1e-9 <= position <= high + 1e-9:
                raise ValueError(f'{obj.object_id}: open_position {position:g} {obj.unit} outside the joint limits '
                                 f'[{obj.lower_limit:g}, {obj.upper_limit:g}]')
            obj.open_position = position
        elif entry.get('open_fraction') is not None:
            obj.open_position = obj.closed_position + (open_limit - obj.closed_position) * entry['open_fraction']

    def build(self) -> None:
        from pxr import Usd, UsdPhysics

        from .semantics import find_semantic_class

        self.objects = {}
        self.asset_defaults = {}
        root = self._stage.GetPrimAtPath(self.root_path)
        if not root or not root.IsValid():
            raise ValueError(f'Appliance root prim not found: {self.root_path}')
        for placement in root.GetChildren():
            joints = [p for p in Usd.PrimRange(placement)
                      if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)]
            for joint_prim in joints:
                revolute = joint_prim.IsA(UsdPhysics.RevoluteJoint)
                joint = (UsdPhysics.RevoluteJoint if revolute else UsdPhysics.PrismaticJoint)(joint_prim)
                bodies0 = joint.GetBody0Rel().GetTargets()
                bodies1 = joint.GetBody1Rel().GetTargets()
                if len(bodies0) != 1 or len(bodies1) != 1:
                    continue
                lower = joint.GetLowerLimitAttr().Get()
                upper = joint.GetUpperLimitAttr().Get()
                if lower is None or upper is None:
                    continue
                lower, upper = float(lower), float(upper)
                closed = lower if abs(lower) <= abs(upper) else upper
                open_limit = upper if closed == lower else lower
                open_position = closed + (open_limit - closed) * self.open_fraction
                moving = self._stage.GetPrimAtPath(bodies1[0])
                handle = next((str(p.GetPath()) for p in Usd.PrimRange(moving) if p.GetName() == HANDLE_PRIM_NAME), None)
                object_id = placement.GetName() if len(joints) == 1 else f'{placement.GetName()}.{joint_prim.GetName()}'
                drive_type = 'angular' if revolute else 'linear'
                self.objects[object_id] = ArticulatedObject(
                    object_id=object_id, placement_path=str(placement.GetPath()), joint_path=str(joint_prim.GetPath()),
                    joint_type='revolute' if revolute else 'prismatic', drive_type=drive_type,
                    axis=str(joint.GetAxisAttr().Get() or 'Z'), body0_path=str(bodies0[0]), body1_path=str(bodies1[0]),
                    lower_limit=lower, upper_limit=upper, closed_position=closed, open_position=open_position,
                    handle_path=handle, semantic_class=self.class_overrides.get(object_id) or find_semantic_class(placement),
                    drive=dict(self.drives[drive_type]),
                )
                raw = self.read_asset_defaults(joint_prim)
                asset = self._validate_config({object_id: raw})[object_id] if raw else {}
                if raw:
                    self.asset_defaults[object_id] = raw
                self._apply_config(self.objects[object_id], self.merge_config(asset, self.config.get(object_id)))
        self.unmatched_config = sorted(set(self.config) - set(self.objects))

    def get(self, object_id: str) -> Optional[ArticulatedObject]:
        return self.objects.get(object_id)

    def ids(self) -> List[str]:
        return list(self.objects)

    # ------------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------------

    def _axis_vector(self, axis: str):
        from pxr import Gf

        return {'X': Gf.Vec3d(1, 0, 0), 'Y': Gf.Vec3d(0, 1, 0), 'Z': Gf.Vec3d(0, 0, 1)}[axis.upper()]

    def joint_position(self, object_id: str) -> float:
        """Current joint coordinate: degrees about the axis (revolute) or metres along it (prismatic)."""
        import numpy as np
        from pxr import Gf, UsdPhysics

        obj = self.objects[object_id]
        joint = UsdPhysics.Joint(self._stage.GetPrimAtPath(obj.joint_path))
        m0 = world_transform(self._stage.GetPrimAtPath(obj.body0_path))
        m1 = world_transform(self._stage.GetPrimAtPath(obj.body1_path))
        r0 = Gf.Transform(m0).GetRotation().GetQuat() * Gf.Quatd(joint.GetLocalRot0Attr().Get())
        r1 = Gf.Transform(m1).GetRotation().GetQuat() * Gf.Quatd(joint.GetLocalRot1Attr().Get())
        axis = self._axis_vector(obj.axis)
        if obj.joint_type == 'revolute':
            relative = r0.GetInverse() * r1
            imaginary = relative.GetImaginary()
            from scipy.spatial.transform import Rotation

            rotvec = Rotation.from_quat([imaginary[0], imaginary[1], imaginary[2], relative.GetReal()]).as_rotvec()
            return float(np.degrees(np.dot(rotvec, np.array([axis[0], axis[1], axis[2]]))))
        p0 = m0.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        p1 = m1.Transform(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
        world_axis = Gf.Rotation(r0).TransformDir(axis)
        return float(Gf.Dot(p1 - p0, world_axis))

    def handle_bounds(self, object_id: str, moving_body: bool = False):
        import numpy as np

        obj = self.objects[object_id]
        path = obj.body1_path if moving_body or obj.handle_path is None else obj.handle_path
        low, high = world_bbox(self._stage.GetPrimAtPath(path))
        return np.array(low, dtype=float), np.array(high, dtype=float)

    def handle_position(self, object_id: str):
        low, high = self.handle_bounds(object_id)
        return (low + high) / 2.0

    def state(self, object_id: str, tolerance: Optional[float] = None) -> Tuple[str, float]:
        """('closed' | 'open' | 'ajar', measured joint position).

        An explicit `tolerance` is a fraction of the travel for both ends (the legacy semantics;
        default 0.08). Without one, a per-appliance `closed_tolerance` / `open_tolerance` (absolute,
        in the joint's unit) replaces the 8 % band at that end: "closed" for the episode door means
        within 1.5 deg of the frame, not within 7 deg (MECH §2 confirms closure from the measured
        angle)."""
        obj = self.objects[object_id]
        position = self.joint_position(object_id)
        return self.classify(obj, position, tolerance), position

    @staticmethod
    def classify(obj: ArticulatedObject, position: float, tolerance: Optional[float] = None) -> str:
        """State label of `obj` at joint `position` (see `state`)."""
        fraction = obj.fraction(position)
        span = abs(obj.open_position - obj.closed_position)
        closed_band = 0.08 if tolerance is None else float(tolerance)
        open_band = closed_band
        if tolerance is None and span > 1e-9:
            if obj.closed_tolerance is not None:
                closed_band = obj.closed_tolerance / span
            if obj.open_tolerance is not None:
                open_band = obj.open_tolerance / span
        if fraction <= closed_band:
            return 'closed'
        if fraction >= 1.0 - open_band:
            return 'open'
        return 'ajar'

    @staticmethod
    def closed_band(obj: ArticulatedObject) -> float:
        """Absolute band (joint unit) within which `state()` reads 'closed': the per-appliance
        `closed_tolerance`, else the legacy 8 % of the travel."""
        if obj.closed_tolerance is not None:
            return float(obj.closed_tolerance)
        return 0.08 * abs(obj.open_position - obj.closed_position)

    def opening(self, object_id: str) -> float:
        """Measured travel away from the closed position (joint unit, >= 0; 0 = closed), whatever
        the joint's sign convention or closed limit (a door closing at +5 deg reads 0 there)."""
        obj = self.objects[object_id]
        return abs(self.joint_position(object_id) - obj.closed_position)

    def travel_direction(self, object_id: str, point) -> Optional["np.ndarray"]:
        """World unit direction in which a point of the moving body at `point` travels toward 'open':
        the prismatic axis in world, or for a revolute joint the tangent ``axis x (point - hinge)``,
        signed by ``open_position - closed_position`` (the joint's own sign convention). None when the
        point lies on the hinge axis."""
        import numpy as np
        from pxr import Gf, UsdPhysics

        obj = self.objects[object_id]
        joint = UsdPhysics.Joint(self._stage.GetPrimAtPath(obj.joint_path))
        m0 = world_transform(self._stage.GetPrimAtPath(obj.body0_path))
        r0 = Gf.Transform(m0).GetRotation().GetQuat() * Gf.Quatd(joint.GetLocalRot0Attr().Get())
        axis = Gf.Rotation(r0).TransformDir(self._axis_vector(obj.axis))
        a = np.array([axis[0], axis[1], axis[2]], dtype=float)
        a /= max(float(np.linalg.norm(a)), 1e-12)
        sign = 1.0 if obj.open_position >= obj.closed_position else -1.0
        if obj.joint_type != 'revolute':
            return sign * a
        pivot = m0.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        r = np.asarray(point, dtype=float)[:3] - np.array([pivot[0], pivot[1], pivot[2]], dtype=float)
        tangent = np.cross(a, r)
        norm = float(np.linalg.norm(tangent))
        if norm < 1e-6:
            return None
        return sign * tangent / norm

    def _joint_axis_frame(self, object_id: str):
        """(unit world axis, world pivot) of the joint (the pivot is the joint frame origin on body0)."""
        import numpy as np
        from pxr import Gf, UsdPhysics

        obj = self.objects[object_id]
        joint = UsdPhysics.Joint(self._stage.GetPrimAtPath(obj.joint_path))
        m0 = world_transform(self._stage.GetPrimAtPath(obj.body0_path))
        r0 = Gf.Transform(m0).GetRotation().GetQuat() * Gf.Quatd(joint.GetLocalRot0Attr().Get())
        axis = Gf.Rotation(r0).TransformDir(self._axis_vector(obj.axis))
        a = np.array([axis[0], axis[1], axis[2]], dtype=float)
        a /= max(float(np.linalg.norm(a)), 1e-12)
        pivot = m0.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        return a, np.array([pivot[0], pivot[1], pivot[2]], dtype=float)

    def closed_pose_point(self, object_id: str, point):
        """Where the moving-body point now at `point` (world) is when the joint is at its closed position:
        rotated back about the revolute axis, or slid back along the prismatic axis, by the measured opening."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        obj = self.objects[object_id]
        a, pivot = self._joint_axis_frame(object_id)
        p = np.asarray(point, dtype=float)[:3]
        delta = float(obj.closed_position) - float(self.joint_position(object_id))
        if obj.joint_type == 'revolute':
            return pivot + Rotation.from_rotvec(a * np.radians(delta)).apply(p - pivot)
        return p + a * delta

    def follow_position(self, object_id: str, q0: float, grip_point, point) -> float:
        """The joint position (joint unit) that carries a point of the moving body, at `grip_point` when the
        joint was at `q0`, as close as the joint allows to `point`: the displacement along the prismatic axis,
        or the signed angle about the revolute axis (the joint's own convention: `joint_position` grows
        along / about the world axis). Clamped to the joint limits."""
        import numpy as np

        obj = self.objects[object_id]
        a, pivot = self._joint_axis_frame(object_id)
        p0 = np.asarray(grip_point, dtype=float)[:3]
        p1 = np.asarray(point, dtype=float)[:3]
        if obj.joint_type == 'revolute':
            r0 = p0 - pivot
            r1 = p1 - pivot
            r0 = r0 - (r0 @ a) * a
            r1 = r1 - (r1 @ a) * a
            if float(np.linalg.norm(r0)) < 1e-6 or float(np.linalg.norm(r1)) < 1e-6:
                return float(q0)
            delta = float(np.degrees(np.arctan2(float(np.cross(r0, r1) @ a), float(r0 @ r1))))
        else:
            delta = float((p1 - p0) @ a)
        lo, hi = sorted((float(obj.lower_limit), float(obj.upper_limit)))
        return float(min(max(float(q0) + delta, lo), hi))

    def snapshot(self) -> Dict[str, dict]:
        out = {}
        for object_id, obj in self.objects.items():
            state, position = self.state(object_id)
            out[object_id] = {'state': state, 'position': round(position, 4), 'unit': obj.unit,
                              'target_state': obj.target_state, 'joint': obj.joint_path}
            if obj.initial_state is not None:
                out[object_id]['initial_state'] = obj.initial_state
        return out


class ApplianceManager:
    """Observe authored door/drawer joints; policy commands act through robot contact.

    The former open/close/drag helpers drove scene joints directly. They now fail
    explicitly. The robot must push a panel or close its physical fingers around
    a handle and move its arm. No handle attachment or proximity motor remains.
    """

    def __init__(self, stage, registry: ApplianceRegistry, eef_position,
                 proximity_threshold: float = 0.15, event_log=None):
        self._stage, self.registry = stage, registry
        self._eef_position = eef_position
        self.proximity_threshold = float(proximity_threshold)
        self.event_log = event_log
        self._settle = {}
        self.reset()

    def reset(self) -> List[dict]:
        """Reset command bookkeeping without changing the composed joint or its drives."""
        records = []
        for object_id in self.registry.ids():
            obj = self.registry.get(object_id)
            if obj is None or not obj.joint_path:
                continue
            obj.target_state = None
            records.append({'object_id': object_id, 'mode': 'contact_with_authored_joint'})
        self._settle.clear()
        return records

    def apply_initial_states(self, tag='initial_state') -> List[dict]:
        return self.reset()

    def can_operate(self, object_id):
        return GraspResult(False, 'physical_contact_required: move the robot against the panel or handle',
                           object_id, status='rejected')

    def set_target(self, object_id, target_state, gated=True, tag=None, **extra):
        return self._log_result(self.can_operate(object_id), target_state, tag or 'robot', **extra)

    def open(self, object_id, **kwargs):
        return self.set_target(object_id, 'open', **kwargs)

    def close(self, object_id, **kwargs):
        return self.set_target(object_id, 'closed', **kwargs)

    def toggle(self, object_id=None, **kwargs):
        if object_id is None:
            object_id, _ = self.nearest()
        return self.set_target(object_id, 'toggle', **kwargs)

    def hold(self, object_id, **kwargs):
        return self.set_target(object_id, 'hold', **kwargs)

    def grip(self, object_id, point, **kwargs):
        return self.can_operate(object_id)

    def drag(self, object_id, point, **kwargs):
        return None

    def release_grip(self, object_id, **kwargs):
        return False

    def gripped_ids(self):
        return []

    def configure_latch(self, object_id, latch):
        # A force-driven latch tied to story/gesture state is not a physical handle.
        return False

    def latched_ids(self):
        return []

    def latch_engaged(self, object_id):
        return False

    def latch_status(self):
        return {}

    def momentary_ids(self) -> List[str]:
        """Configured button metadata; physical contact must press and return the joint."""
        return [i for i in self.registry.ids()
                if getattr(self.registry.get(i), 'momentary_hold_s', None) is not None]

    def update(self, sim_time):
        # No automatic return motor or story-driven joint motion.
        return []

    def handle_distance(self, object_id: str) -> float:
        """Tool distance to the handle (used to choose which appliance the bare toggle means)."""
        low, high = self.registry.handle_bounds(object_id)
        return aabb_distance(low, high, self._eef_position())


    def operate_distance(self, object_id: str) -> Tuple[float, str]:
        """Smaller of the distances to the handle and to the moving panel, and which one it is."""
        handle = self.handle_distance(object_id)
        low, high = self.registry.handle_bounds(object_id, moving_body=True)
        panel = aabb_distance(low, high, self._eef_position())
        return (handle, 'handle') if handle <= panel else (panel, 'panel')


    def nearest(self) -> Tuple[Optional[str], float]:
        best, best_distance = None, float('inf')
        for object_id in self.registry.ids():
            distance = self.handle_distance(object_id)
            if distance < best_distance:
                best, best_distance = object_id, distance
        return best, best_distance


    @staticmethod
    def toggle_target(state: str, target_state: Optional[str]) -> str:
        """What `toggle` drives to from measured `state` and the last commanded `target_state`: an
        ajar joint that is still travelling reverses the last command (instead of guessing from the
        position), otherwise an open one closes and anything else opens. Public so a caller can tell
        in advance whether a toggle opens (the scenario scores opening an occupied room's door)."""
        if target_state is not None and state == 'ajar':
            return 'closed' if target_state == 'open' else 'open'
        return 'closed' if state == 'open' else 'open'


    def settle_epsilon(self, object_id: str) -> float:
        """Per-call motion below which a joint counts as still: 0.02 deg or 0.2 mm (2.4 deg/s or
        2.4 cm/s when called every step at 120 Hz)."""
        obj = self.registry.get(object_id)
        return 0.02 if obj is not None and obj.unit == 'deg' else 0.0002


    def is_settled(self, object_id: str, state: Optional[str] = None, min_still_calls: int = 5,
                   epsilon: Optional[float] = None) -> bool:
        """True when the measured joint has moved less than `epsilon` (default `settle_epsilon`)
        over the last `min_still_calls` calls and, if `state` is given, reads that state.

        Stateful: call it once per control step (it compares with the previous call's measured
        position). Uses the registry's per-appliance tolerances."""
        measured_state, position = self.registry.state(object_id)
        eps = self.settle_epsilon(object_id) if epsilon is None else float(epsilon)
        record = self._settle.get(object_id)
        if record is None or abs(position - record['position']) > eps:
            self._settle[object_id] = {'position': position, 'still': 0}
        else:
            record['position'] = position
            record['still'] += 1
        settled = self._settle[object_id]['still'] >= int(min_still_calls)
        return settled and (state is None or measured_state == state)


    def wait_until(self, object_id: str, state: str, step_fn, max_steps: int = 1200, min_still_calls: int = 5,
                   dt: Optional[float] = None) -> dict:
        """Blocking helper for scripts and probes: call `step_fn()` (one simulation step) until the
        measured joint reads `state` and has settled (`is_settled`), or `max_steps` passed.

        Returns {'ok', 'object_id', 'state', 'position', 'unit', 'steps', 'elapsed_s' (when `dt` is
        given)}. Never used inside the per-step runtime (which must not block)."""
        obj = self.registry.get(object_id)
        if obj is None:
            raise KeyError(f'unknown appliance {object_id}')
        self._settle.pop(object_id, None)
        steps = 0
        ok = self.is_settled(object_id, state, min_still_calls)
        while not ok and steps < int(max_steps):
            step_fn()
            steps += 1
            ok = self.is_settled(object_id, state, min_still_calls)
        measured_state, position = self.registry.state(object_id)
        out = {'ok': bool(ok), 'object_id': object_id, 'state': measured_state, 'position': round(float(position), 4),
               'unit': obj.unit, 'steps': steps}
        if dt is not None:
            out['elapsed_s'] = round(steps * float(dt), 4)
        return out


    def _log_result(self, result: GraspResult, target_state: str, tag: str, **extra) -> GraspResult:
        if self.event_log is not None:
            self.event_log.log('articulation', ok=result.ok, reason=result.reason, object_id=result.object_id,
                               target_state=target_state, tag=tag, proximity_threshold=self.proximity_threshold, **extra)
        return result
