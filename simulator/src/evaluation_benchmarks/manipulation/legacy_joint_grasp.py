"""Magic grasp / release primitives (Milestone 3).

A joint connects the end-effector link to the object's rigid-body prim.
The held object stays physical: its colliders remain on so that things resting
in or on it (a spoon in the carried bowl, a vase on the carried book) keep
their support and the object cannot pass through tables or benches; only the
robot<->object contact pair is filtered (``UsdPhysics.FilteredPairsAPI``), which
is what stops the gripper geometry from fighting the joint. Utensils snap to the
fingertip point on a fixed joint. Upright objects (bowl, book, vase, crab) are
attached where they stand, levelled, on a *torque-limited pinch*: a D6 joint
whose only free axis is the horizontal pinch line, driven level with a torque
capacity rated for the object's own weight (``pinch_torque_factor`` times its
gravity moment). A passenger — the vase on the book — exceeds the capacity, the
book sags about the pinch line and the vase slides off, exactly the failure the
benchmark asks the robot to avoid; once the load is gone the drive returns the
book to level. Release removes the joint and the contact filter. The
benchmark-level API does not expose this mechanism.

All edits are authored into the stage's SESSION layer, so the grasp state can
never leak into a saved USD file.

Episode extensions:
- ``GraspAnchor``: an object with a child prim of that name (a caddy's handle, a
  tray's rim point) is pinched/attached there instead of at its bounding-box rim;
- ``carry_overrides``: per-class or per-id carry options (``pinch_torque_factor``,
  ``pinch_stiffness``, ``pinch_damping``, ``pinch_angular_damping``, ``pinch_limit_deg``, ``upright_attach``,
  ``carry_mode``, ``use_grasp_anchor``), e.g. a rigid hold for the loaded container;
- ``access_check``: a hook ``object_id -> GraspResult | None`` consulted by
  ``can_grasp``/``magic_grasp`` and the nearest-object search (visibility gating,
  through-panel rejection; ``scenario.perception``);
- listeners (``add_listener``) notified around grasp/release/place, so scenario
  mechanisms (``scenario.containers``) can keep their own joints consistent;
- ``release_in_place`` (drop where it is, motion stopped) next to ``magic_release``
  (drop where it is, keeping the hand's motion) and ``magic_place`` (any pose).

Requirements:
- use_fabric=False (PhysX/USD transform sync in both directions);
- pxr/omni available (call only after SimulationApp startup — imports are
  deferred accordingly).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .semantics import CARRY_UPRIGHT, REACH_METRICS, ObjectRegistry, world_bbox, world_transform

RELEASE_TAG_INTENTIONAL = 'intentional'
GRASP_ANCHOR_NAME = 'GraspAnchor'
#: Options `carry_overrides` may set per class or per object id (see `GraspManager.carry_options`).
UPRIGHT_ATTACH_MODES = ('in_place', 'snap', 'attach')
#: below this horizontal pinch-to-mass lever the pinch line is taken across the hand, not from the lever
PINCH_MIN_LEVER_M = 0.03
CARRY_OPTION_KEYS = ('pinch_torque_factor', 'pinch_stiffness', 'pinch_damping', 'pinch_limit_deg', 'pinch_level_mode', 'upright_attach',
                     'carry_mode', 'use_grasp_anchor', 'pinch_angular_damping')


@dataclass
class GraspResult:
    ok: bool
    reason: str
    object_id: Optional[str] = None


@contextmanager
def _session_edits(stage):
    from pxr import Usd

    previous = stage.GetEditTarget()
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    try:
        yield
    finally:
        stage.SetEditTarget(previous)


def _orthonormal_pose(matrix):
    """(translation Gf.Vec3d, rotation Gf.Quatd) of a possibly scaled matrix."""
    from pxr import Gf

    transform = Gf.Transform(matrix)
    return transform.GetTranslation(), transform.GetRotation().GetQuat()


def set_colliders_enabled(stage, body_path: str, enabled: bool, disabled_paths: Optional[List[str]] = None) -> List[str]:
    """Toggle every collider below `body_path` (session layer expected via the caller).

    Disabling returns the paths that were switched off so that enabling can be limited to
    exactly those colliders (colliders the asset already had disabled stay disabled).
    """
    from pxr import Usd, UsdPhysics

    if enabled:
        for path in disabled_paths or []:
            prim = stage.GetPrimAtPath(path)
            if prim and prim.IsValid():
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(True)
        return []
    switched = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(body_path)):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        attr = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
        value = attr.Get() if attr else None
        if value is None or value:
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
            switched.append(str(prim.GetPath()))
    return switched


def prepare_contact_filters(stage, body_paths, targets=()) -> List[str]:
    """Apply `UsdPhysics.FilteredPairsAPI` to rigid bodies ahead of any grasp, filtering `targets`.

    Applying an API schema to a rigid-body prim while the simulation runs, or creating a new
    property spec on it, makes PhysX rebuild that actor from its USD pose at the next update,
    which discards a physics-view teleport issued in the same step (the snap of a utensil to the
    fingertips, the levelling of a fallen vase). Changing the targets of an existing session-layer
    relationship spec does not rebuild the actor, so the schema and the spec are authored once, at
    setup, in the session layer. Returns the paths that were newly prepared.
    """
    from pxr import UsdPhysics

    prepared = []
    session = stage.GetSessionLayer()
    with _session_edits(stage):
        for path in body_paths:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            api = UsdPhysics.FilteredPairsAPI.Apply(prim)  # no-op when the scene authored the schema
            rel_path = prim.GetPath().AppendProperty('physics:filteredPairs')
            if session.GetPropertyAtPath(rel_path):
                continue
            # The session-layer property spec must exist before any grasp: creating it during the
            # grasp (even over a scene-authored relationship) rebuilds the actor just like applying
            # the schema does, and the same-step snap teleport is lost again.
            api.CreateFilteredPairsRel().SetTargets(list(targets))
            prepared.append(path)
    return prepared


def wake_body(handle):
    """Wake a possibly sleeping rigid body by writing its current velocities back (no motion change)."""
    import numpy as np

    if handle is None:
        return False
    try:
        linear = np.asarray(handle.get_linear_velocity(), dtype=float).reshape(-1)[:3]
    except Exception:
        linear = np.zeros(3)
    try:
        angular = np.asarray(handle.get_angular_velocity(), dtype=float).reshape(-1)[:3]
    except Exception:
        angular = None
    try:
        handle.set_linear_velocity(linear)
        if angular is not None and hasattr(handle, 'set_angular_velocity'):
            handle.set_angular_velocity(angular)
        return True
    except Exception:
        return False


def zero_velocities(handle):
    """Stop a body completely: linear *and* angular. A carried object accumulates spin from the
    arm, and releasing it with that spin tips tall objects (a vase) over."""
    import numpy as np

    handle.set_linear_velocity(np.zeros(3))
    try:
        handle.unwrap().set_velocities(angular_velocities=np.zeros((1, 3), dtype=np.float32))
    except Exception:  # handle without the batched physics view (unit tests)
        pass


def _quat_wxyz_to_rotation(wxyz):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat([float(v) for v in wxyz], scalar_first=True)


def _gf_quat_to_rotation(quat):
    from scipy.spatial.transform import Rotation

    imaginary = quat.GetImaginary()
    return Rotation.from_quat([float(quat.GetReal()), float(imaginary[0]), float(imaginary[1]), float(imaginary[2])],
                              scalar_first=True)


def _rotation_to_gf_quatf(rotation):
    from pxr import Gf

    w, x, y, z = rotation.as_quat(scalar_first=True)
    return Gf.Quatf(float(w), float(x), float(y), float(z))


def level_rotation(rotation):
    """Yaw-only rotation about world Z that shares `rotation`'s heading (pitch/roll removed)."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    x_axis = rotation.apply([1.0, 0.0, 0.0])
    if np.hypot(x_axis[0], x_axis[1]) < 1e-6:  # object x-axis vertical: fall back to its y-axis
        y_axis = rotation.apply([0.0, 1.0, 0.0])
        yaw = float(np.arctan2(y_axis[1], y_axis[0])) - np.pi / 2
    else:
        yaw = float(np.arctan2(x_axis[1], x_axis[0]))
    return Rotation.from_euler('z', yaw)


def top_face_anchor(low, high, point, round_top: bool, margin: float = 0.01):
    """Point on the rim of the box's top face nearest to `point` (world frame).

    Upright objects are carried by their top rim, so the tool point maps onto the perimeter of
    the top face: the inscribed ellipse for round objects (bowl, vase), the rectangle otherwise
    (book). `margin` pulls the anchor inward so the fingertip sits over material.
    """
    import numpy as np

    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    point = np.asarray(point, dtype=float)
    center = (low + high) / 2.0
    half = np.maximum((high - low) / 2.0 - margin, 1e-3)
    delta = point[:2] - center[:2]
    if round_top:
        if np.linalg.norm(delta) < 1e-6:
            delta = np.array([1.0, 0.0])
        # Nearest point on the ellipse along the ray from the centre: exact for circles,
        # adequate for the mildly non-square boxes of round objects.
        scale = np.sqrt((delta[0] / half[0]) ** 2 + (delta[1] / half[1]) ** 2)
        rim = center[:2] + delta / scale
    else:
        clipped = np.clip(delta, -half[:2], half[:2])
        # Push the clipped point to the nearest rectangle edge.
        gaps = half[:2] - np.abs(clipped)
        axis = int(np.argmin(gaps))
        clipped[axis] = np.sign(clipped[axis] or 1.0) * half[axis]
        rim = center[:2] + clipped
    return np.array([rim[0], rim[1], high[2]])


def top_face_point(low, high, point, margin: float = 0.01):
    """Point of the box's top face under `point` (world frame), clamped `margin` inside the face: where a hand pointing
    down closes its fingers."""
    import numpy as np

    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    point = np.asarray(point, dtype=float)
    lo = np.minimum(low[:2] + margin, (low[:2] + high[:2]) / 2.0)
    hi = np.maximum(high[:2] - margin, (low[:2] + high[:2]) / 2.0)
    xy = np.clip(point[:2], lo, hi)
    return np.array([xy[0], xy[1], high[2]])


class GraspManager:
    """Reusable MAGIC_GRASP / MAGIC_RELEASE primitives.

    State exposed to the task/environment layer: `held_object_id`,
    `grasp_active`, plus `get_state()` for a serializable snapshot.
    `proximity_threshold` is a benchmark design parameter and is logged with
    every grasp attempt.
    """

    def __init__(
        self,
        stage,
        registry: ObjectRegistry,
        eef_body_path: str,
        proximity_threshold: float = 0.15,
        vertical_reach: float = 1.2,
        carry_offset: Tuple[float, float, float] = (0.0, 0.0, -0.12),
        snap_to_carry: bool = True,
        rigid_body_lookup=None,
        joint_path: str = '/magic_grasp_joint',
        event_log=None,
        reach_mode: str = 'sphere',
        eef_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        reach_metric: str = 'origin',
        upright_anchor_margin: float = 0.01,
        keep_colliders: bool = True,
        robot_prim_path: Optional[str] = None,
        eef_contact_prims: Optional[Sequence[str]] = None,
        upright_attach: str = 'in_place',
        pinch_torque_factor: float = 1.3,
        pinch_stiffness: float = 2.0,
        pinch_damping: float = 0.2,
        pinch_limit_deg: float = 75.0,
        level_tilt_threshold_deg: float = 5.0,
        fallen_tilt_deg: float = 45.0,
        pinch_level_mode: str = 'frame',
        release_clearance: float = 0.06,
        release_grace_steps: int = 1200,
        carry_overrides: Optional[Dict[str, dict]] = None,
        access_check: Optional[Callable[[str], Optional['GraspResult']]] = None,
        grasp_anchor_name: Optional[str] = GRASP_ANCHOR_NAME,
        pinch_angular_damping: float = 80.0,
    ):
        """`rigid_body_lookup` maps a body prim path to a physics-view handle
        with `set_world_pose(position, wxyz)` / `set_linear_velocity` — inside
        a running environment, pass `task.scene_rigid_bodies`. Snapping to the
        carry pose needs it (teleporting by authoring xform ops instead would
        break PhysX's USD writeback); without a handle for the object, the
        joint locks the current relative pose.

        `reach_metric` selects how object distance is measured for the gate and nearest-object
        search: 'origin' (transform origin, legacy default), 'bbox' (distance to the world AABB,
        0 inside) or 'mesh' (nearest visible surface vertex; what the case demos use), which
        separates objects whose origins nearly coincide (a vase on a book) or that nest (a spoon
        lying in a bowl). The upright carry anchor is derived from the world AABB, so a strongly
        yawed non-round object is pinched at its bounding-box rim rather than its own edge.

        Objects whose registry entry has `carry_mode == 'upright'` are pinched at the top rim
        (`top_face_anchor`) and carried level. `upright_attach='in_place'` attaches them where they
        stand (levelling only an object tilted beyond `level_tilt_threshold_deg`, about the pinch
        point; one lying beyond `fallen_tilt_deg` is stood up at the fingertips instead, its
        underside on the surface PhysX raycasts find there); `'snap'` teleports the pinch point to
        the fingertips first; `'attach'` does the same but never pushes the object below its current
        underside or the surface under it (a bottle grasped at mid-height stays on the counter with the
        fingers around its body; a razor lying in a drawer comes up into the fingers). `pinch_torque_factor`
        > 0 uses the torque-limited pinch. The drive's torque capacity is the overload rating
        (factor x m g x lever arm: a passenger's extra moment exceeds it and slides off), while
        `pinch_stiffness` only sets how little the object sags under its own weight within that
        capacity, so the two are tuned independently (`pinch_stiffness`
        in N m/deg, `pinch_damping` in N m/(deg/s), swing limit `pinch_limit_deg`), 0 a rigid joint.
        `pinch_angular_damping` (1/s) damps the held upright body's rotation without increasing
        that static torque rating. Its original free-body damping is restored on every release or
        placement. Zero disables this extra damper; it never levels or stops a released object.

        `keep_colliders` keeps the held object's colliders on and filters only robot<->object
        contacts (`robot_prim_path`, default: the parent prim of `eef_body_path`); False restores
        the pre-2026-09-14 behaviour of disabling the colliders while held.

        Contacts between the end effector (`eef_contact_prims`, default: the hand body and its
        finger links) and every pickable object are filtered at all times. The gripper is
        semi-magic: it never closes, so it cannot legitimately apply a pinch force, and the
        contacts it does make are artifacts — a fingertip squeezing a spoon through the wall of
        the bowl it rests in, or a cup skating away as the hand reaches into it. The rest of the
        arm stays physical and can still sweep objects aside.

        `carry_overrides` maps a semantic class or an object id to carry options (an id entry is
        applied over its class entry): e.g. ``{'container': {'pinch_torque_factor': 0.0}}`` holds a
        loaded caddy on a rigid (still gimballed-level) joint instead of the torque-limited pinch
        that is rated for its empty weight. `grasp_anchor_name` (None disables it): a child prim of
        the object with that name is the attach point for upright objects (and the point snapped to
        the fingertips for snap-carried ones). `access_check(object_id)` returns None (or an ok
        result) to allow a grasp and a refusing `GraspResult` to block it; the nearest-object search
        skips blocked objects and records why (`last_skipped`).
        """
        self._stage = stage
        self.registry = registry
        self.eef_body_path = eef_body_path
        self.proximity_threshold = float(proximity_threshold)
        self.vertical_reach = float(vertical_reach)
        if reach_mode not in ('sphere', 'cylinder'):
            raise ValueError(f'unknown reach mode: {reach_mode}')
        if reach_metric not in REACH_METRICS:
            raise ValueError(f'unknown reach metric: {reach_metric}')
        import math

        if not math.isfinite(self.proximity_threshold) or self.proximity_threshold <= 0:
            raise ValueError('proximity_threshold must be positive and finite')
        if len(eef_offset) != 3 or not all(math.isfinite(v) for v in eef_offset):
            raise ValueError('eef_offset must contain three finite coordinates')
        if upright_attach not in UPRIGHT_ATTACH_MODES:
            raise ValueError(f'unknown upright_attach mode: {upright_attach}')
        self.reach_mode = reach_mode
        self.reach_metric = reach_metric
        self.upright_anchor_margin = float(upright_anchor_margin)
        self.keep_colliders = bool(keep_colliders)
        self.robot_prim_path = robot_prim_path or eef_body_path.rsplit('/', 1)[0]
        self.eef_contact_prims = list(eef_contact_prims) if eef_contact_prims is not None else self._default_eef_prims()
        self.upright_attach = upright_attach
        self.pinch_torque_factor = float(pinch_torque_factor)
        self.pinch_stiffness = float(pinch_stiffness)
        self.pinch_damping = float(pinch_damping)
        self.pinch_angular_damping = float(pinch_angular_damping)
        if not math.isfinite(self.pinch_angular_damping) or self.pinch_angular_damping < 0:
            raise ValueError('pinch_angular_damping must be nonnegative and finite')
        self._held_angular_damping = None
        self.pinch_limit_deg = float(pinch_limit_deg)
        self.level_tilt_threshold_deg = float(level_tilt_threshold_deg)
        self.fallen_tilt_deg = float(fallen_tilt_deg)
        self.pinch_level_mode = str(pinch_level_mode)
        if self.pinch_level_mode not in ('frame', 'drive', 'hand'):
            raise ValueError('pinch_level_mode must be frame, drive or hand')
        self.release_clearance = float(release_clearance)
        self.release_grace_steps = int(release_grace_steps)
        self._release_grace: Optional[dict] = None
        self._filtered_body_path: Optional[str] = None
        self.eef_offset = tuple(eef_offset)
        self.carry_offset = carry_offset
        self.snap_to_carry = snap_to_carry
        self.rigid_body_lookup = rigid_body_lookup or {}
        self.joint_path = joint_path
        self.event_log = event_log
        self.held_object_id: Optional[str] = None
        self.held_carry_mode: Optional[str] = None
        self._carry_anchor = None
        self._pinch_frame0_hand = None  # joint frame 0 (x = pinch line) in the hand frame, while pinched
        self._pinch_level_z0 = None
        self._pinch_target_deg = 0.0
        self._disabled_collider_paths: List[str] = []
        self._pick_pose = None  # (position, orientation wxyz) at last grasp
        self.carry_overrides = self._validate_overrides(carry_overrides or {})
        self.access_check = access_check
        self.grasp_anchor_name = grasp_anchor_name
        self.held_carry_options: Optional[dict] = None  # effective carry options of the held object
        self.last_skipped: List[dict] = []  # objects the last nearest-object search skipped (access_check)
        self._listeners: List[Callable] = []
        self._zero_on_release = False
        self._last_teleport = None  # (position, wxyz) the last attach teleported the object to, if any
        self.prepared_bodies: List[str] = self.prepare_bodies() if self.keep_colliders else []

    # ------------------------------------------------------------------
    # carry options, anchors, listeners
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_overrides(overrides: Dict[str, dict]) -> Dict[str, dict]:
        out = {}
        for key, entry in overrides.items():
            entry = dict(entry or {})
            unknown = set(entry) - set(CARRY_OPTION_KEYS)
            if unknown:
                raise ValueError(f'carry override {key!r}: unknown options {sorted(unknown)}')
            if 'upright_attach' in entry and entry['upright_attach'] not in UPRIGHT_ATTACH_MODES:
                raise ValueError(f'carry override {key!r}: unknown upright_attach {entry["upright_attach"]!r}')
            if 'carry_mode' in entry and entry['carry_mode'] not in (CARRY_UPRIGHT, 'snap'):
                raise ValueError(f'carry override {key!r}: unknown carry_mode {entry["carry_mode"]!r}')
            if 'pinch_level_mode' in entry and entry['pinch_level_mode'] not in ('frame', 'drive', 'hand'):
                raise ValueError(f'carry override {key!r}: unknown pinch_level_mode {entry["pinch_level_mode"]!r}')
            if 'pinch_angular_damping' in entry:
                import math
                value = float(entry['pinch_angular_damping'])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'carry override {key!r}: pinch_angular_damping must be nonnegative and finite')
            out[str(key)] = entry
        return out

    def carry_options(self, object_id: str) -> dict:
        """Effective carry options for `object_id`: the manager's own settings, then the
        `carry_overrides` entry of its semantic class, then the entry of its id."""
        obj = self.registry.get(object_id) if self.registry is not None else None
        options = {
            'pinch_torque_factor': self.pinch_torque_factor, 'pinch_stiffness': self.pinch_stiffness,
            'pinch_damping': self.pinch_damping, 'pinch_limit_deg': self.pinch_limit_deg,
            'pinch_angular_damping': self.pinch_angular_damping,
            'pinch_level_mode': self.pinch_level_mode,
            'upright_attach': self.upright_attach, 'carry_mode': obj.carry_mode if obj is not None else 'snap',
            'use_grasp_anchor': self.grasp_anchor_name is not None,
        }
        for key in ((obj.semantic_class if obj is not None else None), object_id):
            if key is not None and key in self.carry_overrides:
                options.update(self.carry_overrides[key])
        options['pinch_torque_factor'] = float(options['pinch_torque_factor'])
        return options

    def _held_option(self, key: str):
        options = self.held_carry_options
        return options[key] if options is not None and key in options else getattr(self, key)

    @property
    def held_pinch_torque_factor(self) -> float:
        """Pinch torque factor in effect for the held object (the global one when nothing is held).
        Use this, not `pinch_torque_factor`, to decide whether a carry is a pinch or rigid."""
        return float(self._held_option('pinch_torque_factor'))

    def grasp_anchor_paths(self, object_id: str) -> List[str]:
        """Paths of the object's anchor prims: `GraspAnchor`, or several named `GraspAnchor_<suffix>` (a tray has one
        at each end), under its body first, then its placement."""
        if self.grasp_anchor_name is None or self._stage is None:
            return []
        from pxr import Usd

        obj = self.registry.get(object_id)
        if obj is None:
            return []
        name = self.grasp_anchor_name
        for root in dict.fromkeys((obj.anchor_path(), obj.placement_path)):
            prim = self._stage.GetPrimAtPath(root)
            if not prim or not prim.IsValid():
                continue
            found = [str(c.GetPath()) for c in Usd.PrimRange(prim)
                     if c.GetName() == name or c.GetName().startswith(name + '_')]
            if found:
                return found
        return []

    def grasp_anchor_path(self, object_id: str, near=None) -> Optional[str]:
        """Path of the object's `GraspAnchor` prim; of several, the one nearest `near` (default: the tool point), so a
        tray is taken by the end the hand came to."""
        paths = self.grasp_anchor_paths(object_id)
        if len(paths) <= 1:
            return paths[0] if paths else None
        import numpy as np

        point = np.asarray(self.eef_position() if near is None else near, dtype=float)

        def distance(path):
            p = np.array(world_transform(self._stage.GetPrimAtPath(path)).ExtractTranslation(), dtype=float)
            return float(np.linalg.norm(p[:len(point)] - point[:3]))
        return min(paths, key=distance)

    def add_listener(self, listener: Callable) -> None:
        """`listener(event, object_id, **info)` with event 'before_grasp' | 'grasped' | 'before_release'
        | 'released'. Release events carry `mode` ('release' | 'place'), `tag`, `zero_velocity` and,
        for a place, `target` = (position, orientation_wxyz); 'grasped' carries `carry_mode` and
        `teleported_pose` (the pose an attach teleported the object to, or None). A listener error
        is logged and never interrupts the grasp."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def remove_listener(self, listener: Callable) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _notify(self, event: str, object_id: Optional[str], **info) -> None:
        for listener in list(self._listeners):
            try:
                listener(event, object_id, **info)
            except Exception as exc:  # a scenario hook must not break the grasp primitive
                self._log('grasp_listener_error', listener=getattr(listener, '__qualname__', repr(listener)),
                          phase=event, object_id=object_id, error=repr(exc))

    def _default_eef_prims(self) -> List[str]:
        """The hand body and its finger links: sibling prims of the hand whose names say finger."""
        paths = [self.eef_body_path]
        if self._stage is None:
            return paths
        hand = self._stage.GetPrimAtPath(self.eef_body_path)
        parent = hand.GetParent() if hand and hand.IsValid() else None
        for sibling in (parent.GetChildren() if parent and parent.IsValid() else []):
            if 'finger' in sibling.GetName().lower():
                paths.append(str(sibling.GetPath()))
        return paths

    def idle_contact_targets(self) -> List[str]:
        """Prims filtered against a pickable object that the robot is *not* holding."""
        return list(self.eef_contact_prims)

    def prepare_bodies(self) -> List[str]:
        """Give every pickable body its (empty) contact-filter schema now, so that a grasp only
        changes relationship targets and never rebuilds the actor under a same-step teleport.

        Bodies that did not already carry the schema (the case scenes author it at build time) are
        rebuilt by PhysX at the next update: step the simulation once before teleporting them
        through a physics view. Returns the paths that were newly prepared."""
        if self._stage is None or self.registry is None:
            return []  # gate-only construction (unit tests); nothing to prepare
        paths = [self.registry.get(i).anchor_path() for i in self.registry.pickable_ids()]
        # Apply the schema before PhysX starts; changing only the damping value at a grasp does
        # not rebuild a body underneath the same-step attach teleport.
        with _session_edits(self._stage):
            for path in paths:
                self._stage.GetPrimAtPath(path).AddAppliedSchema('PhysxRigidBodyAPI')
        return prepare_contact_filters(self._stage, paths, self.idle_contact_targets())

    @property
    def grasp_active(self) -> bool:
        return self.held_object_id is not None

    def get_state(self) -> dict:
        return {
            'grasp_active': self.grasp_active,
            'held_object_id': self.held_object_id,
            'proximity_threshold': self.proximity_threshold,
            'reach_mode': self.reach_mode,
            'reach_metric': self.reach_metric,
            'held_carry_mode': self.held_carry_mode,
            'carry_anchor': self._carry_anchor,
            'keep_colliders': self.keep_colliders,
            'upright_attach': self.upright_attach,
            'pinch_torque_factor': self.pinch_torque_factor,
            'eef_body_path': self.eef_body_path,
            'eef_offset': self.eef_offset,
            'pick_pose': self._pick_pose,
            'release_grace': self._release_grace,
            'eef_contact_prims': list(self.eef_contact_prims),
            'pinch_target_deg': self._pinch_target_deg if self._pinch_frame0_hand is not None else None,
            'held_carry_options': dict(self.held_carry_options) if self.held_carry_options is not None else None,
        }

    def eef_position(self):
        import numpy as np
        from pxr import Gf

        prim = self._stage.GetPrimAtPath(self.eef_body_path)
        return np.array(world_transform(prim).Transform(Gf.Vec3d(*self.eef_offset)))

    def can_grasp(self, object_id: str) -> GraspResult:
        if self.grasp_active:
            return GraspResult(False, f'already holding {self.held_object_id}')
        obj = self.registry.get(object_id)
        if obj is None:
            return GraspResult(False, f'unknown object {object_id}')
        if not obj.pickable:
            return GraspResult(False, f'{object_id} is not pickable')
        ok, detail = self._object_within_reach(object_id)
        if not ok:
            return GraspResult(False, f'{object_id} out of reach ({detail})')
        blocked = self._access_blocked(object_id)
        if blocked is not None:
            return GraspResult(False, f'{object_id} not accessible: {blocked.reason}', object_id)
        return GraspResult(True, f'in reach ({detail})', object_id)

    def _access_blocked(self, object_id: str) -> Optional['GraspResult']:
        """The access hook's refusal for `object_id`, or None when it allows the grasp."""
        if self.access_check is None:
            return None
        result = self.access_check(object_id)
        if result is None or result.ok:
            return None
        return result

    #: Which metric gates reach, per ranking metric. The gate must not refuse something the hand can
    #: actually touch, so 'mesh' ranking gates on the bounding box: the sampled surface distance is
    #: an over-estimate (a thin claw tip between samples reads several centimetres too far), while
    #: the AABB distance is a lower bound on the true surface distance.
    GATE_METRIC = {'origin': 'origin', 'bbox': 'bbox', 'mesh': 'bbox'}

    def _object_within_reach(self, object_id: str):
        """Gate on the configured metric's gate metric (see GATE_METRIC)."""
        metric = self.GATE_METRIC[self.reach_metric]
        if metric != 'origin' and self.reach_mode == 'sphere':
            distance = self.registry.distance(object_id, self.eef_position(), metric)
            return distance <= self.proximity_threshold, (
                f'3D {metric} distance {distance:.3f} m vs gate {self.proximity_threshold:.3f} m'
            )
        return self._within_reach(self.registry.position(object_id))

    def nearest_pickable(self, classes: Optional[Sequence[str]] = None):
        """Nearest pickable object to the tool point under the configured metric.

        With an `access_check`, blocked objects are skipped (nearest accessible one wins) and the
        skipped ids with their reasons are kept in `last_skipped`."""
        if self.access_check is None:
            return self.registry.nearest_pickable(self.eef_position(), classes, metric=self.reach_metric)
        tool = self.eef_position()
        excluded: List[str] = []
        skipped: List[dict] = []
        while True:
            object_id, distance = self.registry.nearest_pickable(tool, classes, metric=self.reach_metric, exclude=excluded)
            if object_id is None:
                break
            blocked = self._access_blocked(object_id)
            if blocked is None:
                self.last_skipped = skipped
                return object_id, distance
            skipped.append({'object_id': object_id, 'reason': blocked.reason})
            excluded.append(object_id)
        self.last_skipped = skipped
        return None, float('inf')

    def _within_reach(self, position):
        """3D distance from the tool point. The old fixed-arm H1 cylinder
        is available only through explicit ``reach_mode='cylinder'``."""
        import numpy as np

        delta = np.asarray(position, dtype=float) - self.eef_position()
        if self.reach_mode == 'sphere':
            distance = float(np.linalg.norm(delta))
            return distance <= self.proximity_threshold, (
                f'3D distance {distance:.3f} m vs gate {self.proximity_threshold:.3f} m'
            )
        horizontal = float(np.linalg.norm(delta[:2]))
        vertical = float(abs(delta[2]))
        ok = horizontal <= self.proximity_threshold and vertical <= self.vertical_reach
        detail = (
            f'horizontal {horizontal:.3f} m vs gate {self.proximity_threshold:.3f} m, '
            f'vertical {vertical:.2f} m vs cap {self.vertical_reach:.2f} m'
        )
        return ok, detail

    def magic_grasp(self, object_id: Optional[str] = None, classes: Optional[Sequence[str]] = None) -> GraspResult:
        """Grasp `object_id`, or the nearest pickable object (optionally
        restricted to semantic `classes`) when no id is given."""
        self.last_skipped = []
        if object_id is None:
            if self.grasp_active:
                return self._log_grasp(GraspResult(False, f'already holding {self.held_object_id}'))
            object_id, distance = self.nearest_pickable(classes)
            if object_id is None:
                return self._log_grasp(GraspResult(False, 'no pickable object found'))
        check = self.can_grasp(object_id)
        if not check.ok:
            return self._log_grasp(check)
        return self._attach_held(object_id)

    def attach_preset(self, object_id: str) -> GraspResult:
        """Hold `object_id` at a reset-time preset (a skill that starts holding it, eval-modes design §7.2,
        review R5): exactly `magic_grasp`'s attachment (snap / upright pinch, contact filters, listeners, so a
        container's placed contents are attached), without the reach and access gates, because it is the
        episode's backstory, applied before the clock starts. The caller puts the object where it is held
        (a physics step before this call) or poses the arm at its grasp point."""
        self.last_skipped = []
        if self.grasp_active:
            return self._log_grasp(GraspResult(False, f'already holding {self.held_object_id}'))
        obj = self.registry.get(object_id)
        if obj is None:
            return self._log_grasp(GraspResult(False, f'unknown object {object_id}'))
        if not obj.pickable:
            return self._log_grasp(GraspResult(False, f'{object_id} is not pickable'))
        self._log('grasp_preset', object_id=object_id)
        return self._attach_held(object_id)

    def _attach_held(self, object_id: str) -> GraspResult:
        """The attachment of a grasp that passed its gates (`magic_grasp`, `attach_preset`)."""
        obj = self.registry.get(object_id)
        options = self.carry_options(object_id)
        translation, rotation = _orthonormal_pose(
            world_transform(self._stage.GetPrimAtPath(obj.anchor_path()))
        )
        self._pick_pose = (
            [float(v) for v in translation],
            [float(rotation.GetReal())] + [float(v) for v in rotation.GetImaginary()],
        )
        handle = self.rigid_body_lookup.get(obj.anchor_path()) if self.snap_to_carry else None
        upright = handle is not None and options['carry_mode'] == CARRY_UPRIGHT
        self._last_teleport = None
        self._notify('before_grasp', object_id, carry_mode=CARRY_UPRIGHT if upright else 'snap')
        pinch = None
        snap_frames = None
        if upright:
            pinch = self._attach_upright(handle, obj, options)
        elif handle is not None:
            snap_frames = self._snap_to_carry(handle, obj, options)
        with _session_edits(self._stage):
            if self._release_grace is not None and self._release_grace['object_id'] != object_id:
                self._finish_release_grace()
            self._release_grace = None  # the same object grasped again keeps its filter
            self._hold_contacts(obj.anchor_path(), True)
            if pinch is not None and options['pinch_torque_factor'] > 0:
                self._start_pinch_damping(obj.anchor_path(), options['pinch_angular_damping'])
                self._create_pinch_joint(obj.anchor_path(), pinch, options)
            elif pinch is not None:
                self._create_fixed_joint(obj.anchor_path(), snapped=True, frames=pinch['frames'])
            else:
                self._create_fixed_joint(obj.anchor_path(), snapped=handle is not None, frames=snap_frames)
        self.held_object_id = object_id
        self.held_carry_mode = CARRY_UPRIGHT if upright else 'snap'
        self.held_carry_options = options
        self._notify('grasped', object_id, carry_mode=self.held_carry_mode, teleported_pose=self._last_teleport)
        anchor = self._carry_anchor if upright and isinstance(self._carry_anchor, dict) else {}
        if anchor.get('upright_attach') == 'attach':  # where the object ended up relative to the fingers
            self._log('grasp_attached', object_id=object_id, gap_to_tool_m=anchor.get('gap_to_tool_m'),
                      teleported=anchor.get('teleported'), anchor_world=anchor.get('world'))
        return self._log_grasp(GraspResult(True, 'grasped (upright)' if upright else 'grasped', object_id))

    def magic_release(self, tag: str = RELEASE_TAG_INTENTIONAL, **extra) -> GraspResult:
        """Detach the held object and restore its dynamic behavior.

        `tag` distinguishes an intentional release from an injected failure
        event in the event log.
        """
        if not self.grasp_active:
            result = GraspResult(False, 'no object held')
            self._log('release', tag=tag, ok=False, reason=result.reason, **extra)
            return result
        object_id = self.held_object_id
        obj = self.registry.get(object_id)
        zero_velocity = bool(getattr(self, '_zero_on_release', False))
        self._notify('before_release', object_id, mode='release', tag=tag, zero_velocity=zero_velocity, target=None)
        with _session_edits(self._stage):
            self._stage.RemovePrim(self.joint_path)
            self._end_hold(obj)
        self.held_object_id = None
        self.held_carry_mode = None
        self.held_carry_options = None
        self._log('release', tag=tag, ok=True, object_id=object_id, **extra)
        self._notify('released', object_id, mode='release', tag=tag, zero_velocity=zero_velocity, target=None)
        return GraspResult(True, f'released ({tag})', object_id)

    def release_in_place(self, tag: str = 'release_in_place', **extra) -> GraspResult:
        """Let go of the held object where it is, with its motion stopped (a careful set-down, e.g.
        dropping an item into a container). `magic_release` also leaves the object where it is, but
        it keeps the velocity the hand gave it; this zeroes it first. Listeners are told
        (`zero_velocity=True`), so a container's attached contents stop too."""
        if self.grasp_active:
            handle = self.rigid_body_lookup.get(self.registry.get(self.held_object_id).anchor_path())
            if handle is not None:
                zero_velocities(handle)
        self._zero_on_release = True
        try:
            return self.magic_release(tag=tag, **extra)
        finally:
            self._zero_on_release = False

    def _start_pinch_damping(self, body_path: str, damping: float):
        """Session-only passive damping; the drive's static overload rating remains unchanged."""
        if damping <= 0:
            return
        from pxr import Sdf
        prim = self._stage.GetPrimAtPath(body_path)
        prim.AddAppliedSchema('PhysxRigidBodyAPI')
        attr = prim.CreateAttribute('physxRigidBody:angularDamping', Sdf.ValueTypeNames.Float, custom=False)
        previous = attr.Get()
        self._held_angular_damping = body_path, previous
        attr.Set(max(float(previous or 0.0), float(damping)))

    def _restore_pinch_damping(self):
        if self._held_angular_damping is None:
            return
        path, previous = self._held_angular_damping
        self._held_angular_damping = None
        prim = self._stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            attr = prim.GetAttribute('physxRigidBody:angularDamping')
            if previous is None:
                attr.Clear()
            else:
                attr.Set(previous)

    def _end_hold(self, obj):
        """Stop holding `obj` (session edit target expected). With colliders kept, the robot<->object
        contact filter stays on until the hand has moved `release_clearance` clear of the object's
        bounding box (`update()`), or `release_grace_steps` have passed: the finger geometry sits
        inside a just-released object (a snapped utensil, a vase stood up under the fingertips),
        and letting the contacts resolve at that instant fires the object across the room."""
        self._restore_pinch_damping()
        self._pinch_frame0_hand = None
        if not self.keep_colliders:
            self._hold_contacts(obj.anchor_path(), False)
            return
        self._release_grace = {'object_id': obj.object_id, 'body_path': obj.anchor_path(), 'steps': 0}
        # A body held at rest by the joint is asleep in PhysX; removing the joint prim alone does not
        # wake it and it would hang in the air (the filter change used to wake it as a side effect).
        # Writing its own velocity back wakes it without changing its motion.
        wake_body(self.rigid_body_lookup.get(obj.anchor_path()))

    def update(self) -> Optional[dict]:
        """Per-step housekeeping (call once per control step): keeps a pinched object level by
        retargeting the pinch drive to the hand's current pitch about the pinch line, and finishes a
        pending release grace once the hand is clear of the released object. Returns the finished
        grace record, if any."""
        self._level_pinch()
        grace = self._release_grace
        if grace is None:
            return None
        grace['steps'] += 1
        if grace['object_id'] == self.held_object_id:  # grasped again before it was clear
            self._release_grace = None
            return None
        obj = self.registry.get(grace['object_id'])
        separation = None if obj is None else self.registry.distance(obj.object_id, self.eef_position(), 'bbox')
        if obj is not None and separation < self.release_clearance and grace['steps'] < self.release_grace_steps:
            return None
        with _session_edits(self._stage):
            self._hold_contacts(grace['body_path'], False)
        self._release_grace = None
        record = dict(grace, separation_m=None if separation is None else round(float(separation), 4),
                      timed_out=grace['steps'] >= self.release_grace_steps)
        self._log('release_contacts_restored', **record)
        return record

    def pinch_level_target_deg(self):
        """Drive target (deg, PhysX rotX of body1 relative to body0) that levels the pinched object
        for the hand's current orientation: the twist about the pinch line that brings joint frame
        0's z axis (world up at the grasp) back to vertical. None when nothing hangs on a pinch."""
        import numpy as np

        if self._pinch_frame0_hand is None:
            return None
        _, hand_quat = self._eef_pose()
        frame0 = _gf_quat_to_rotation(hand_quat) * self._pinch_frame0_hand
        axis = frame0.apply([1.0, 0.0, 0.0])
        z_now = frame0.apply([0.0, 0.0, 1.0])
        # the level object's frame keeps its grasp-time vertical z0; the twist about the pinch line
        # from the hand-side frame's z to z0 (projected into the plane of the line) levels it
        z0 = self._pinch_level_z0 - axis * float(np.dot(self._pinch_level_z0, axis))
        norm = np.linalg.norm(z0)
        if norm < 1e-6:
            return self._pinch_target_deg
        z0 /= norm
        target = float(np.degrees(np.arctan2(np.dot(np.cross(z_now, z0), axis), np.dot(z_now, z0))))
        limit = float(self._held_option('pinch_limit_deg')) - 1.0
        return float(np.clip(target, -limit, limit))

    def _level_pinch(self):
        """Keep the pinch levelling the object as the hand moves.

        `pinch_level_mode='frame'` (the gimbal, default) re-authors the joint's hand-side frame each
        step so its free axis is the *horizontal* projection of the pinch line and its z is world up:
        the object is then held level no matter how the wrist pitches or rolls, and the drive target
        stays 0. Without it the free axis rolls with the wrist and the object follows it rigidly — a
        21-33 degree swing whenever the arm reconfigures mid-turn (2026-09-14).
        `'drive'` keeps the authored frame and moves the drive target instead, which corrects pitch
        about the pinch line but not wrist roll.
        `'hand'` preserves the grasp-time hand-relative frame and target: a designated pouring
        vessel follows deliberate wrist rotation. Its initial in-place attachment, torque limit,
        damping and physical release remain unchanged. Other objects keep the default gimbal.
        """
        mode = self._held_option('pinch_level_mode')
        if self._pinch_frame0_hand is None or mode == 'hand':
            return
        from pxr import UsdPhysics

        prim = self._stage.GetPrimAtPath(self.joint_path)
        if not prim.IsValid():
            return
        # A rigid hold (effective pinch_torque_factor <= 0: a fixed joint with the pinch frames) has no
        # drive to retarget, so it is always levelled by its frame.
        if mode != 'frame' and self.held_pinch_torque_factor > 0:
            target = self.pinch_level_target_deg()
            if target is None or abs(target - self._pinch_target_deg) < 0.05:
                return
            with _session_edits(self._stage):
                UsdPhysics.DriveAPI(prim, 'rotX').GetTargetPositionAttr().Set(target)
            self._pinch_target_deg = target
            return
        rotation = self._level_frame0()
        if rotation is None:
            return
        with _session_edits(self._stage):
            UsdPhysics.Joint(prim).GetLocalRot0Attr().Set(_rotation_to_gf_quatf(rotation))

    def _level_frame0(self):
        """Hand-local rotation of the joint frame whose x is the horizontal pinch line and whose z is
        world up, or None when the pinch line is vertical (nothing to level about)."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        _, hand_quat = self._eef_pose()
        hand_rotation = _gf_quat_to_rotation(hand_quat)
        axis = hand_rotation.apply(self._pinch_frame0_hand.apply([1.0, 0.0, 0.0]))
        flat = np.array([axis[0], axis[1], 0.0])
        norm = float(np.linalg.norm(flat))
        if norm < 1e-3:
            return None
        flat /= norm
        # Same convention as the grasp-time frame (`_attach_upright`): x is the pinch line, y points
        # horizontally from the pinch point toward the mass, z = x cross y. Built from a horizontal
        # x, that frame's z is world *down*, which is what the object-side frame was authored
        # against; building it any other way asks the object to flip.
        toward_com = np.cross(flat, np.array([0.0, 0.0, 1.0]))
        world = Rotation.from_matrix(np.column_stack([flat, toward_com, np.cross(flat, toward_com)]))
        return hand_rotation.inv() * world

    def update_release_now(self) -> Optional[dict]:
        """Finish any pending release grace immediately (a reset, not a normal step)."""
        grace = self._release_grace
        if grace is None:
            return None
        self._finish_release_grace()
        return {k: v for k, v in grace.items() if k != 'undo'}

    def _finish_release_grace(self):
        """Restore a pending object's robot contacts now (before another object is filtered)."""
        grace = self._release_grace
        if grace is None:
            return
        self._release_grace = None
        with _session_edits(self._stage):
            self._hold_contacts(grace['body_path'], False)
        self._log('release_contacts_restored', **dict(grace, separation_m=None, timed_out=False, reason='next grasp'))

    def magic_place(
        self, position=None, orientation_wxyz=None, tag: str = 'place', drop_m: float = 0.0, **extra
    ) -> GraspResult:
        """Detach the held object and set it down at `position` (world frame;
        default: the pose recorded when it was grasped), letting physics
        settle it. The gate is `proximity_threshold` on the distance from the
        held object to the target: its travel, or the distance from its own
        surface (the grasp gate's metric), whichever is smaller. `drop_m`: how
        far the object may fall onto a target below it once let go (an item
        held over an open container drops in); the gate is measured to the
        target raised by up to that much. Requires a physics handle for the
        object (`rigid_body_lookup`)."""
        import numpy as np

        def refuse(reason):
            self._log('place', tag=tag, ok=False, reason=reason, **extra)
            return GraspResult(False, reason)

        if not self.grasp_active:
            return refuse('no object held')
        object_id = self.held_object_id
        obj = self.registry.get(object_id)
        handle = self.rigid_body_lookup.get(obj.anchor_path())
        if handle is None:
            return refuse(f'no physics handle for {object_id}')
        if position is None and self._pick_pose is None:
            return refuse('no pick pose recorded and no position given')
        put_back = position is None
        if put_back:
            position = self._pick_pose[0]
        if orientation_wxyz is None:
            # Assisted placement has one orientation rule for every surface: upright carries are
            # set upright preserving their current heading. A broad surface target must not retain
            # transient pinch swing while a neighbouring yaw-specified spot removes it. Raw release
            # keeps the current orientation and motion; put-back restores the recorded pick pose.
            orientation_wxyz = self._pick_pose[1] if put_back else self._current_orientation(object_id)
            if not put_back and self.held_carry_mode == CARRY_UPRIGHT:
                orientation_wxyz = level_rotation(_quat_wxyz_to_rotation(orientation_wxyz)).as_quat(scalar_first=True)
        # Gate on how far the held object itself has to jump, not on the tool-to-target distance:
        # an upright-carried object hangs below the fingertips (a vase by its rim is ~0.28 m below),
        # so a tool-frame gate would refuse a placement the object is already sitting over.
        if not put_back:
            # on the colliders under it: a planning surface 1 cm under a cabinet's collision top set a box 7 mm into
            # it, and the depenetration threw the box off (M07@kujiale_0177)
            lift = self._landing_lift(obj, position, orientation_wxyz)
            if lift > 0.0:
                position = np.asarray(position, dtype=float) + np.array([0.0, 0.0, lift])
                extra = dict(extra, landed_up_m=round(lift, 4))
        current = np.asarray(self.registry.position(object_id), dtype=float)
        gate_at = np.asarray(position, dtype=float)
        fall = 0.0
        if drop_m > 0.0:
            # let go above the target, the object falls the rest of the way itself
            fall = max(0.0, min(float(drop_m), float(current[2] - gate_at[2])))
            gate_at = gate_at + np.array([0.0, 0.0, fall])
        travel = float(np.linalg.norm(gate_at - current))
        # ... and measure it from the object's surface, exactly as the grasp gate does
        # (`GATE_METRIC`): a bowl whose near rim is already over the turntable is within reach of it
        # even though its centre still has 22 cm to go into the cavity.
        reach = min(travel, float(self.registry.distance(object_id, gate_at, self.GATE_METRIC[self.reach_metric])))
        ok = reach <= self.proximity_threshold
        detail = (f'object travel {travel:.3f} m, surface {reach:.3f} m vs gate '
                  f'{self.proximity_threshold:.3f} m' + (f' (after a {fall:.3f} m drop)' if fall > 0.0 else ''))
        if not ok:
            return refuse(f'place target out of reach ({detail})')

        target = ([float(v) for v in position], [float(v) for v in np.asarray(orientation_wxyz, dtype=float)])
        self._notify('before_release', object_id, mode='place', tag=tag, zero_velocity=True, target=target)
        with _session_edits(self._stage):
            self._stage.RemovePrim(self.joint_path)
        handle.set_world_pose(np.asarray(position, dtype=float), np.asarray(orientation_wxyz, dtype=float))
        zero_velocities(handle)
        with _session_edits(self._stage):
            self._end_hold(obj)
        self.held_object_id = None
        self.held_carry_mode = None
        self.held_carry_options = None
        self._notify('released', object_id, mode='place', tag=tag, zero_velocity=True, target=target)
        self._log(
            'place',
            tag=tag,
            ok=True,
            object_id=object_id,
            position=[round(float(v), 3) for v in position],
            orientation=[round(float(v), 4) for v in np.asarray(orientation_wxyz, dtype=float)],
            put_back=put_back, reach=detail,
            **extra,
        )
        return GraspResult(True, f'placed ({tag})', object_id)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _landing_lift(self, obj, position, orientation_wxyz) -> float:
        """How far a place target has to rise for the object's underside to rest on the colliders under it there
        (`_support_height`, within 3 cm above that underside); 0 when nothing reaches above it, or sim-free."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        points = self.registry.surface_points(obj.object_id)
        if points is None or not len(points):
            low, high = self.registry.bbox(obj.object_id)
            points = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        now = Rotation.from_quat(self._current_orientation(obj.object_id), scalar_first=True)
        then = Rotation.from_quat(np.asarray(orientation_wxyz, dtype=float), scalar_first=True)
        local = now.inv().apply(np.asarray(points, dtype=float) - np.asarray(self.registry.position(obj.object_id), dtype=float))
        placed = np.asarray(position, dtype=float) + then.apply(local)
        bottom = float(placed[:, 2].min())
        # (up to the target's own height as well: an object whose origin is not at its underside - a glass carried
        # upside down, origin at its base, now on top - placed by its origin sank 0.10 m into the floor, beyond the 3 cm
        # window, and the depenetration threw it 0.37 m, E03@kujiale_0058)
        support = self._support_height(placed, max(bottom, float(np.asarray(position, dtype=float)[2])) + 0.03,
                                       (obj.placement_path, obj.anchor_path()))
        if support is None or support < bottom - 0.002:
            return 0.0
        return float(support - bottom + 0.003)

    def _current_orientation(self, object_id: str):
        """World orientation (w, x, y, z) of the object right now."""
        import numpy as np

        obj = self.registry.get(object_id)
        _, quat = _orthonormal_pose(world_transform(self._stage.GetPrimAtPath(obj.anchor_path())))
        return np.array([quat.GetReal(), *quat.GetImaginary()], dtype=float)

    def _log(self, event: str, **data):
        if self.event_log is not None:
            self.event_log.log(event, **data)

    def _log_grasp(self, result: GraspResult) -> GraspResult:
        self._log(
            'grasp',
            ok=result.ok,
            reason=result.reason,
            object_id=result.object_id,
            proximity_threshold=self.proximity_threshold,
            reach_mode=self.reach_mode,
            reach_metric=self.reach_metric,
            carry_mode=self.held_carry_mode if result.ok else None,
            eef_body_path=self.eef_body_path,
            eef_offset=self.eef_offset,
            **({'skipped': list(self.last_skipped)} if self.last_skipped else {}),
        )
        return result

    def _eef_pose(self):
        prim = self._stage.GetPrimAtPath(self.eef_body_path)
        return _orthonormal_pose(world_transform(prim))

    def _carry_pose(self):
        """World pose of the carry frame: carry_offset in the EEF local frame."""
        from pxr import Gf

        eef_translation, eef_rotation = self._eef_pose()
        rotation = Gf.Rotation(eef_rotation)
        offset_world = rotation.TransformDir(Gf.Vec3d(*self.carry_offset))
        return eef_translation + offset_world, eef_rotation

    def _snap_to_carry(self, handle, obj=None, options=None, *, preview_only=False):
        """Teleport the body to the carry frame through the physics view and zero its velocity.

        Without a grasp anchor the object's origin goes to the carry point in the hand's
        orientation (returns None: the default snapped joint frames apply). With a `GraspAnchor`
        (and `use_grasp_anchor`), the anchor goes to the carry point instead and the explicit joint
        frames (pos0, rot0, pos1, rot1) are returned; `localPos1` is the anchor in the body's
        pre-scale coordinates, because PhysX multiplies it by the body scale."""
        import numpy as np
        from pxr import Gf

        translation, rotation = self._carry_pose()
        orientation = np.array([rotation.GetReal(), *rotation.GetImaginary()])
        anchor_path = None
        if obj is not None and (options is None or options.get('use_grasp_anchor', True)):
            anchor_path = self.grasp_anchor_path(obj.object_id)
        if anchor_path is None:
            if preview_only:
                return np.array(translation, dtype=float), orientation
            handle.set_world_pose(np.array(translation), orientation)
            zero_velocities(handle)
            self._last_teleport = ([float(v) for v in translation], [float(v) for v in orientation])
            return None
        body_world = world_transform(self._stage.GetPrimAtPath(obj.anchor_path()))
        anchor_world = world_transform(self._stage.GetPrimAtPath(anchor_path)).ExtractTranslation()
        body_translation, body_quat = _orthonormal_pose(body_world)
        offset = _gf_quat_to_rotation(body_quat).inv().apply(np.array(anchor_world - body_translation, dtype=float))
        origin = np.array(translation, dtype=float) - _gf_quat_to_rotation(rotation).apply(offset)
        if preview_only:
            return origin, orientation
        handle.set_world_pose(origin, orientation)
        zero_velocities(handle)
        self._last_teleport = ([float(v) for v in origin], [float(v) for v in orientation])
        anchor_local = body_world.GetInverse().Transform(anchor_world)
        self._carry_anchor = {'grasp_anchor': anchor_path, 'world': [float(v) for v in translation],
                              'body_offset_m': [float(v) for v in offset], 'teleported': True}
        return (Gf.Vec3f(*self.carry_offset), Gf.Quatf(1.0), Gf.Vec3f(*[float(v) for v in anchor_local]), Gf.Quatf(1.0))

    def _attach_upright(self, handle, obj, options=None, *, preview_only=False):
        """Attach an upright-carried object by its top rim, level.

        `upright_attach='in_place'` leaves the object where it stands (a tilted object is
        levelled by rotating it about the pinch point, never pushing it below its current
        underside); `'snap'` teleports the pinch point to the fingertips. Returns the joint frames
        (pos0, rot0 on the hand; pos1, rot1 on the object) plus what the pinch joint needs.
        Positions on the object side are in its local, pre-scale coordinates because PhysX
        multiplies `localPos1` by body1's scale (vase 0.01, book 0.01/0.035, crab 0.65).

        `options` (default `carry_options(obj)`) supplies the effective `upright_attach`,
        `pinch_torque_factor` and `use_grasp_anchor`. An object with a `GraspAnchor` child is
        pinched at that point (a caddy by its handle) instead of the rim point nearest the tool.
        """
        import numpy as np
        from pxr import Gf
        from scipy.spatial.transform import Rotation

        options = options or self.carry_options(obj.object_id)
        upright_attach = options['upright_attach']
        anchor_path = self.grasp_anchor_path(obj.object_id) if options.get('use_grasp_anchor', True) else None

        body_prim = self._stage.GetPrimAtPath(obj.anchor_path())
        world = world_transform(body_prim)
        transform = Gf.Transform(world)
        scale = np.array([float(v) for v in transform.GetScale()], dtype=float)
        scale[np.abs(scale) < 1e-9] = 1.0
        obj_translation = np.array(transform.GetTranslation(), dtype=float)
        obj_rotation = _gf_quat_to_rotation(transform.GetRotation().GetQuat())
        level = level_rotation(obj_rotation)
        tool = self.eef_position()
        low, high = world_bbox(body_prim)
        low, high = np.array(low, dtype=float), np.array(high, dtype=float)
        if not (np.isfinite(low).all() and np.isfinite(high).all()):
            low = high = obj_translation.copy()
        # The pinch point is on the object's *own* top rim (its local +Z face), so a fallen vase is
        # picked by its mouth, not by whatever side happens to face up. Work in the body-oriented
        # frame in metres: bounds of the sampled surface, tool expressed in the same frame.
        surface = self.registry.surface_points(obj.object_id)
        hand_t0, hand_q0 = self._eef_pose()
        # a hand pointing down closes on what is under its fingertips: the top-face point below the tool (within the
        # face), not the rim nearest the tool - a pillow taken at its middle hung a rim's length beyond the fingers and
        # missed its set-down by that much (M07@kujiale_0152 / 0250); fingers over the rim (E03 / M04) pinch the rim as before
        hand_down = float(np.linalg.norm(_gf_quat_to_rotation(hand_q0).apply([0.0, 0.0, 1.0])[:2])) < 0.3
        if anchor_path is not None:
            anchor_world = np.array(world_transform(self._stage.GetPrimAtPath(anchor_path)).ExtractTranslation(), dtype=float)
            anchor_offset = obj_rotation.inv().apply(anchor_world - obj_translation)  # object frame, metres
        elif surface is not None and len(surface):
            local_points = obj_rotation.inv().apply(surface - obj_translation)
            local_low, local_high = local_points.min(axis=0), local_points.max(axis=0)
            tool_local = obj_rotation.inv().apply(tool - obj_translation)
            anchor_offset = (top_face_point(local_low, local_high, tool_local, self.upright_anchor_margin) if hand_down else
                             top_face_anchor(local_low, local_high, tool_local, obj.round_top, self.upright_anchor_margin))
            anchor_world = obj_translation + obj_rotation.apply(anchor_offset)
        else:
            anchor_world = (top_face_point(low, high, tool, self.upright_anchor_margin) if hand_down else
                            top_face_anchor(low, high, tool, obj.round_top, self.upright_anchor_margin))
            anchor_offset = obj_rotation.inv().apply(anchor_world - obj_translation)  # object frame, metres
        up = obj_rotation.apply([0.0, 0.0, 1.0])
        tilt_deg = float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))
        teleported = False
        support_z = None
        new_origin = obj_translation
        # A fallen object (lying on its side, beyond `fallen_tilt_deg`) is stood up at the fingertips:
        # where it lies it may rest against a wall or hang over an edge, and levelling it there would
        # leave it wedged (room 4 vase against the study wall, 2026-09-14). The hand reached the
        # object through free space, so the space under the fingertips is clear. A merely tilted
        # object is levelled where it stands.
        fallen = tilt_deg > self.fallen_tilt_deg
        to_tool = upright_attach in ('snap', 'attach')
        if tilt_deg > self.level_tilt_threshold_deg or to_tool:
            target_anchor = tool if (to_tool or fallen) else anchor_world
            new_origin = target_anchor - level.apply(anchor_offset)
            if upright_attach != 'snap':
                # Levelling about the pinch point must not drive the object into its support: its
                # underside goes no lower than the surface found under its new footprint (PhysX
                # raycasts), nor below where the object already was (an object hanging over an edge
                # has a bounding box that dips under its support, so the raycast is the better bound).
                corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
                local_corners = obj_rotation.inv().apply(corners - obj_translation)
                levelled = new_origin + level.apply(local_corners)
                new_bottom = float(levelled[:, 2].min())
                support_z = self._support_height(levelled, max(anchor_world[2], target_anchor[2]),
                                                 (obj.placement_path, obj.anchor_path()))
                floor_z = low[2] if support_z is None else max(low[2], support_z + self.upright_anchor_margin * 0.3)
                new_origin = new_origin + np.array([0.0, 0.0, max(0.0, floor_z - new_bottom)])
                target_anchor = new_origin + level.apply(anchor_offset)
            anchor_world = target_anchor
            if preview_only:
                return np.asarray(new_origin, dtype=float), level.as_quat(scalar_first=True)
            handle.set_world_pose(np.asarray(new_origin, dtype=float), level.as_quat(scalar_first=True))
            zero_velocities(handle)
            teleported = True
            self._last_teleport = ([float(v) for v in new_origin], [float(v) for v in level.as_quat(scalar_first=True)])
        if preview_only:
            return obj_translation.copy(), obj_rotation.as_quat(scalar_first=True)
        anchor_local = level.inv().apply(anchor_world - new_origin) / scale if teleported else \
            np.array(world.GetInverse().Transform(Gf.Vec3d(*[float(v) for v in anchor_world])), dtype=float)
        hand_translation, hand_quat = self._eef_pose()
        hand_rotation = _gf_quat_to_rotation(hand_quat)
        hand_translation = np.array(hand_translation, dtype=float)
        # Pinch line: horizontal, perpendicular to the direction from the pinch point to the mass.
        com_world = new_origin + level.apply(obj_rotation.inv().apply((low + high) / 2.0 - obj_translation))
        lever = com_world - anchor_world
        lever[2] = 0.0
        lever_arm = float(np.linalg.norm(lever))
        # a hand pointing down closes its fingers along the wrist pitch axis whichever way the mass lies
        hand_down = float(np.linalg.norm(hand_rotation.apply([0.0, 0.0, 1.0])[:2])) < 0.3
        if lever_arm > PINCH_MIN_LEVER_M and not hand_down:
            toward_com = lever / lever_arm
        else:  # (almost) nothing hangs off the pinch point, or the hand points down: the line across the hand, the
            # hand's z flattened (its y when the hand points down), i.e. the hand's x - the Stretch wrist pitch axis,
            # so the wrist can level again after a top-down grasp (StretchTeleopSession.set_tilt_lock): of a spoon
            # taken at its middle, or of a plate taken by the rim on its side, not the arm's (its pinch line then
            # lay along the arm and the wrist stayed pointing down, E05@kujiale_0082)
            toward_com = hand_rotation.apply([0.0, 0.0, 1.0]) * np.array([1.0, 1.0, 0.0])
            if np.linalg.norm(toward_com) < 0.3:
                toward_com = hand_rotation.apply([0.0, 1.0, 0.0]) * np.array([1.0, 1.0, 0.0])
        if np.linalg.norm(toward_com) < 1e-6:
            toward_com = np.array([1.0, 0.0, 0.0])
        toward_com = toward_com / np.linalg.norm(toward_com)
        pinch_axis = np.cross([0.0, 0.0, 1.0], toward_com)
        pinch_axis /= np.linalg.norm(pinch_axis)
        joint_rotation = Rotation.from_matrix(np.column_stack([pinch_axis, toward_com, np.cross(pinch_axis, toward_com)]))
        mass = self._body_mass(handle, body_prim)
        # the drive that keeps it level holds what the object weighs at its own half size even when the pinch is at its
        # middle (a balanced album pinched at its GraspAnchor had 0.1 N m and flopped upright at the first bump, M07)
        reach = max(lever_arm, 0.5 * float(np.max(np.abs(high[:2] - low[:2]))))
        capacity = max(float(options['pinch_torque_factor']) * mass * 9.81 * reach, 0.1)
        self._pinch_frame0_hand = hand_rotation.inv() * joint_rotation
        self._pinch_level_z0 = joint_rotation.apply([0.0, 0.0, 1.0])  # vertical (world) while the object is level
        self._pinch_target_deg = 0.0
        frames = (Gf.Vec3f(*[float(v) for v in hand_rotation.inv().apply(anchor_world - hand_translation)]),
                  _rotation_to_gf_quatf(hand_rotation.inv() * joint_rotation),
                  Gf.Vec3f(*[float(v) for v in anchor_local]),
                  _rotation_to_gf_quatf(level.inv() * joint_rotation))
        self._carry_anchor = {'world': [float(v) for v in anchor_world], 'body_offset_m': [float(v) for v in anchor_offset],
                              'joint_local': [float(v) for v in anchor_local], 'teleported': teleported,
                              'levelled_from_tilt_deg': round(tilt_deg, 2), 'lever_arm_m': round(lever_arm, 4),
                              'mass_kg': round(mass, 4), 'pinch_capacity_nm': round(capacity, 4),
                              'pinch_reach_m': round(reach, 4),
                              'pinch_axis': [round(float(v), 4) for v in pinch_axis],
                              'pinch_axis_hand': [round(float(v), 6) for v in hand_rotation.inv().apply(pinch_axis)],
                              'support_z': None if support_z is None else round(float(support_z), 4),
                              'stood_up_at_fingertips': bool(teleported and fallen and upright_attach != 'snap'),
                              'upright_attach': upright_attach,
                              'gap_to_tool_m': round(float(np.linalg.norm(np.asarray(anchor_world, dtype=float) - tool)), 4),
                              'grasp_anchor': anchor_path,
                              'pinch_torque_factor': float(options['pinch_torque_factor'])}
        return {'frames': frames, 'capacity': capacity}

    def _body_mass(self, handle, body_prim) -> float:
        from pxr import UsdPhysics

        try:
            mass = float(handle.get_mass())
            if mass > 0:
                return mass
        except Exception:
            pass
        if body_prim.HasAPI(UsdPhysics.MassAPI):
            value = UsdPhysics.MassAPI(body_prim).GetMassAttr().Get()
            if value:
                return float(value)
        return 0.5

    def _hold_contacts(self, body_path: str, held: bool):
        """While held: filter robot<->object contacts (or, legacy, disable the object's colliders).

        `keep_colliders` leaves the object physical so its passengers keep their support and it
        cannot pass through furniture; only the pair with the robot is filtered, which is what
        keeps the finger geometry from fighting the joint. Session-layer authoring only.
        """
        from pxr import UsdPhysics

        if not self.keep_colliders:
            self._set_colliders_enabled(body_path, not held)
            return
        prim = self._stage.GetPrimAtPath(body_path)
        if not prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            # Not prepared (registered after construction): the schema application rebuilds the
            # actor at the next update and a same-step snap teleport is lost; the joint then has to
            # drag the object to the hand. Prepared bodies (`prepare_bodies`) never take this path.
            print(f'[grasp] contact filter applied late on {body_path}: first grasp may drag instead of snap', flush=True)
        api = UsdPhysics.FilteredPairsAPI.Apply(prim)
        api.CreateFilteredPairsRel().SetTargets([self.robot_prim_path] if held else self.idle_contact_targets())
        self._filtered_body_path = body_path if held else None

    def _support_height(self, footprint_points, below_z: float, exclude_prefixes) -> Optional[float]:
        """Highest collider surface under the levelled object's footprint, from PhysX raycasts.

        Rays start above `below_z` at the footprint centre and at the four half-extent points, so an
        object stood up half over an edge still finds the surface under the supported half. The
        object's own prims and the robot are ignored. None when no scene-query interface is
        available (sim-free tests) or nothing is hit.
        """
        import numpy as np

        try:
            from omni.physx import get_physx_scene_query_interface
            query = get_physx_scene_query_interface()
        except Exception:  # pragma: no cover - sim-free
            return None
        points = np.asarray(footprint_points, dtype=float)
        centre = points[:, :2].mean(axis=0)
        half = (points[:, :2].max(axis=0) - points[:, :2].min(axis=0)) / 4.0
        origins = [centre] + [centre + np.array(d) * half for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        prefixes = tuple(str(p) for p in exclude_prefixes if p) + ((self.robot_prim_path,) if self.robot_prim_path else ())
        start_z = float(below_z) + 0.3
        best = None

        def report(hit):
            nonlocal best
            path = str(getattr(hit, 'collision', '') or getattr(hit, 'rigid_body', ''))
            z = float(hit.position[2])
            if path.startswith(prefixes) or z > below_z:
                return True
            best = z if best is None else max(best, z)
            return True

        for origin in origins:
            try:
                query.raycast_all((float(origin[0]), float(origin[1]), start_z), (0.0, 0.0, -1.0), start_z + 1.0, report)
            except Exception as exc:  # pragma: no cover - depends on the omni.physx build
                print(f'[grasp] support raycast unavailable: {exc!r}', flush=True)
                return None
        return best

    def _create_pinch_joint(self, body_path: str, pinch: dict, options: Optional[dict] = None):
        """Torque-limited pinch: a D6 joint locked on every axis except rotation about the pinch
        line (the joint's local X = PhysX twist), with a level-seeking angular drive whose torque
        capacity is rated for the object's own weight. Heavier-than-rated loads sag about the pinch
        line; lighter ones are carried level."""
        from pxr import UsdPhysics

        options = options or {}
        limit_deg = float(options.get('pinch_limit_deg', self.pinch_limit_deg))
        pos0, rot0, pos1, rot1 = pinch['frames']
        joint = UsdPhysics.Joint.Define(self._stage, self.joint_path)
        joint.CreateBody0Rel().SetTargets([self.eef_body_path])
        joint.CreateBody1Rel().SetTargets([body_path])
        joint.CreateExcludeFromArticulationAttr().Set(True)
        joint.CreateLocalPos0Attr().Set(pos0)
        joint.CreateLocalRot0Attr().Set(rot0)
        joint.CreateLocalPos1Attr().Set(pos1)
        joint.CreateLocalRot1Attr().Set(rot1)
        joint.CreateJointEnabledAttr().Set(True)
        prim = joint.GetPrim()
        for axis in ('transX', 'transY', 'transZ', 'rotY', 'rotZ'):
            limit = UsdPhysics.LimitAPI.Apply(prim, axis)
            limit.CreateLowAttr().Set(1.0)  # low > high locks the axis
            limit.CreateHighAttr().Set(-1.0)
        swing = UsdPhysics.LimitAPI.Apply(prim, 'rotX')
        swing.CreateLowAttr().Set(-limit_deg)
        swing.CreateHighAttr().Set(limit_deg)
        drive = UsdPhysics.DriveAPI.Apply(prim, 'rotX')
        drive.CreateTypeAttr().Set('force')
        drive.CreateStiffnessAttr().Set(float(options.get('pinch_stiffness', self.pinch_stiffness)))
        drive.CreateDampingAttr().Set(float(options.get('pinch_damping', self.pinch_damping)))
        drive.CreateMaxForceAttr().Set(float(pinch['capacity']))
        drive.CreateTargetPositionAttr().Set(0.0)
        drive.CreateTargetVelocityAttr().Set(0.0)

    def pinch_sag_deg(self) -> Optional[float]:
        """Current rotation about the pinch line of a held upright object (None otherwise):
        the object's tilt from level, signed by its own axis convention."""
        import numpy as np

        if self.held_object_id is None or self.held_carry_mode != CARRY_UPRIGHT:
            return None
        obj = self.registry.get(self.held_object_id)
        _, quat = _orthonormal_pose(world_transform(self._stage.GetPrimAtPath(obj.anchor_path())))
        up = _gf_quat_to_rotation(quat).apply([0.0, 0.0, 1.0])
        return float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))

    def _set_colliders_enabled(self, body_path: str, enabled: bool):
        if enabled:
            set_colliders_enabled(self._stage, body_path, True, self._disabled_collider_paths)
            self._disabled_collider_paths = []
            return
        self._disabled_collider_paths = set_colliders_enabled(self._stage, body_path, False)

    def _create_fixed_joint(self, body_path: str, snapped: bool, frames=None):
        """Fixed joint locking the canonical carry pose (snapped), explicit
        `frames` (pos0, rot0, pos1, rot1), or the current EEF↔object relative pose."""
        from pxr import Gf, UsdPhysics

        joint = UsdPhysics.FixedJoint.Define(self._stage, self.joint_path)
        joint.CreateBody0Rel().SetTargets([self.eef_body_path])
        joint.CreateBody1Rel().SetTargets([body_path])
        joint.CreateExcludeFromArticulationAttr().Set(True)

        local_pos1, local_rot1 = Gf.Vec3f(0.0), Gf.Quatf(1.0)
        if frames is not None:
            local_pos0, local_rot0, local_pos1, local_rot1 = frames
        elif snapped:
            local_pos0 = Gf.Vec3f(*self.carry_offset)
            local_rot0 = Gf.Quatf(1.0)
        else:
            eef_world = world_transform(self._stage.GetPrimAtPath(self.eef_body_path))
            body_world = world_transform(self._stage.GetPrimAtPath(body_path))
            relative = body_world * eef_world.GetInverse()
            translation, rotation = _orthonormal_pose(relative)
            local_pos0 = Gf.Vec3f(translation)
            local_rot0 = Gf.Quatf(rotation)

        joint.CreateLocalPos0Attr().Set(local_pos0)
        joint.CreateLocalRot0Attr().Set(local_rot0)
        joint.CreateLocalPos1Attr().Set(local_pos1)
        joint.CreateLocalRot1Attr().Set(local_rot1)
        joint.CreateJointEnabledAttr().Set(True)
