"""Physical gripper commands and measured-contact grasp observation.

GraspManager never attaches objects, changes their pose or velocity, changes
collision filters, or constrains wrist motion. Finger actuators and ordinary
physics determine whether objects are pushed, carried, dropped or released.
The standalone USD/reset helpers below remain for scene construction/reset
callers; the physical grasp runtime does not call them.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .semantics import ObjectRegistry, REACH_METRICS, world_transform

RELEASE_TAG_INTENTIONAL = 'intentional'
GRASP_ANCHOR_NAME = 'GraspAnchor'
PHYSICAL_INTERACTION_VERSION = 1


@dataclass
class GraspResult:
    ok: bool
    reason: str
    object_id: Optional[str] = None
    status: str = 'observed'
    destination: Optional[dict] = None  # private completion evidence, never a pose command


@dataclass(frozen=True)
class ContactObservation:
    """One actual simulator contact contribution on a designated finger group.

    ``normal_force_n`` must come from a contact report/sensor, not proximity or
    overlap queries. ``group`` identifies a physical jaw, e.g. left or right.
    Multiple contact points in one group are summed for that object.
    """
    object_id: str
    group: str
    normal_force_n: float


@dataclass(frozen=True)
class ContactFrame:
    """Complete measured finger contacts for one physics frame.

    IDs must increase when physics advances. Repeated reads of the same frame
    cannot satisfy the contact-confirmation count. An empty contacts sequence
    is a valid observation of no contact; None means the sensor is unavailable.
    """
    frame_id: int
    contacts: Sequence[ContactObservation]
    # Missing actor-specific reports are unknown, never measured zero force.
    unobservable_ids: Tuple[str, ...] = ()


def contact_observable(state, object_id):
    """Is the actor covered by this frame? None asks about all possible targets."""
    if not state or not state.get('observation_valid'):
        return False
    unknown = state.get('unobservable_contact_ids', ())
    return not unknown if object_id is None else object_id not in unknown


# Both acquisition and release require a valid contact observation of the target.
release_observable = contact_observable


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


def zero_velocities(handle):
    """Reset/environment helper: stop a body, linear *and* angular.
    Physical gripper release never calls this helper."""
    import numpy as np

    handle.set_linear_velocity(np.zeros(3))
    try:
        handle.unwrap().set_velocities(angular_velocities=np.zeros((1, 3), dtype=np.float32))
    except Exception:  # handle without the batched physics view (unit tests)
        pass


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
    """Command fingers and observe contact; never create an object constraint.

    A successful command means only that actuator motion was requested. A held
    object is reported after measured force exists on every designated finger
    group across ``contact_confirm_frames`` distinct observations. This is a
    bilateral-contact observation, not a guarantee of force closure or a stable
    lift. Contact loss immediately clears it, including after a slip/drop.

    Callbacks are injected by the embodiment runtime. ``command_gripper`` takes
    an aperture in metres and submits an ordinary actuator target. It may return
    None/True/an acknowledgement dict; False or ``{'ok': False}`` is a refusal.
    ``observe_contacts`` returns a complete ContactFrame or None when unavailable.
    No geometric-distance fallback exists.
    """

    def __init__(self, stage, registry: ObjectRegistry, eef_body_path: str, *,
                 command_gripper: Optional[Callable[[float], object]] = None,
                 observe_contacts: Optional[Callable[[], Optional[ContactFrame]]] = None,
                 open_aperture_m: float = 0.09, close_aperture_m: float = 0.0,
                 contact_groups: Sequence[str] = ('left', 'right'),
                 min_contact_force_n: float = 0.01, contact_confirm_frames: int = 2,
                 event_log=None, eef_offset: Tuple[float, float, float] = (0., 0., 0.),
                 eef_contact_prims: Optional[Sequence[str]] = None,
                 eef_position_getter: Optional[Callable] = None,
                 reach_metric: str = 'mesh', access_check: Optional[Callable] = None,
                 grasp_anchor_name: Optional[str] = GRASP_ANCHOR_NAME,
                 robot_prim_path: Optional[str] = None, **removed_options):
        if removed_options:
            raise TypeError('GraspManager supports physical gripper/contact operation only; '
                            'removed options: ' + ', '.join(sorted(removed_options)))
        if not (math.isfinite(open_aperture_m) and math.isfinite(close_aperture_m)
                and 0 <= close_aperture_m < open_aperture_m):
            raise ValueError('gripper apertures require 0 <= close < open, in finite metres')
        if not math.isfinite(min_contact_force_n) or min_contact_force_n <= 0:
            raise ValueError('min_contact_force_n must be positive and finite')
        if isinstance(contact_confirm_frames, bool) or not isinstance(contact_confirm_frames, int) or contact_confirm_frames < 1:
            raise ValueError('contact_confirm_frames must be a positive integer')
        groups = tuple(contact_groups)
        if len(set(groups)) != len(groups) or len(groups) < 2 or any(not isinstance(g, str) or not g for g in groups):
            raise ValueError('at least two distinct physical finger contact groups are required')
        if reach_metric not in REACH_METRICS:
            raise ValueError(f'unknown nearest-object metric: {reach_metric}')
        if len(eef_offset) != 3 or not all(math.isfinite(v) for v in eef_offset):
            raise ValueError('eef_offset must contain three finite coordinates')
        self._stage, self.registry, self.eef_body_path = stage, registry, eef_body_path
        self.command_gripper, self.observe_contacts = command_gripper, observe_contacts
        self.open_aperture_m, self.close_aperture_m = float(open_aperture_m), float(close_aperture_m)
        self.contact_groups, self.min_contact_force_n = groups, float(min_contact_force_n)
        self.contact_confirm_frames = contact_confirm_frames
        self.event_log, self.eef_offset = event_log, tuple(eef_offset)
        self.eef_contact_prims = list(eef_contact_prims or ())  # sensor metadata, never a filter
        self._eef_position_getter, self.reach_metric = eef_position_getter, reach_metric
        self.access_check, self.grasp_anchor_name = access_check, grasp_anchor_name
        self.robot_prim_path = robot_prim_path  # read-only support-query exclusion
        self.last_skipped: List[dict] = []
        self._listeners: List[Callable] = []
        self._held_object_id = None
        self._last_frame_id = None
        self._candidate = None
        self._candidate_frames = 0
        self._forces: Dict[str, dict] = {}
        self._unobservable_ids = ()
        self._observation_valid = False
        self._observation_error = 'not_observed'
        self._pending_action = None
        self._requested_object_id = None
        self._last_command = None
        self._command_frame = None
        self._release_tag = RELEASE_TAG_INTENTIONAL
        self._updating = False

    @property
    def held_object_id(self):
        self.update()
        return self._held_object_id

    @property
    def grasp_active(self) -> bool:
        return self.held_object_id is not None

    def add_listener(self, listener: Callable) -> None:
        """Observe confirmed 'grasped', 'released', or 'observation_lost' changes.

        Command submission emits 'close_requested' or 'open_requested'; these
        events never claim that an object has attached or detached.
        """
        if listener not in self._listeners:
            self._listeners.append(listener)

    def remove_listener(self, listener: Callable) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _log(self, event, **info):
        if self.event_log is not None:
            self.event_log.log(event, **info)

    def _notify(self, event, object_id, **info):
        self._log(event, object_id=object_id, **info)
        for listener in tuple(self._listeners):
            try:
                listener(event, object_id, **info)
            except Exception as exc:
                self._log('grasp_listener_error', phase=event, error=repr(exc))

    def _set_held(self, object_id, reason):
        old = self._held_object_id
        if old == object_id:
            return
        self._held_object_id = object_id
        if old is not None:
            event = ('released' if self._observation_valid and reason not in ('ambiguous_contacts', 'actor_contact_unavailable')
                     else 'observation_lost')
            self._notify(event, old, reason=reason, mode='physical_contact',
                         tag=self._release_tag if self._pending_action == 'open' else 'contact_lost')
        if object_id is not None:
            self._notify('grasped', object_id, basis='measured_bilateral_contact',
                         frame_id=self._last_frame_id, forces_n=dict(self._forces[object_id]))

    def _update_pending_action(self, contact_ids):
        """Finish a command only from a later contact frame, even if held stays None."""
        if self._pending_action is None or self._last_frame_id is None:
            return
        if self._command_frame is None:
            self._command_frame = self._last_frame_id
            return
        if self._last_frame_id <= self._command_frame:
            return
        if self._pending_action == 'open' and not release_observable(self._snapshot(), self._requested_object_id):
            return
        if self._pending_action == 'close' and self._requested_object_id in self._unobservable_ids:
            return
        if self._pending_action == 'close':
            done = self._held_object_id == self._requested_object_id
        elif self._pending_action == 'open':
            done = (not contact_ids if self._requested_object_id is None
                    else self._requested_object_id not in contact_ids)
        else:
            return
        if done:
            self._pending_action = None

    def _unavailable(self, reason):
        self._observation_valid = False
        self._observation_error = reason
        self._candidate, self._candidate_frames, self._forces = None, 0, {}
        self._set_held(None, reason)

    def update(self) -> dict:
        """Refresh observation only. No actuator or object state is written here."""
        if self._updating:
            return self._snapshot()
        self._updating = True
        try:
            if not callable(self.observe_contacts):
                self._unavailable('contact_observer_unavailable')
                return self._snapshot()
            try:
                frame = self.observe_contacts()
                if frame is None:
                    self._unavailable('contact_observation_unavailable')
                    return self._snapshot()
                if not isinstance(frame, ContactFrame):
                    raise ValueError('observer must return ContactFrame or None')
                if isinstance(frame.frame_id, bool) or not isinstance(frame.frame_id, int) or frame.frame_id < 0:
                    raise ValueError('contact frame_id must be a nonnegative integer')
                if self._last_frame_id is not None and frame.frame_id < self._last_frame_id:
                    raise ValueError('contact frame_id moved backwards; reset observation after a timeline reset')
                forces = {}
                self._unobservable_ids = tuple(frame.unobservable_ids)
                for contact in frame.contacts:
                    if not isinstance(contact, ContactObservation):
                        raise ValueError('contacts must contain ContactObservation values')
                    force = float(contact.normal_force_n)
                    if not math.isfinite(force) or force < 0:
                        raise ValueError('contact normal forces must be finite and nonnegative')
                    obj = self.registry.get(contact.object_id)
                    if (contact.group not in self.contact_groups or obj is None or not obj.pickable
                            or contact.object_id in self._unobservable_ids):
                        continue
                    group = forces.setdefault(contact.object_id, {})
                    group[contact.group] = group.get(contact.group, 0.) + force
                candidates = [obj for obj, groups in forces.items()
                              if all(groups.get(g, 0.) >= self.min_contact_force_n for g in self.contact_groups)]
                candidate = candidates[0] if len(candidates) == 1 else None
                fresh = frame.frame_id != self._last_frame_id
                self._last_frame_id = frame.frame_id
                self._forces, self._observation_valid, self._observation_error = forces, True, None
                if candidate != self._candidate:
                    self._candidate, self._candidate_frames = candidate, int(fresh and candidate is not None)
                elif fresh and candidate is not None:
                    self._candidate_frames += 1
                # Clear lost/ambiguous contact immediately, without a release grace.
                if self._held_object_id != candidate:
                    reason = ('actor_contact_unavailable' if self._held_object_id in self._unobservable_ids
                              else 'ambiguous_contacts' if len(candidates) > 1 else 'bilateral_contact_lost')
                    self._set_held(None, reason)
                if candidate is not None and self._candidate_frames >= self.contact_confirm_frames:
                    self._set_held(candidate, 'measured_bilateral_contact')
                self._update_pending_action(candidates)
            except Exception as exc:
                self._unavailable(f'{type(exc).__name__}: {exc}')
            return self._snapshot()
        finally:
            self._updating = False

    def reset_observation(self):
        """Reset sensor history after a timeline reset; does not move fingers or objects."""
        self._unavailable('observation_reset')
        self._last_frame_id = None
        self._unobservable_ids = ()
        self._pending_action = self._requested_object_id = None
        self._last_command = None
        self._command_frame = None

    def reset(self):
        """Forget temporal observations after timeline reset; no physical state writes."""
        self.reset_observation()

    def _snapshot(self):
        unknown_target = self._requested_object_id in self._unobservable_ids
        status = ('unavailable' if not self._observation_valid else
                  'target_contact_unobservable' if unknown_target else
                  'release_requested' if self._pending_action == 'open' else
                  'holding' if self._held_object_id is not None else
                  'close_requested' if self._pending_action == 'close' else
                  'no_confirmed_hold' if self._unobservable_ids else 'not_holding')
        return dict(grasp_active=self._held_object_id is not None, held_object_id=self._held_object_id,
                    status=status, interaction_mode='physical_contact',
                    holding_basis='measured_bilateral_contact',
                    requested_object_id=self._requested_object_id, last_command=self._last_command,
                    observation_valid=self._observation_valid, observation_error=self._observation_error,
                    unobservable_contact_ids=list(self._unobservable_ids),
                    observation_frame=self._last_frame_id, contact_forces_n={k:dict(v) for k,v in self._forces.items()},
                    bilateral_contact_ids=sorted(oid for oid, forces in self._forces.items()
                        if all(forces.get(group, 0.) >= self.min_contact_force_n for group in self.contact_groups)),
                    contact_confirm_frames=self.contact_confirm_frames, candidate_frames=self._candidate_frames,
                    eef_body_path=self.eef_body_path, eef_offset=self.eef_offset,
                    eef_contact_prims=list(self.eef_contact_prims))

    def get_state(self) -> dict:
        return self.update()

    def _backend_available(self):
        return callable(self.command_gripper) and callable(self.observe_contacts)

    def can_grasp(self, object_id: str) -> GraspResult:
        """Whether closure can be requested; never predicts or claims a grasp."""
        self.update()
        if not self._backend_available() or not self._observation_valid:
            return GraspResult(False, 'physical_contact_backend_unavailable', object_id, 'unavailable')
        if self._held_object_id is not None:
            return GraspResult(False, f'already observing contact hold of {self._held_object_id}', object_id, 'holding')
        obj = self.registry.get(object_id)
        if obj is None or not obj.pickable:
            return GraspResult(False, 'unknown_or_nonpickable_object', object_id, 'rejected')
        blocked = self._access_blocked(object_id)
        if blocked is not None:
            return GraspResult(False, blocked.reason, object_id, 'rejected')
        return GraspResult(True, 'finger_closure_available; contact outcome not established', object_id, 'available')

    def _command(self, action, aperture, object_id, tag=None):
        if not self._backend_available():
            return GraspResult(False, 'physical_contact_backend_unavailable', object_id, 'unavailable')
        if not math.isfinite(aperture) or not 0 <= aperture <= self.open_aperture_m:
            return GraspResult(False, 'aperture_outside_configured_range', object_id, 'rejected')
        try:
            ack = self.command_gripper(float(aperture))
            if ack is False or (isinstance(ack, dict) and ack.get('ok') is False):
                return GraspResult(False, 'gripper_command_refused', object_id, 'rejected')
        except Exception as exc:
            return GraspResult(False, f'gripper_command_failed: {exc}', object_id, 'rejected')
        self._pending_action, self._requested_object_id = action, object_id
        self._command_frame = self._last_frame_id
        if tag is not None:
            self._release_tag = str(tag)
        self._last_command = dict(action=action, aperture_m=float(aperture), object_id=object_id)
        self._notify(f'{action}_requested', object_id, aperture_m=float(aperture))
        return GraspResult(True, f'finger_{action}_requested; physical outcome pending', object_id, 'requested')

    def grasp(self, object_id=None, classes=None, *, aperture_m=None) -> GraspResult:
        """Submit finger closure. The return value never establishes held state."""
        self.update()
        if not self._backend_available() or not self._observation_valid:
            return GraspResult(False, 'physical_contact_backend_unavailable', object_id, 'unavailable')
        if object_id is None:
            object_id, _ = self.nearest_pickable(classes)
        if object_id is None:
            return GraspResult(False, 'no_pickable_target', status='rejected')
        permitted = self.can_grasp(object_id)
        if not permitted.ok:
            return permitted
        if classes is not None and self.registry.get(object_id).semantic_class not in classes:
            return GraspResult(False, 'target_class_not_requested', object_id, 'rejected')
        aperture = self.close_aperture_m if aperture_m is None else float(aperture_m)
        return self._command('close', aperture, object_id)

    def release(self, *, aperture_m=None, tag=RELEASE_TAG_INTENTIONAL) -> GraspResult:
        """Submit finger opening at the current physical pose; preserve all body motion."""
        self.update()
        aperture = self.open_aperture_m if aperture_m is None else float(aperture_m)
        target = self._held_object_id
        if target is None and self._requested_object_id in self._unobservable_ids:
            target = self._requested_object_id
        return self._command('open', aperture, target, tag)

    def eef_position(self):
        import numpy as np
        if self._eef_position_getter is not None:
            return np.asarray(self._eef_position_getter(), dtype=float)
        from pxr import Gf
        return np.array(world_transform(self._stage.GetPrimAtPath(self.eef_body_path)).Transform(Gf.Vec3d(*self.eef_offset)))

    def _access_blocked(self, object_id):
        result = self.access_check(object_id) if self.access_check is not None else None
        return result if result is not None and not result.ok else None

    def nearest_pickable(self, classes=None):
        """Read-only target selection; distance is never evidence of a physical hold."""
        excluded, self.last_skipped = [], []
        while True:
            object_id, distance = self.registry.nearest_pickable(self.eef_position(), classes,
                                                                metric=self.reach_metric, exclude=excluded)
            if object_id is None:
                return None, float('inf')
            blocked = self._access_blocked(object_id)
            if blocked is None:
                return object_id, distance
            self.last_skipped.append(dict(object_id=object_id, reason=blocked.reason))
            excluded.append(object_id)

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

    def magic_grasp(self, object_id=None, **kwargs) -> GraspResult:
        """Reject retired attachment semantics; callers must use physical ``grasp``."""
        return GraspResult(False, 'unsupported_magic_grasp: use grasp and await measured contact',
                           object_id, status='rejected')

    def magic_release(self, **kwargs) -> GraspResult:
        """Reject immediate detach semantics; callers must await physical ``release``."""
        return GraspResult(False, 'unsupported_magic_release: use release and await measured contact loss',
                           self._held_object_id, status='rejected')

    def magic_place(self, position=None, orientation_wxyz=None, **kwargs) -> GraspResult:
        """Reject pose placement without touching the object or gripper."""
        return GraspResult(False, 'unsupported_magic_place: move the robot and request physical release',
                           self._held_object_id, status='rejected')

    def release_in_place(self, **kwargs) -> GraspResult:
        """Reject the legacy release that also zeroed object velocity."""
        return GraspResult(False, 'unsupported_release_in_place: use release and preserve physical motion',
                           self._held_object_id, status='rejected')
