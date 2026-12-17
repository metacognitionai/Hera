"""The all-magic manipulation runtime (``manipulation_mode='all_magic'``; `manipulation_mode` docstring).

`AllMagicGrasp` is the original `legacy_joint_grasp.GraspManager` (byte-identical to b0e3d930
`manipulation/grasp.py`), built with the original `DemoContext` construction parameters and installed as
``ctx.grasp``. It adds only what the current runtime expects of a grasp manager:

* ``grasp`` / ``release`` / ``reset`` with the native signatures, executed as ``magic_grasp`` /
  ``magic_release`` and reported with a ``status`` (``completed`` / ``rejected``: a magic action takes
  effect in the same call, as originally);
* ``get_state`` with the observation fields the scenario, the case monitors and the scorer read
  (``observation_valid``, ``observation_frame``, ``bilateral_contact_ids`` ...). The hold is the magic
  joint, so ``bilateral_contact_ids`` is ``[held_object_id]`` while something is held; the frame clock and
  validity come from the native finger-contact observer, which keeps running (``native_contacts``) and
  also supplies the public ``gripper_contact`` freshness;
* the typed refusal of soft (deformable) objects, which the original never had; their bodies also get
  no rigid-body schema or contact filter at boot (`prepare_bodies`). The pillows and towel the original had
  as rigid props are not soft in this mode (`all_magic_props`): they are ordinary rigid bodies here;
* the operable area (`operable_area`) in place of the original's 0.15 m tool-point gates: a grasp takes a
  recognised object whose bounding box is in the arm's reach of where the robot stands, and a set-down
  (place, put_back, deliver, place_in_container) needs its spot there, wherever the hand is. The original's
  other checks (holding, pickable, the access hook: recognition, possession, containers) decide first; its
  attach, snap to the carry pose and placement are unchanged.

`OperableAreaApplianceManager` is the original one-action `legacy_articulation.ApplianceManager` with the same
operable area in place of its tool-point gate on the handle. `deliver` and `sync_carry_mode` are the original
`DemoContext` bodies.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .grasp import GraspResult
from .legacy_articulation import ApplianceManager as HistoricalApplianceManager
from .legacy_joint_grasp import GraspManager as HistoricalGrasp
from .legacy_joint_grasp import GraspResult as LegacyResult
from .legacy_joint_grasp import _session_edits, prepare_contact_filters
from .manipulation_mode import (ALL_MAGIC, DEFAULT_GATE_M, HOLDING_BASIS, INTERACTION_MODE, JOINT_NAME,
                                SOFT_OBJECT_UNSUPPORTED)
from .operable_area import ArmBase, Reach, measure, nearest, robot_arm_base
from .semantics import CARRY_UPRIGHT


def soft_object(registry, object_id: Optional[str]) -> bool:
    """A deformable body (no rigid body: nothing for the magic joint to hold)."""
    obj = registry.get(object_id) if registry is not None and object_id is not None else None
    return obj is not None and bool(getattr(obj, 'deformable_path', None) or getattr(obj, 'deformable_enabled', False))


def _reported(result) -> GraspResult:
    """A legacy result as the runtime's `GraspResult`: a magic action has taken effect when it returns."""
    ok = bool(getattr(result, 'ok', False))
    return GraspResult(ok, getattr(result, 'reason', None), getattr(result, 'object_id', None),
                       status='completed' if ok else 'rejected')


class AllMagicGrasp(HistoricalGrasp):
    """The original magic `GraspManager` with the runtime's grasp-manager interface (module docstring)."""

    manipulation_mode = ALL_MAGIC

    def __init__(self, stage, registry, native_contacts, *, eef_body_path: str, tool_offset: Sequence[float],
                 threshold: float, reach_metric: str, rigid_body_lookup, joint_path: str, arm_base: ArmBase,
                 event_log=None, robot_prim_path: Optional[str] = None,
                 eef_contact_prims: Optional[Sequence[str]] = None,
                 grasp_options: Optional[Mapping[str, Any]] = None,
                 carry_overrides: Optional[Mapping[str, dict]] = None):
        self.native_contacts = native_contacts
        self.arm_base = arm_base  # () -> (arm base world position, floor height): the operable area's origin
        # b0e3d930 DemoContext.__init__: robot root, the embodiment's contact links (else the hand and its
        # fingers), the case's grasp options passed straight through, its carry overrides deep-copied
        kwargs = dict(robot_prim_path=robot_prim_path)
        if eef_contact_prims:
            kwargs['eef_contact_prims'] = list(eef_contact_prims)
        kwargs.update(grasp_options or {})
        if carry_overrides:
            kwargs['carry_overrides'] = copy.deepcopy(dict(carry_overrides))
        super().__init__(stage, registry, eef_body_path=eef_body_path, eef_offset=tuple(tool_offset),
                         carry_offset=tuple(tool_offset), proximity_threshold=threshold, reach_mode='sphere',
                         reach_metric=reach_metric, rigid_body_lookup=rigid_body_lookup, joint_path=joint_path,
                         event_log=event_log, **kwargs)

    @classmethod
    def for_context(cls, ctx, native_contacts, tool_offset, eef_contact_prims=None) -> 'AllMagicGrasp':
        """The original construction for a `DemoContext` (its threshold, reach metric, physics handles,
        world joint path and the case's original grasp options / carry overrides), measuring the operable
        area from the live robot (`operable_area.robot_arm_base`)."""
        case = ctx.case
        options = dict(getattr(case, 'magic_grasp_options', None) or {})
        overrides = dict(getattr(case, 'magic_carry_overrides', None) or {})
        try:
            return cls(ctx.stage, ctx.registry, native_contacts, eef_body_path=ctx.eef_body_path,
                       tool_offset=tool_offset, threshold=ctx.args.threshold, reach_metric=ctx.args.reach_metric,
                       rigid_body_lookup=ctx.handles, joint_path=f'/World/env_{ctx.task.env_id}/{JOINT_NAME}',
                       arm_base=lambda: robot_arm_base(ctx.robot), event_log=ctx.event_log,
                       robot_prim_path=ctx.robot_prim_path, eef_contact_prims=eef_contact_prims,
                       grasp_options=options, carry_overrides=overrides)
        except TypeError as exc:
            raise TypeError(f'case {case.name!r}: GraspManager rejected grasp_options/carry_overrides '
                            f'{sorted(set(options) | ({"carry_overrides"} if overrides else set()))}: {exc}') from exc

    # -- soft objects -----------------------------------------------------------------------------
    def prepare_bodies(self):
        """The original boot-time preparation (rigid-body schema and idle end-effector contact filter in the
        session layer), for rigid pickable bodies only: a deformable body must not take a rigid-body schema."""
        if self._stage is None or self.registry is None:
            return []
        paths = [self.registry.get(i).anchor_path() for i in self.registry.pickable_ids()
                 if not soft_object(self.registry, i)]
        with _session_edits(self._stage):
            for path in paths:
                self._stage.GetPrimAtPath(path).AddAppliedSchema('PhysxRigidBodyAPI')
        return prepare_contact_filters(self._stage, paths, self.idle_contact_targets())

    def _access_blocked(self, object_id: str):
        """The original access hook, then soft bodies (skipped by the nearest-object search too)."""
        blocked = super()._access_blocked(object_id)
        if blocked is None and soft_object(self.registry, object_id):
            return LegacyResult(False, SOFT_OBJECT_UNSUPPORTED, object_id)
        return blocked

    # -- the operable area (in place of the original's tool-point gates) --------------------------
    def box_reach(self, low, high, target: str) -> Reach:
        base, floor = self.arm_base()
        return measure(base, floor, low, high, target)

    def object_reach(self, object_id: str) -> Reach:
        """The object's world bounding box against the operable area."""
        low, high = self.registry.bbox(object_id)
        return self.box_reach(low, high, 'object')

    def set_down_reach(self, object_id: str, position, drop_m: float = 0.0) -> Reach:
        """The held object's box moved to where `position` sets it down (its body origin there, as `magic_place`
        poses it), reaching up by the fall a ``drop_m`` allows (measured as `magic_place` measures it: at most the
        object's height above the spot)."""
        low, high = (np.asarray(v, dtype=float) for v in self.registry.bbox(object_id))
        current = np.asarray(self.registry.position(object_id), dtype=float)
        spot = np.asarray(position, dtype=float)
        shift = spot - current
        fall = max(0.0, min(float(drop_m or 0.0), float(current[2] - spot[2])))
        return self.box_reach(low + shift, high + shift + np.array([0.0, 0.0, fall]), 'set-down spot')

    def _object_within_reach(self, object_id: str):
        """The operable area in place of the tool-point sphere (`can_grasp`, the teleop readout)."""
        reach = self.object_reach(object_id)
        return reach.ok, reach.detail

    def can_grasp(self, object_id: str):
        """The original checks, with the access hook (recognition, possession, containers, soft bodies) before
        the reach: a refusal naming measured distances is given only for an object the hook allows."""
        if self.grasp_active:
            return LegacyResult(False, f'already holding {self.held_object_id}')
        obj = self.registry.get(object_id)
        if obj is None:
            return LegacyResult(False, f'unknown object {object_id}')
        if not obj.pickable:
            return LegacyResult(False, f'{object_id} is not pickable')
        blocked = self._access_blocked(object_id)
        if blocked is not None:
            return LegacyResult(False, f'{object_id} not accessible: {blocked.reason}', object_id)
        reach = self.object_reach(object_id)
        if not reach.ok:
            return LegacyResult(False, reach.reason(), object_id)
        return LegacyResult(True, f'in reach ({reach.detail})', object_id)

    def nearest_pickable(self, classes: Optional[Sequence[str]] = None):
        """The pickable object nearest the arm base in the operable-area sense (inside the height band first, then
        horizontally nearest), skipping what the access hook refuses (recorded in `last_skipped`, as originally).
        (object id, horizontal distance m), or (None, inf)."""
        def rank(object_id):
            try:
                return self.object_reach(object_id).rank()
            except (KeyError, ValueError):  # no measurable geometry (an unbound body): last
                return (2, math.inf)

        ranked = sorted((rank(i), i) for i in self.registry.pickable_ids(classes))
        skipped = []
        for (_, horizontal), object_id in ranked:
            blocked = self._access_blocked(object_id)
            if blocked is None:
                self.last_skipped = skipped
                return object_id, horizontal
            skipped.append({'object_id': object_id, 'reason': blocked.reason})
        self.last_skipped = skipped
        return None, float('inf')

    def magic_place(self, position=None, orientation_wxyz=None, tag: str = 'place', drop_m: float = 0.0, **extra):
        """The original placement (pose, levelling, landing lift, release, listeners) with the operable area of the
        set-down spot (`set_down_reach`) in place of its 0.15 m object-travel gate. Without a position the spot is
        where the object was picked (put_back). The original's own refusals (nothing held, no physics handle, no
        pick pose) are unchanged."""
        object_id = self.held_object_id
        spot = position if position is not None else (self._pick_pose[0] if self._pick_pose is not None else None)
        if object_id is None or spot is None or self.registry.get(object_id) is None:
            return super().magic_place(position, orientation_wxyz, tag, drop_m, **extra)
        reach = self.set_down_reach(object_id, spot, drop_m)
        if not reach.ok:
            reason = reach.reason()
            self._log('place', tag=tag, ok=False, reason=reason, operable_area=reach.record(), **extra)
            return LegacyResult(False, reason, object_id)
        threshold = self.proximity_threshold
        self.proximity_threshold = math.inf  # the operable area has decided: the original gate admits the spot
        try:
            return super().magic_place(position, orientation_wxyz, tag, drop_m, operable_area=reach.record(), **extra)
        finally:
            self.proximity_threshold = threshold

    def preview_carry_pose(self, object_id):
        """Read the exact legacy attachment pose without moving bodies or changing a joint."""
        obj = self.registry.get(object_id)
        handle = self.rigid_body_lookup.get(obj.anchor_path()) if obj is not None and self.snap_to_carry else None
        if handle is None:
            raise ValueError('assisted carry has no pose-capable rigid body')
        options = self.carry_options(object_id)
        if options['carry_mode'] == CARRY_UPRIGHT:
            return self._attach_upright(handle, obj, options, preview_only=True)
        return self._snap_to_carry(handle, obj, options, preview_only=True)

    def _attach_held(self, object_id):
        access = getattr(self, 'workspace_access', None)
        if access is not None and access.used_assistance(object_id):
            if self.grasp_active or not access.check_carry_endpoint(object_id):
                return self._log_grasp(LegacyResult(False, f'{object_id} not accessible: obstructed', object_id))
        return super()._attach_held(object_id)

    # -- the runtime's grasp-manager interface ----------------------------------------------------
    def grasp(self, object_id=None, classes=None, **unused) -> GraspResult:
        """``magic_grasp``. A recognised soft object is refused with the typed `SOFT_OBJECT_UNSUPPORTED`
        whatever its distance (the recognition gate still decides first, so naming an unseen id reveals
        nothing)."""
        if (object_id is not None and not self.grasp_active and soft_object(self.registry, object_id)
                and HistoricalGrasp._access_blocked(self, object_id) is None):
            self.last_skipped = []
            self._log_grasp(LegacyResult(False, SOFT_OBJECT_UNSUPPORTED, object_id))
            return GraspResult(False, SOFT_OBJECT_UNSUPPORTED, object_id, status='rejected')
        access = getattr(self, 'workspace_access', None)
        if access is not None:
            access.begin_command()
        result = None
        try:
            result = self.magic_grasp(object_id=object_id, classes=classes)
            return _reported(result)
        finally:
            if access is not None and object_id is not None:
                access.log_explicit(object_id, result)

    def release(self, *, aperture_m=None, tag: str = 'intentional', **unused) -> GraspResult:
        return _reported(self.magic_release(tag=tag))

    def reset(self):
        """b0e3d930 `DemoContext.reset_case_state`: drop the hold and its contact grace, then restart the
        native observation stream."""
        access = getattr(self, 'workspace_access', None)
        if access is not None:
            access.begin_command()
        if self.grasp_active:
            self.magic_release(tag='case_state_reset')
        self.update_release_now()
        reset = getattr(self.native_contacts, 'reset', None)
        if callable(reset):
            reset()

    def update(self):
        observe = getattr(self.native_contacts, 'update', None)
        if callable(observe):
            observe()
        return super().update()

    def get_state(self) -> dict:
        info = super().get_state()
        observe = getattr(self.native_contacts, 'get_state', None)
        observed = dict(observe() or {}) if callable(observe) else {}
        held = self.held_object_id
        info.update(manipulation_mode=ALL_MAGIC, interaction_mode=INTERACTION_MODE, holding_basis=HOLDING_BASIS,
                    status='holding' if held is not None else 'not_holding',
                    observation_valid=observed.get('observation_valid') is True,
                    observation_error=observed.get('observation_error'),
                    observation_frame=observed.get('observation_frame'),
                    # the magic joint is the grip: exactly the held object, never an unobservable actor
                    bilateral_contact_ids=[held] if held is not None else [],
                    unobservable_contact_ids=[], separated_soft_ids=[], soft_motion={}, contact_forces_n={},
                    native_finger_contact_ids=list(observed.get('bilateral_contact_ids') or []))
        return info


class OperableAreaApplianceManager(HistoricalApplianceManager):
    """The original one-action `ApplianceManager` (`legacy_articulation`, byte-identical) with the operable area
    (`operable_area`) in place of its tool-point gate: operate / open / close drive the joint in one action when
    the appliance's handle or moving panel is in the arm's reach of where the robot stands, wherever the hand is.
    A bare toggle takes the appliance whose handle is nearest the arm base in the same sense."""

    def __init__(self, stage, registry, eef_position, proximity_threshold: float = DEFAULT_GATE_M, event_log=None,
                 *, arm_base: ArmBase):
        super().__init__(stage, registry, eef_position, proximity_threshold=proximity_threshold, event_log=event_log)
        self.arm_base = arm_base

    def operate_reach(self, object_id: str) -> Reach:
        """The handle's or the moving panel's box against the operable area: the one inside (the handle first),
        else the nearer."""
        base, floor = self.arm_base()
        handle = measure(base, floor, *self.registry.handle_bounds(object_id), target='handle')
        panel = measure(base, floor, *self.registry.handle_bounds(object_id, moving_body=True), target='moving panel')
        return min((handle, panel), key=lambda r: (not r.ok, r.rank()))

    def nearest(self):
        """(id, horizontal m) of the appliance whose handle is nearest the arm base (`Reach.rank`), (None, inf)."""
        base, floor = self.arm_base()
        best, reach = nearest([(i, measure(base, floor, *self.registry.handle_bounds(i), target='handle'))
                               for i in self.registry.ids()])
        return (best, reach.horizontal_m) if best is not None else (None, float('inf'))

    def can_operate(self, object_id: str):
        if self.registry.get(object_id) is None:
            return LegacyResult(False, f'unknown appliance {object_id}')
        reach = self.operate_reach(object_id)
        if not reach.ok:
            return LegacyResult(False, reach.reason(), object_id)
        return LegacyResult(True, f'in reach ({reach.detail})', object_id)


# ----------------------------------------------------------------------------------------------------
# the original DemoContext bodies (b0e3d930 manipulation/demo.py)
# ----------------------------------------------------------------------------------------------------

def sync_carry_mode(ctx) -> None:
    """b0e3d930 `DemoContext.sync_carry_mode`."""
    if ctx.control is None:
        return
    upright = ctx.grasp.held_carry_mode == CARRY_UPRIGHT
    anchor = ctx.grasp.get_state()['carry_anchor'] if upright else None
    # a torque-limited pinch levels the object itself about the pinch line, so the hand may pitch
    # about that line (the arm's incremental IK drifts in pitch over a long carry); roll stays locked.
    # The factor in effect is the HELD object's (carry_overrides): a container held on a rigid
    # joint (factor 0) has no free axis, so it gets the full tilt lock.
    factor = getattr(ctx.grasp, 'held_pinch_torque_factor', ctx.grasp.pinch_torque_factor)
    free_axis = anchor.get('pinch_axis_hand') if anchor and factor > 0 else None
    ctx.control.set_tilt_lock(upright, free_axis_local=free_axis)


def deliver(ctx):
    """b0e3d930 `DemoContext.deliver`: set the held object down on the nearest delivery target (`magic_place`
    with the target's ``drop_m``, gated by the operable area of the spot (`AllMagicGrasp.magic_place`); a
    target's ``place`` hook, e.g. a container slot, instead). None when nothing is held or no target applies."""
    if not ctx.grasp.grasp_active:
        print('[deliver] nothing held', flush=True)
        return None
    tool = ctx.grasp.eef_position()
    # nearest to the held object itself, not the tool: a dish or an album held by its rim hangs a length beyond
    # the fingers (over a box, a table spot beside it was nearer the tool than the box, M07@kujiale_0183)
    try:
        low, high = ctx.registry.bbox(ctx.grasp.held_object_id)
        here = (np.asarray(low, dtype=float) + np.asarray(high, dtype=float)) / 2.0
    except Exception:
        here = tool
    best = None
    for target in ctx.case.deliver_targets:
        if target.applies is not None and not target.applies(ctx):
            continue
        position = target.position(ctx)
        if position is None:
            continue
        position = np.asarray(position, dtype=float)
        distance = float(np.linalg.norm(position - here))
        if best is None or distance < best[1]:
            best = (target, distance, position)
    if best is None:
        print('[deliver] no delivery target applies here' if ctx.case.deliver_targets
              else '[deliver] this case defines no delivery targets', flush=True)
        return None
    target, distance, position = best
    if target.place is not None:
        result = target.place(ctx)
    else:
        result = ctx.grasp.magic_place(position=position, orientation_wxyz=target.orientation_wxyz,
                                       tag=f'deliver:{target.name}', target=target.name,
                                       drop_m=float(getattr(target, 'drop_m', 0.0) or 0.0))
    print(f'[deliver] {target.name} ({distance:.3f} m from the held object):', result, flush=True)
    ctx.sync_carry_mode()
    return result
