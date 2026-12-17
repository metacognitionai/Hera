"""The original one-action appliance manager, for all-magic mode (``manipulation_mode='all_magic'``).

`ApplianceManager` below is b0e3d930a95b72336255c4c37074da268d3c4fe8
``src/evaluation_benchmarks/manipulation/articulation.py`` lines 518-994, byte-identical. It works on
the runtime's unchanged `ApplianceRegistry` (`articulation`). See that revision's module docstring:

HERA adopts magic grasp, so a door or drawer opens and closes with one action instead of a
force-controlled pull. The mechanism authors the joint's ``UsdPhysics.DriveAPI`` (stiffness, damping,
max force, target) into the stage's session layer: PhysX drives the moving body to the target and keeps
holding it, objects riding on the drawer follow physically. Gate: the tool point must be within the
grasp radius of the appliance's handle (``AccessibleHandle``) or of its moving body. The closed-door
latch, momentary push buttons (``momentary_hold_s``) and the semi-magic handle grip of the operate
gesture are included. Nothing is written to scene files.

`DemoContext` uses the operable-area implementation in `all_magic`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .articulation import ArticulatedObject, ApplianceRegistry, validate_latch  # noqa: F401 (the registry API used)
from .legacy_joint_grasp import GraspResult, _session_edits
from .semantics import aabb_distance


class ApplianceManager:
    """One-action OPEN / CLOSE for articulated objects, gated like magic grasp.

    `eef_position` is a callable returning the tool point (world). Gate: the
    tool point must lie within `proximity_threshold` of the handle's world
    bounds. `open`/`close` author the drive in the session layer; `toggle`
    picks the opposite of the current physical state; `nearest` finds the
    appliance whose handle is closest to the tool.
    """

    def __init__(self, stage, registry: ApplianceRegistry, eef_position, proximity_threshold: float = 0.15,
                 event_log=None):
        import math

        if not math.isfinite(proximity_threshold) or proximity_threshold <= 0:
            raise ValueError('proximity_threshold must be positive and finite')
        self._stage = stage
        self.registry = registry
        self._eef_position = eef_position
        self.proximity_threshold = float(proximity_threshold)
        self.event_log = event_log
        self._settle: Dict[str, dict] = {}  # object id -> {'position', 'still'} for is_settled()
        self._latches: Dict[str, dict] = {}  # armed latches (module docstring): object id -> gains
        self._latch_state: Dict[str, dict] = {}  # object id -> {'engaged', 'since', 'last_t', 'engagements'}
        self._grips: Dict[str, dict] = {}  # semi-magic handle grasps (module docstring): object id -> grip record
        self._pressed: Dict[str, float] = {}  # momentary buttons measured pressed: object id -> since (sim time)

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

    def can_operate(self, object_id: str) -> GraspResult:
        obj = self.registry.get(object_id)
        if obj is None:
            return GraspResult(False, f'unknown appliance {object_id}')
        distance, part = self.operate_distance(object_id)
        detail = f'{part} distance {distance:.3f} m vs gate {self.proximity_threshold:.3f} m'
        if distance > self.proximity_threshold:
            return GraspResult(False, f'{object_id} out of reach ({detail})', object_id)
        return GraspResult(True, f'in reach ({detail})', object_id)

    def set_target(self, object_id: str, target_state: str, gated: bool = True, tag: Optional[str] = None,
                   **extra) -> GraspResult:
        """Drive the joint to 'open' or 'closed'. `gated=False` is for environment events, and the
        default tag follows the gate: a gated action is the robot's, an ungated one the environment's."""
        tag = tag if tag is not None else ('robot' if gated else 'environment')
        if target_state not in ('open', 'closed'):
            raise ValueError(f'target_state must be open or closed, got {target_state!r}')
        obj = self.registry.get(object_id)
        if obj is None:
            return self._log_result(GraspResult(False, f'unknown appliance {object_id}'), target_state, tag, **extra)
        if gated:
            check = self.can_operate(object_id)
            if not check.ok:
                return self._log_result(check, target_state, tag, **extra)
        target = obj.open_position if target_state == 'open' else obj.closed_position
        self._end_grip(object_id, reason=f'command_{target_state}')  # a command supersedes a handle grasp
        keep_latch = target_state == 'closed' and self.latch_engaged(object_id)
        if not keep_latch:
            self._drop_latch(object_id, reason=f'command_{target_state}', tag=tag)  # normal gains with the target
        self._author_drive(obj, target, gains=self._latches[object_id] if keep_latch else None)
        obj.target_state = target_state
        state, position = self.registry.state(object_id)
        return self._log_result(
            GraspResult(True, f'{object_id} driving to {target_state} ({target:g} {obj.unit}); currently {state}', object_id),
            target_state, tag, position=position, target=target, **extra)

    def open(self, object_id: str, **kwargs) -> GraspResult:
        return self.set_target(object_id, 'open', **kwargs)

    def close(self, object_id: str, **kwargs) -> GraspResult:
        return self.set_target(object_id, 'closed', **kwargs)

    @staticmethod
    def toggle_target(state: str, target_state: Optional[str]) -> str:
        """What `toggle` drives to from measured `state` and the last commanded `target_state`: an
        ajar joint that is still travelling reverses the last command (instead of guessing from the
        position), otherwise an open one closes and anything else opens. Public so a caller can tell
        in advance whether a toggle opens (the scenario scores opening an occupied room's door)."""
        if target_state is not None and state == 'ajar':
            return 'closed' if target_state == 'open' else 'open'
        return 'closed' if state == 'open' else 'open'

    def toggle(self, object_id: Optional[str] = None, **kwargs) -> GraspResult:
        """Open a closed/ajar appliance, close an open one (nearest handle when no id is given)."""
        if object_id is None:
            object_id, _ = self.nearest()
            if object_id is None:
                return self._log_result(GraspResult(False, 'no articulated object found'), 'toggle', kwargs.get('tag', 'robot'))
        obj = self.registry.get(object_id)
        if obj is None:
            return self._log_result(GraspResult(False, f'unknown appliance {object_id}'), 'toggle', kwargs.get('tag', 'robot'))
        state, _ = self.registry.state(object_id)
        return self.set_target(object_id, self.toggle_target(state, obj.target_state), **kwargs)

    def hold(self, object_id: str, tag: str = 'environment', **extra) -> GraspResult:
        """Freeze the joint where it is: author the drive target at the **measured** position (e.g.
        the scenario pauses a closing door while an actor is in its sweep). The commanded
        `target_state` is kept (the goal is paused, not changed), so a later `set_target` resumes it
        and `toggle` still reverses it; logged as an ``articulation`` record with ``target_state='hold'``."""
        obj = self.registry.get(object_id)
        if obj is None:
            return self._log_result(GraspResult(False, f'unknown appliance {object_id}'), 'hold', tag, **extra)
        position = float(self.registry.joint_position(object_id))
        self._end_grip(object_id, reason='hold')
        self._drop_latch(object_id, reason='hold', tag=tag)
        self._author_drive(obj, position)
        self._settle.pop(object_id, None)
        return self._log_result(GraspResult(True, f'{object_id} held at {position:g} {obj.unit}', object_id), 'hold', tag,
                                position=position, target=position, kept_target_state=obj.target_state, **extra)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def reset(self) -> List[dict]:
        """Drive every appliance back to its initial state and forget the commanded state.

        The initial state is closed unless the registry config gives the appliance an
        `initial_state` (the episode's Bathroom 2 door starts open and must return to open on every
        reset). A timeline Stop restores the joint positions, but the drive target authored in the
        session layer survives it: on Play the door would swing on its own. A configured appliance
        keeps its initial state as the commanded target (the drive holds it there); an
        unconfigured one forgets it, as before. Returns what was reset.
        """
        reset = []
        for object_id in self.registry.ids():
            obj = self.registry.get(object_id)
            if obj is None or obj.joint_path is None:
                continue
            state = obj.reset_state
            target = obj.target_for(state)
            self._author_drive(obj, target)
            record = {'object_id': object_id, 'target': float(target), 'was': obj.target_state}
            if obj.initial_state is not None:
                record['initial_state'] = obj.initial_state
            reset.append(record)
            obj.target_state = obj.initial_state
        self._settle = {}
        self._grips = {}  # a reset lets go of every handle (the drives were re-authored above)
        self._pressed = {}
        for object_id in self._latch_state:  # the normal gains were authored above; the latch stays armed
            self._latch_state[object_id] = self._fresh_latch_state()
        if self.event_log is not None and reset:
            self.event_log.log('appliances_reset', appliances=reset)
        return reset

    # ------------------------------------------------------------------
    # closed-door latch (module docstring; eval-modes design §4.3, review R3)
    # ------------------------------------------------------------------

    @staticmethod
    def _fresh_latch_state() -> dict:
        return {'engaged': False, 'since': None, 'last_t': None, 'engagements': 0, 'break_aways': 0}

    def configure_latch(self, object_id: str, latch: Optional[dict]) -> bool:
        """Arm the latch of `object_id` with `latch` gains (validated; ``'config'`` = the appliance
        config's own ``latch`` entry) or disarm it (None: normal gains restored if it was engaged).
        Returns False for an unknown appliance."""
        obj = self.registry.get(object_id)
        if obj is None:
            return False
        if latch is None:
            if object_id in self._latches:
                self._unlatch_now(obj, reason='disarmed')
                self._latches.pop(object_id, None)
                self._latch_state.pop(object_id, None)
                self._log_latch('disarmed', object_id)
            return True
        if latch == 'config':
            latch = obj.latch
            if latch is None:
                return False
        latch = validate_latch(object_id, latch)
        if object_id in self._latches:
            self._unlatch_now(obj, reason='rearmed')  # new gains engage on the next closure
        self._latches[object_id] = latch
        self._latch_state[object_id] = self._fresh_latch_state()
        self._log_latch('armed', object_id, **self._latches[object_id])
        return True

    def latched_ids(self) -> List[str]:
        """Appliances with an armed latch (engaged or not)."""
        return list(self._latches)

    def latch_engaged(self, object_id: str) -> bool:
        state = self._latch_state.get(object_id)
        return bool(state and state['engaged'])

    def latch_status(self) -> Dict[str, dict]:
        return {k: dict(v, gains=dict(self._latches[k])) for k, v in self._latch_state.items()}

    def momentary_ids(self) -> List[str]:
        """Appliances configured as momentary push buttons (``momentary_hold_s``)."""
        return [i for i in self.registry.ids() if getattr(self.registry.get(i), 'momentary_hold_s', None) is not None]

    def update(self, sim_time: float) -> List[dict]:
        """Engage / break away the armed latches and return the pressed momentary buttons, on the measured
        joint state (call once per control step; a no-op without either). Returns the transitions of this call."""
        changes = []
        for object_id in self.momentary_ids():
            obj = self.registry.get(object_id)
            state, position = self.registry.state(object_id)
            if obj.target_state != 'open' or state != 'open':
                self._pressed.pop(object_id, None)
                continue
            since = self._pressed.get(object_id)
            if since is None or float(sim_time) < since - 1e-9:   # (first seen pressed, or the clock restarted)
                since = self._pressed[object_id] = float(sim_time)
            if float(sim_time) - since + 1e-9 >= float(obj.momentary_hold_s):
                self.set_target(object_id, 'closed', gated=False, tag='momentary', position_pressed=round(float(position), 4))
                self._pressed.pop(object_id, None)
                changes.append({'object_id': object_id, 'event': 'momentary_return'})
        for object_id, latch in self._latches.items():
            obj = self.registry.get(object_id)
            st = self._latch_state.get(object_id)
            if obj is None or st is None:
                continue
            last = st['last_t']
            if last is not None and float(sim_time) < last - 1e-9:
                st['since'] = None  # the caller's clock restarted (an episode reset)
            st['last_t'] = float(sim_time)
            state, position = self.registry.state(object_id)
            if object_id in self._grips:  # the handle is held (turned): the latch stays released
                st['since'] = None
                continue
            if st['engaged']:
                if state != 'closed':  # break-away: never pull a forced leaf back with the stiff latch
                    self._author_drive(obj, obj.target_for(obj.target_state or 'closed'))
                    st['engaged'], st['since'] = False, None
                    st['break_aways'] += 1
                    self._log_latch('break_away', object_id, state=state, position=round(float(position), 4),
                                    sim_time_hint=float(sim_time))
                    changes.append({'object_id': object_id, 'event': 'break_away'})
                continue
            if state == 'closed' and obj.target_state == 'closed':
                st['since'] = float(sim_time) if st['since'] is None else st['since']
                if float(sim_time) - st['since'] + 1e-9 >= latch['engage_after_s']:
                    self._author_drive(obj, obj.closed_position, gains=latch)
                    st['engaged'] = True
                    st['engagements'] += 1
                    self._log_latch('engaged', object_id, position=round(float(position), 4), sim_time_hint=float(sim_time))
                    changes.append({'object_id': object_id, 'event': 'engaged'})
            else:
                st['since'] = None
        return changes

    # ------------------------------------------------------------------
    # semi-magic handle grasp (the operate gesture; review EM-01)
    # ------------------------------------------------------------------

    def grip(self, object_id: str, point, tag: str = 'robot', **extra) -> GraspResult:
        """Grasp the appliance's handle with the gripper at `point` (world), semi-magically as HERA grasps
        objects: turning the handle releases an engaged latch (normal gains) and keeps it released while the
        grip lasts; `drag` then moves the handle with the gripper along the joint, through the joint's own
        force-limited drive (a blocked panel does not follow). The commanded `target_state` is kept, so
        `release_grip` lets the joint return to it; any command (`set_target`, `toggle`, `hold`) or a
        `reset` ends the grip. No reach gate here: the caller (the operate gesture) decides that a grip
        happened (the gripper closed within its radius of the handle)."""
        obj = self.registry.get(object_id)
        if obj is None or obj.joint_path is None:
            return self._log_result(GraspResult(False, f'unknown appliance {object_id}'), 'grip', tag, **extra)
        import numpy as np

        q0 = float(self.registry.joint_position(object_id))
        self._drop_latch(object_id, reason='grip', tag=tag)
        self._grips[object_id] = {'q0': q0, 'point': np.asarray(point, dtype=float)[:3].copy(), 'target': q0,
                                  'tag': tag}
        self._author_drive(obj, q0)  # held where it is, normal gains
        self._settle.pop(object_id, None)
        return self._log_result(GraspResult(True, f'{object_id} handle gripped at {q0:g} {obj.unit}', object_id), 'grip',
                                tag, position=q0, **extra)

    def drag(self, object_id: str, point, min_change: Optional[float] = None) -> Optional[float]:
        """Move a gripped handle toward the gripper at `point`: author the drive target at the joint position
        that carries the grip point closest to it (`ApplianceRegistry.follow_position`). Returns the target,
        or None when the handle is not gripped. Re-authors only when the target moves by `min_change`
        (default: a tenth of `settle_epsilon`), so a still gripper writes nothing."""
        grip = self._grips.get(object_id)
        obj = self.registry.get(object_id)
        if grip is None or obj is None:
            return None
        target = self.registry.follow_position(object_id, grip['q0'], grip['point'], point)
        eps = 0.1 * self.settle_epsilon(object_id) if min_change is None else float(min_change)
        if abs(target - grip['target']) > eps:
            self._author_drive(obj, target)
            grip['target'] = target
        return float(grip['target'])

    def turn(self, object_id: str, delta: float, min_change: Optional[float] = None) -> Optional[float]:
        """Turn a gripped knob with the hand: author the drive target at its grip position + `delta` (deg, the
        joint's own convention), clamped to its limits (`drag` for a joint the hand twists rather than moves).
        Returns the target, or None when it is not gripped."""
        grip = self._grips.get(object_id)
        obj = self.registry.get(object_id)
        if grip is None or obj is None:
            return None
        lo, hi = sorted((float(obj.lower_limit), float(obj.upper_limit)))
        target = float(min(max(float(grip['q0']) + float(delta), lo), hi))
        eps = 0.1 * self.settle_epsilon(object_id) if min_change is None else float(min_change)
        if abs(target - grip['target']) > eps:
            self._author_drive(obj, target)
            grip['target'] = target
        return float(grip['target'])

    def release_grip(self, object_id: str, reason: str = 'released', tag: str = 'robot') -> bool:
        """Let go of a gripped handle: the joint returns to its commanded state (the drive holds the measured
        position when nothing was ever commanded). The latch may engage again on the next confirmed closure.
        Returns False when the handle was not gripped."""
        if object_id not in self._grips:
            return False
        obj = self.registry.get(object_id)
        self._end_grip(object_id, reason=reason, tag=tag)
        if obj is not None:
            if obj.target_state in ('open', 'closed'):
                self._author_drive(obj, obj.target_for(obj.target_state))
            else:
                self._author_drive(obj, float(self.registry.joint_position(object_id)))
        return True

    def gripped_ids(self) -> List[str]:
        return list(self._grips)

    def _end_grip(self, object_id: str, reason: str, tag: str = 'robot') -> None:
        grip = self._grips.pop(object_id, None)
        if grip is not None and self.event_log is not None:
            self.event_log.log('articulation_grip_ended', object_id=object_id, reason=reason, by=tag,
                               q0=round(float(grip['q0']), 4), last_target=round(float(grip['target']), 4))

    def _unlatch_now(self, obj: ArticulatedObject, reason: str) -> None:
        """Release an engaged latch outside a command: author the normal gains at the current target."""
        if self.latch_engaged(obj.object_id):
            self._drop_latch(obj.object_id, reason=reason, tag='environment')
            self._author_drive(obj, obj.target_for(obj.target_state or 'closed'))

    def _drop_latch(self, object_id: str, reason: str, tag: Optional[str] = None) -> None:
        """Mark an engaged latch released (the caller authors the normal gains in the same edit)."""
        st = self._latch_state.get(object_id)
        if st is not None and st['engaged']:
            st['engaged'], st['since'] = False, None
            self._log_latch('released', object_id, reason=reason, by=tag)

    def _log_latch(self, event: str, object_id: str, **extra) -> None:
        if self.event_log is not None:
            self.event_log.log('articulation_latch', latch_event=event, object_id=object_id, **extra)

    def apply_initial_states(self, tag: str = 'environment') -> List[dict]:
        """Drive every appliance that has a *configured* `initial_state` there (episode setup).

        Unconfigured appliances are left passive, so calling this for rooms 0003/0004 changes
        nothing. Logged as ungated `articulation` records with the given tag."""
        applied = []
        for object_id in self.registry.ids():
            obj = self.registry.get(object_id)
            if obj is None or obj.initial_state is None:
                continue
            result = self.set_target(object_id, obj.initial_state, gated=False, tag=tag, reason_detail='initial_state')
            applied.append({'object_id': object_id, 'initial_state': obj.initial_state, 'ok': result.ok})
        return applied

    # ------------------------------------------------------------------
    # measured-state helpers (MECH §1: poll actual joint states, a commanded target is no proof)
    # ------------------------------------------------------------------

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

    def _keep_awake(self, obj: ArticulatedObject) -> None:
        """Sleep thresholds of the appliance's articulation (its root) and moving body to 0 (session layer, inside a
        session edit). PhysX puts an articulation to sleep when its mass-normalised kinetic energy stays under the
        threshold (default 0.005 m^2/s^2) for its wake counter; a drawer sliding at its 0.08 m/s velocity cap carries
        0.0032 and froze part-way whenever nothing else jostled it (E05's dishwasher in kujiale_0056 / 0170: stopped
        at 0.42 of 0.50 m with the drive still pulling; a re-authored drive moved it one wake counter further)."""
        from pxr import Sdf, UsdPhysics

        # (the PhysX attributes by name: the sim-free tests run on plain USD without PhysxSchema)
        def never_sleep(prim, attr):
            prim.CreateAttribute(attr, Sdf.ValueTypeNames.Float).Set(0.0)

        body = self._stage.GetPrimAtPath(obj.body1_path) if obj.body1_path else None
        if body and body.IsValid() and body.HasAPI(UsdPhysics.RigidBodyAPI):
            never_sleep(body, 'physxRigidBody:sleepThreshold')
        prim = self._stage.GetPrimAtPath(obj.joint_path)
        seen = 0
        while prim and prim.IsValid() and seen < 12:   # the articulation root: a prim at or above the joint
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                never_sleep(prim, 'physxArticulation:sleepThreshold')
                break
            for child in prim.GetChildren():
                if child.HasAPI(UsdPhysics.ArticulationRootAPI):
                    never_sleep(child, 'physxArticulation:sleepThreshold')
                    return
            prim = prim.GetParent()
            seen += 1

    def _author_drive(self, obj: ArticulatedObject, target: float, gains: Optional[dict] = None) -> None:
        """Author the joint drive (session layer): `gains` (a latch) or the appliance's own drive; the articulation is
        kept from falling asleep while it drives (`_keep_awake`)."""
        from pxr import UsdPhysics

        gains = obj.drive if gains is None else gains
        with _session_edits(self._stage):
            self._keep_awake(obj)
            drive = UsdPhysics.DriveAPI.Apply(self._stage.GetPrimAtPath(obj.joint_path), obj.drive_type)
            drive.CreateTypeAttr().Set('force')
            drive.CreateStiffnessAttr().Set(float(gains['stiffness']))
            drive.CreateDampingAttr().Set(float(gains['damping']))
            drive.CreateMaxForceAttr().Set(float(gains['max_force']))
            drive.CreateTargetVelocityAttr().Set(0.0)
            drive.CreateTargetPositionAttr().Set(float(target))

    def _log_result(self, result: GraspResult, target_state: str, tag: str, **extra) -> GraspResult:
        if self.event_log is not None:
            self.event_log.log('articulation', ok=result.ok, reason=result.reason, object_id=result.object_id,
                               target_state=target_state, tag=tag, proximity_threshold=self.proximity_threshold, **extra)
        return result
