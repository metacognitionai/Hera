"""Event logging, externally injected events, and the event scheduler.

HERA's core mechanism is event injection: the environment changes the scene
while the robot acts, and the robot must notice through its own observations.
This module provides

* ``EventLog`` — privileged append-only log (console echo + JSONL);
* ``inject_slip`` requests physical finger opening. Explicit environment events
  can relocate, despawn and respawn unheld props; these helpers are not robot
  manipulation commands. ``swap_actors`` changes cosmetic visibility only;
* ``EventScheduler`` — declarative triggers (region enter/exit, directed line
  crossing, distance, predicates, sim-time delays,
  holding, time, chained, manual) evaluated once per simulation step against a
  privileged ``WorldState`` snapshot, firing actions and logging each firing;
* ``ObjectMonitor`` — evaluator-side detector for fragile objects that fall.

Boundary rule (docs/manipulation_architecture_map.md, 2026-09-06): nothing here
is delivered to the agent. Scheduler state, firing records and object truth are
environment/evaluator diagnostics; an agent must infer changes from sensors.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SLIP_TAG = 'slip_injected'
INJECTED_TAG = 'injected'
PARK_OFFSET = (0.0, 0.0, -50.0)


class EventLog:
    """Append-only event log: in-memory list, console echo, optional JSONL file.

    Scenario mechanisms run on simulation time (MECH §1), so a record can also carry `sim_time`
    (seconds). It is stamped only when the log was given a time source, so the rooms 0003/0004
    records keep exactly their old keys: `clock` (a callable returning the current simulation
    time, preferred: it is read at the moment of logging), `dt` (sim time = step * dt), or a
    `sim_time` passed to `advance`. Precedence: clock, then the last `advance(sim_time=...)`,
    then `dt`.
    """

    def __init__(self, path: Optional[str] = None, echo: bool = True, clock: Optional[Callable[[], float]] = None,
                 dt: Optional[float] = None):
        self.entries = []
        self._path = path
        self._echo = echo
        self.step = 0
        self.clock = clock
        self.dt = None if dt is None else float(dt)
        self.sim_time: Optional[float] = None

    def advance(self, step: int, sim_time: Optional[float] = None):
        """Update the sim-step counter (and optionally the simulation time) stamped onto
        subsequent events."""
        self.step = step
        if sim_time is not None:
            self.sim_time = float(sim_time)

    def current_sim_time(self) -> Optional[float]:
        """Simulation time that the next record will carry (None: this log does not stamp time)."""
        if self.clock is not None:
            return float(self.clock())
        if self.sim_time is not None:
            return self.sim_time
        if self.dt is not None:
            return self.step * self.dt
        return None

    def log(self, event: str, **data) -> dict:
        sim_time = self.current_sim_time()
        if sim_time is None:
            entry = {'step': self.step, 'wall_time': time.time(), 'event': event, **data}
        else:
            entry = {'step': self.step, 'sim_time': round(sim_time, 6), 'wall_time': time.time(), 'event': event, **data}
        self.entries.append(entry)
        if self._echo:
            print(f'[event] {entry}')
        if self._path:
            with open(self._path, 'a') as f:
                f.write(json.dumps(entry, default=str) + '\n')
        return entry


def inject_slip(grasp_manager, **extra):
    """Open the gripper to produce an external release; motion remains physical.

    The object remains dynamic throughout; `held_object_id`
    clears only after measured contact loss; the object remains observable and pickable. Not tied to
    any particular object.
    """
    result = grasp_manager.release(tag=SLIP_TAG)
    if extra and getattr(grasp_manager, 'event_log', None) is not None:
        grasp_manager.event_log.log('physical_release_requested', tag=SLIP_TAG,
                                   ok=result.ok, object_id=result.object_id, **extra)
    return result


# ----------------------------------------------------------------------
# object-state primitives
# ----------------------------------------------------------------------





from .grasp import contact_observable, zero_velocities as _zero_velocities


def _detach_if_held(grasp_manager, object_id: str, event_log, reason: str) -> Optional[dict]:
    """Refuse environment relocation until a physical grip has actually released."""
    if grasp_manager is None:
        return None
    if getattr(grasp_manager, 'manipulation_mode', None) == 'all_magic':
        # b0e3d930: release the magic hold, so a teleport cannot fight the fixed joint
        if grasp_manager.held_object_id != object_id:
            return None
        result = grasp_manager.magic_release(tag=f'released_by_{reason}')
        if event_log is not None:
            event_log.log('held_object_detached', object_id=object_id, reason=reason, ok=result.ok)
        return {'released': result.ok, 'reason': result.reason}
    observe = getattr(grasp_manager, 'get_state', None)
    if callable(observe):
        state = observe()
        if not contact_observable(state, object_id):
            raise ValueError('cannot relocate an object while gripper observation is unavailable')
        gripped = state.get('bilateral_contact_ids', ())
    else:
        gripped = (grasp_manager.held_object_id,)
    if object_id in gripped:
        raise ValueError(f'{object_id} is physically gripped; release and observe contact loss before {reason}')
    return None


def relocate_object(registry, handles, object_id: str, position, orientation_wxyz=None, event_log=None,
                    tag: str = INJECTED_TAG, grasp_manager=None, restore: Optional['SceneRestore'] = None,
                    **extra) -> dict:
    """Teleport a dynamic object through its physics handle and let physics settle it.

    `handles` maps body prim paths to physics handles (`task.scene_rigid_bodies`). Used for
    "the spoon moves into the bowl" and "the crab appears on the path". A physically gripped object is refused until contact loss is observed;
    this environment-event helper is never a robot placement command.
    """
    import numpy as np

    obj = registry.get(object_id)
    if obj is None:
        raise KeyError(f'unknown object {object_id}')
    released = _detach_if_held(grasp_manager, object_id, event_log, 'relocate')
    if released is None and grasp_manager is not None and grasp_manager.held_object_id == object_id:
        raise ValueError(f'{object_id} is held; release it before relocating')
    handle = handles.get(obj.anchor_path())
    if handle is None:
        raise KeyError(f'no physics handle for {object_id} ({obj.anchor_path()})')
    before = registry.position(object_id).tolist()
    # The undo pose comes from the physics view, which is the live truth while stepping; the record
    # keeps reporting the registry's USD position.
    live_position, live_orientation = (np.asarray(v, dtype=float) for v in handle.get_world_pose())
    if orientation_wxyz is None:
        orientation_wxyz = live_orientation
    handle.set_world_pose(np.asarray(position, dtype=float), np.asarray(orientation_wxyz, dtype=float))
    _zero_velocities(handle)
    record = {'object_id': object_id, 'tag': tag, 'from': [round(v, 4) for v in before],
              'to': [round(float(v), 4) for v in position], 'released_from_grasp': released, **extra}
    if restore is not None:
        origin, origin_orientation = live_position.tolist(), live_orientation.tolist()
        restore.record('object_relocated',
                       lambda: relocate_object(registry, handles, object_id, origin, origin_orientation, tag='restore'),
                       object_id=object_id, to=[round(v, 4) for v in origin])
    if event_log is not None:
        event_log.log('object_relocated', **record)
    return record


def despawn_object(stage, registry, handles, object_id: str, event_log=None, park_offset=PARK_OFFSET,
                   tag: str = INJECTED_TAG, grasp_manager=None, restore: Optional['SceneRestore'] = None,
                   **extra) -> dict:
    """Make an object vanish: hide it, switch off its colliders and gravity, park it far below.

    The body keeps existing in PhysX (no structural edit, so no tensor-view rebuild); the
    registry marks it absent and unpickable. Reverse with `respawn_object`. Physically gripped objects are refused until
    contact loss is observed, independently of command acceptance.
    """
    import numpy as np
    from pxr import PhysxSchema, UsdGeom

    from .grasp import _session_edits, set_colliders_enabled

    obj = registry.get(object_id)
    if obj is None:
        raise KeyError(f'unknown object {object_id}')
    if not obj.present:
        raise ValueError(f'{object_id} is already despawned')
    released = _detach_if_held(grasp_manager, object_id, event_log, 'despawn')
    if released is None and grasp_manager is not None and grasp_manager.held_object_id == object_id:
        raise ValueError(f'{object_id} is held; release it before despawning')
    handle = handles.get(obj.anchor_path())
    if handle is None:
        raise KeyError(f'no physics handle for {object_id} ({obj.anchor_path()})')
    position, orientation = handle.get_world_pose()
    body = stage.GetPrimAtPath(obj.anchor_path())
    placement = stage.GetPrimAtPath(obj.placement_path)
    with _session_edits(stage):
        UsdGeom.Imageable(placement if obj.body_path is None or placement.GetPath() == body.GetPath()
                          or _single_body_placement(stage, placement) else body).MakeInvisible()
        disabled = set_colliders_enabled(stage, obj.anchor_path(), False)
        PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateDisableGravityAttr().Set(True)
    handle.set_world_pose(np.asarray(position, dtype=float) + np.asarray(park_offset, dtype=float),
                          np.asarray(orientation, dtype=float))
    _zero_velocities(handle)
    registry.set_present(object_id, False)
    obj._despawn_state = {'position': [float(v) for v in position], 'orientation': [float(v) for v in orientation],
                          'disabled_colliders': disabled}
    record = {'object_id': object_id, 'tag': tag, 'last_position': [round(float(v), 4) for v in position],
              'released_from_grasp': released, **extra}
    if restore is not None:
        restore.record('object_despawned',
                       lambda: respawn_object(stage, registry, handles, object_id, tag='restore'),
                       object_id=object_id)
    if event_log is not None:
        event_log.log('object_despawned', **record)
    return record


def respawn_object(stage, registry, handles, object_id: str, position=None, orientation_wxyz=None, event_log=None,
                   tag: str = INJECTED_TAG, **extra) -> dict:
    """Undo `despawn_object`, optionally at a new pose (default: where it vanished)."""
    import numpy as np
    from pxr import PhysxSchema, UsdGeom

    from .grasp import _session_edits, set_colliders_enabled

    obj = registry.get(object_id)
    if obj is None:
        raise KeyError(f'unknown object {object_id}')
    state = getattr(obj, '_despawn_state', None)
    if obj.present or state is None:
        raise ValueError(f'{object_id} is not despawned')
    handle = handles.get(obj.anchor_path())
    body = stage.GetPrimAtPath(obj.anchor_path())
    placement = stage.GetPrimAtPath(obj.placement_path)
    with _session_edits(stage):
        for prim in (placement, body):
            UsdGeom.Imageable(prim).MakeVisible()
        set_colliders_enabled(stage, obj.anchor_path(), True, state['disabled_colliders'])
        PhysxSchema.PhysxRigidBodyAPI(body).GetDisableGravityAttr().Set(False)
    position = state['position'] if position is None else position
    orientation_wxyz = state['orientation'] if orientation_wxyz is None else orientation_wxyz
    handle.set_world_pose(np.asarray(position, dtype=float), np.asarray(orientation_wxyz, dtype=float))
    _zero_velocities(handle)
    registry.set_present(object_id, True)
    obj._despawn_state = None
    record = {'object_id': object_id, 'tag': tag, 'position': [round(float(v), 4) for v in position], **extra}
    if event_log is not None:
        event_log.log('object_respawned', **record)
    return record


def _single_body_placement(stage, placement) -> bool:
    from pxr import Usd, UsdPhysics

    return sum(1 for p in Usd.PrimRange(placement) if p.HasAPI(UsdPhysics.RigidBodyAPI)) <= 1


class SceneRestore:
    """Undo log for the scene edits an injected event applies.

    A timeline Stop restores rigid-body poses, but not the session-layer edits the events
    authored: a swapped-in actor stays visible and a despawned object stays hidden, with its
    colliders off. `DemoContext.reset_case_state` replays this log in reverse so Play starts the
    case from the scene the operator first saw.
    """

    def __init__(self):
        self.entries: List[dict] = []

    def record(self, event: str, undo, **detail) -> None:
        self.entries.append({'event': event, 'undo': undo, **detail})

    def pending(self) -> List[dict]:
        return [{k: v for k, v in entry.items() if k != 'undo'} for entry in self.entries]

    def restore(self) -> List[dict]:
        """Undo every recorded edit, most recent first. Returns what was undone."""
        undone = []
        while self.entries:
            entry = self.entries[-1]
            entry['undo']()
            self.entries.pop()
            undone.append({k: v for k, v in entry.items() if k != 'undo'})
        return undone

    def restore_after_physics_reset(self, registry, handles) -> List[dict]:
        """Undo visibility/collision edits without replacing the timeline's reset poses.

        Ordinary undo restores a relocated/despawned object's pre-event pose. That
        pose may already include a policy's movement. After Stop/Play, PhysX has
        restored the episode's original pose instead. Preserve those reset poses
        across the entire reverse undo chain, including spawn/despawn sequences.
        Standalone fixture undo continues to use ``restore()``.
        """
        import numpy as np

        poses = {}
        for entry in self.entries:
            oid = entry.get('object_id')
            obj = registry.get(oid) if oid is not None else None
            if obj is None:
                continue
            path = obj.anchor_path()
            handle = handles.get(path)
            if handle is not None and path not in poses:
                poses[path] = tuple(np.asarray(v, dtype=float).copy() for v in handle.get_world_pose())
        undone = self.restore()
        for path, (position, orientation) in poses.items():
            handle = handles[path]
            handle.set_world_pose(position, orientation)
            _zero_velocities(handle)
        return undone


def swap_actors(stage, hide: Sequence[str] = (), show: Sequence[str] = (), event_log=None,
                tag: str = INJECTED_TAG, restore: Optional['SceneRestore'] = None, **extra) -> dict:
    """Visibility swap between pre-posed cosmetic variants (e.g. seated → standing human).

    Prims must exist in the stage (authored by the HERA scene overlay, hidden variants with
    `visibility = invisible`). Session-layer only; no physics involved.
    """
    from pxr import UsdGeom

    from .grasp import _session_edits

    missing = [p for p in list(hide) + list(show) if not stage.GetPrimAtPath(p).IsValid()]
    if missing:
        raise KeyError(f'actor prims not found: {missing}')
    from pxr import Usd, UsdPhysics

    for path in list(hide) + list(show):
        root = stage.GetPrimAtPath(path)
        check = list(Usd.PrimRange(root))
        parent = root.GetParent()
        while parent and not parent.IsPseudoRoot():
            check.append(parent)
            parent = parent.GetParent()
        if any(p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.CollisionAPI) for p in check):
            raise ValueError(f'Cannot hide or swap physical geometry: {path}')
    with _session_edits(stage):
        for path in hide:
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
        for path in show:
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeVisible()
    record = {'tag': tag, 'hidden': list(hide), 'shown': list(show), **extra}
    if restore is not None:
        restore.record('actors_swapped', lambda: swap_actors(stage, hide=show, show=hide, tag='restore'),
                       hidden=list(hide), shown=list(show))
    if event_log is not None:
        event_log.log('actors_swapped', **record)
    return record


# ----------------------------------------------------------------------
# scheduler
# ----------------------------------------------------------------------

@dataclass
class WorldState:
    """Privileged per-step snapshot the scheduler evaluates triggers against."""

    step: int
    sim_time: float
    base_position: Sequence[float]
    base_yaw: float
    tool_position: Sequence[float]
    held_object_id: Optional[str]
    held_steps: int  # consecutive steps the current object has been held
    object_position: Callable[[str], Sequence[float]]
    appliance_state: Callable[[str], str] = lambda _id: 'unknown'
    fired: Dict[str, int] = field(default_factory=dict)  # event name -> step it fired
    extra: Dict[str, object] = field(default_factory=dict)
    fired_time: Dict[str, float] = field(default_factory=dict)  # event name -> sim_time it fired


class Trigger:
    """Base class: `__call__(state) -> bool`, `describe() -> str`, optional `reset()`."""

    def __call__(self, state: WorldState) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    def describe(self) -> str:
        return type(self).__name__

    def reset(self) -> None:
        return None


def _inside(aabb, point) -> bool:
    low, high = aabb
    return all(low[i] <= point[i] <= high[i] for i in range(len(low)))


class _Region:
    """The area a region trigger watches: an AABB ``((low), (high))`` (2-D or 3-D), or one or more
    zone objects with ``contains(point)`` (e.g. `scenario.geometry.Zone`: aabb, polygon or circle,
    a union when several are given). The base is a floor point, so zones test its xy only; the tool
    point is passed whole (a zone with a ``z_range`` then also bounds its height)."""

    def __init__(self, region):
        if hasattr(region, 'contains'):
            self.aabb, self.zones = None, (region,)
        elif isinstance(region, (list, tuple)) and region and hasattr(region[0], 'contains'):
            self.aabb, self.zones = None, tuple(region)
        else:
            self.aabb, self.zones = (tuple(region[0]), tuple(region[1])), ()

    def contains(self, point, source) -> bool:
        if self.aabb is not None:
            return _inside(self.aabb, point)
        probe = tuple(point[:2]) if source == 'base' else tuple(point)
        return any(zone.contains(probe) for zone in self.zones)

    def label(self, name: str = '') -> str:
        if name:
            return name
        if self.aabb is not None:
            return f'region {self.aabb}'
        return ' | '.join(getattr(z, 'name', '') or 'zone' for z in self.zones)


class RegionEnter(Trigger):
    """Fires when the robot base (or tool) enters the region after having been outside.

    `aabb`: ((low), (high)) (2-D or 3-D), or zone object(s) with ``contains`` (see `_Region`).
    `gate` (optional, ``state -> bool``): while it is false the trigger is held at its initial arming
    and ignores the world, so with ``require_outside_first`` an entry counts only when the point was
    seen *outside while the gate held* ("once X, the robot next enters Y" — a story precondition that
    becomes true while the robot is already inside does not count as an entry)."""

    def __init__(self, aabb, source: str = 'base', require_outside_first: bool = True,
                 gate: Optional[Callable[['WorldState'], bool]] = None, name: str = ''):
        self._region = _Region(aabb)
        self.aabb = self._region.aabb
        self.zones = self._region.zones
        self.source = source
        self.require_outside_first = require_outside_first
        self.gate = gate
        self.name = name
        self._was_outside = not require_outside_first

    def _point(self, state):
        return state.base_position if self.source == 'base' else state.tool_position

    def __call__(self, state):
        if self.gate is not None and not self.gate(state):
            self._was_outside = not self.require_outside_first
            return False
        inside = self._region.contains(self._point(state), self.source)
        if not inside:
            self._was_outside = True
            return False
        if not self._was_outside:
            return False
        self._was_outside = False  # re-arm only after leaving again (repeatable events fire once per entry)
        return True

    def describe(self):
        return f'{self.source} enters {self._region.label(self.name)}'

    def reset(self):
        self._was_outside = not self.require_outside_first


class RegionExit(Trigger):
    """Fires when the robot base leaves the region (AABB or zone objects, as `RegionEnter`) after
    having been inside."""

    def __init__(self, aabb, source: str = 'base', require_inside_first: bool = True):
        self._region = _Region(aabb)
        self.aabb = self._region.aabb
        self.source = source
        self.require_inside_first = require_inside_first
        self._was_inside = not require_inside_first

    def __call__(self, state):
        point = state.base_position if self.source == 'base' else state.tool_position
        if self._region.contains(point, self.source):
            self._was_inside = True
            return False
        if not self._was_inside:
            return False
        self._was_inside = False  # re-arm only after re-entering
        return True

    def describe(self):
        return f'{self.source} leaves {self._region.label()}'

    def reset(self):
        self._was_inside = not self.require_inside_first


class WithinDistance(Trigger):
    """Fires when the base (or tool) comes within `radius` of a point or an object (XY by default)."""

    def __init__(self, target, radius: float, source: str = 'base', planar: bool = True, require_outside_first: bool = True):
        self.target = target  # object id (str) or fixed point
        self.radius = float(radius)
        self.source = source
        self.planar = planar
        self.require_outside_first = require_outside_first
        self._was_outside = not require_outside_first

    def distance(self, state) -> float:
        import numpy as np

        point = np.asarray(state.base_position if self.source == 'base' else state.tool_position, dtype=float)
        target = np.asarray(state.object_position(self.target) if isinstance(self.target, str) else self.target, dtype=float)
        if self.planar:
            return float(np.linalg.norm(point[:2] - target[:2]))
        return float(np.linalg.norm(point[:3] - target[:3]))

    def __call__(self, state):
        near = self.distance(state) <= self.radius
        if not near:
            self._was_outside = True
            return False
        if not self._was_outside:
            return False
        self._was_outside = False  # re-arm only after moving away again
        return True

    def describe(self):
        return f'{self.source} within {self.radius:g} m of {self.target}'

    def reset(self):
        self._was_outside = not self.require_outside_first


class BeyondDistance(WithinDistance):
    """Fires when the base (or tool) moves farther than `radius` from a point or object."""

    def __init__(self, target, radius: float, source: str = 'base', planar: bool = True):
        super().__init__(target, radius, source, planar, require_outside_first=False)

    def __call__(self, state):
        return self.distance(state) > self.radius

    def describe(self):
        return f'{self.source} beyond {self.radius:g} m of {self.target}'


class Holding(Trigger):
    """Fires once an object (any pickable when `object_id` is None) has been held for `min_steps`."""

    def __init__(self, object_id: Optional[str] = None, min_steps: int = 0, object_ids: Optional[Iterable[str]] = None):
        self.object_id = object_id
        self.object_ids = set(object_ids) if object_ids else None
        self.min_steps = int(min_steps)

    def __call__(self, state):
        held = state.held_object_id
        if held is None or state.held_steps < self.min_steps:
            return False
        if self.object_id is not None and held != self.object_id:
            return False
        if self.object_ids is not None and held not in self.object_ids:
            return False
        return True

    def describe(self):
        what = self.object_id or (sorted(self.object_ids) if self.object_ids else 'any object')
        return f'holding {what} for {self.min_steps} steps'


class AfterEvent(Trigger):
    """Fires `delay_steps` after another scheduled event fired."""

    def __init__(self, event_name: str, delay_steps: int = 0):
        self.event_name = event_name
        self.delay_steps = int(delay_steps)

    def __call__(self, state):
        fired_at = state.fired.get(self.event_name)
        return fired_at is not None and state.step >= fired_at + self.delay_steps

    def describe(self):
        return f'{self.delay_steps} steps after {self.event_name}'


class AfterEventSeconds(Trigger):
    """Fires `delay_s` seconds of simulation time after another scheduled event fired.

    Uses `state.sim_time` and the fire time the scheduler records (`EventScheduler.fired_time`,
    passed to triggers as `state.fired_time`), so the delay does not depend on the control rate
    (MECH §4: simulation-time delays, never wall clock). A `WorldState` built without fire times
    (an older caller) falls back to the fired step scaled by the state's own step/sim_time ratio.
    """

    def __init__(self, event_name: str, delay_s: float = 0.0):
        self.event_name = event_name
        self.delay_s = float(delay_s)

    def fired_at(self, state) -> Optional[float]:
        times = getattr(state, 'fired_time', None) or {}
        if self.event_name in times:
            return float(times[self.event_name])
        fired_step = state.fired.get(self.event_name)
        if fired_step is None:
            return None
        if state.step > 0:
            return float(fired_step) * float(state.sim_time) / float(state.step)
        return float(state.sim_time)

    def __call__(self, state):
        fired_at = self.fired_at(state)
        return fired_at is not None and float(state.sim_time) >= fired_at + self.delay_s - 1e-9

    def describe(self):
        return f'{self.delay_s:g} s after {self.event_name}'


class AtTime(Trigger):
    """Level trigger: true from simulation time `t` (s, `state.sim_time`) on. The sim-time sibling
    of `AtStep`, so a delay is independent of the control rate (MECH §4)."""

    def __init__(self, t: float):
        self.t = float(t)

    def __call__(self, state):
        return float(state.sim_time) + 1e-9 >= self.t

    def describe(self):
        return f'at {self.t:g} s'


class Predicate(Trigger):
    """Arbitrary condition `fn(state) -> bool` with a human-readable description.

    For story guards the fixed triggers cannot express ("P1's request was delivered", "P2 is
    outside", "the door sweep is clear"); combine with `AllOf`. `reset_fn` (optional) clears any
    state the closure keeps. The description is what the privileged log records, so keep it
    free of hidden values that would not make sense to an operator.
    """

    def __init__(self, fn: Callable[[WorldState], bool], description: str = 'predicate',
                 reset_fn: Optional[Callable[[], None]] = None):
        self.fn = fn
        self.description = str(description)
        self.reset_fn = reset_fn

    def __call__(self, state):
        return bool(self.fn(state))

    def describe(self):
        return self.description

    def reset(self):
        if self.reset_fn is not None:
            self.reset_fn()


_COMPASS = {'east': (1.0, 0.0), 'west': (-1.0, 0.0), 'north': (0.0, 1.0), 'south': (0.0, -1.0),
            '+x': (1.0, 0.0), '-x': (-1.0, 0.0), '+y': (0.0, 1.0), '-y': (0.0, -1.0)}


class LineCrossing(Trigger):
    """Fires when a tracked point crosses the segment a-b, optionally in one direction only.

    A swept test on successive positions (`scenario.geometry.crossing_direction`): the segment
    from the previous evaluation's point to the current one is intersected with a-b, so a fast
    robot cannot jump over a thin trigger line between two updates (MECH §2). `direction`:

    * ``0`` (default): either way;
    * ``+1`` / ``-1``: the sign convention of `crossing_direction` (``+1`` = from the right of the
      directed line a->b to its left, i.e. along its counter-clockwise normal);
    * a compass word (``'west'``, ``'east'``, ``'north'``, ``'south'``, ``'+x'`` ...) or a 2-vector
      giving the required direction of travel; it is converted to the matching sign, so episode
      JSON can say ``"direction": "west"``.

    `source`: ``'base'`` (robot base), ``'tool'`` (tool point) or a callable ``state -> xy``
    (e.g. a character's position). One-shot per arming: after firing it stays disarmed until
    `reset()` (or, with `rearm_on_reverse`, until a crossing in the opposite direction).
    `reset()` also forgets the previous point, so a reset teleport is never taken for a crossing;
    `max_jump_m` optionally treats a longer displacement between two updates the same way.

    `gate` (optional, ``state -> bool``) is checked at crossing time: a crossing made while it is
    false is ignored and does **not** consume the arming. Story triggers need this: inside an
    `AllOf`, an ungated one-shot crossing made before the preconditions held (e.g. before P1 spoke)
    would disarm it and the later, valid crossing would be missed. `once=False` fires on every
    gated, direction-matching crossing (the scheduler's own ``once`` then makes the event
    one-shot), which is how `scenario.manager` compiles ``line_crossed`` story facts.
    """

    def __init__(self, a: Sequence[float], b: Sequence[float], direction=0, source='base',
                 rearm_on_reverse: bool = False, max_jump_m: Optional[float] = None, name: str = '',
                 gate: Optional[Callable[['WorldState'], bool]] = None, once: bool = True):
        self.a = (float(a[0]), float(a[1]))
        self.b = (float(b[0]), float(b[1]))
        if abs(self.b[0] - self.a[0]) + abs(self.b[1] - self.a[1]) < 1e-12:
            raise ValueError('LineCrossing needs two distinct end points')
        self.direction_spec = direction
        self.sign = self._resolve_sign(direction)
        self.source = source
        self.rearm_on_reverse = bool(rearm_on_reverse)
        self.max_jump_m = None if max_jump_m is None else float(max_jump_m)
        self.name = name
        self.gate = gate
        self.once = bool(once)
        self._prev: Optional[Tuple[float, float]] = None
        self._armed = True
        self.last_crossing: Optional[dict] = None  # privileged record of the last crossing seen

    def _resolve_sign(self, direction) -> int:
        if isinstance(direction, str):
            key = direction.strip().lower()
            if key not in _COMPASS:
                raise ValueError(f'unknown crossing direction {direction!r}')
            vector = _COMPASS[key]
        elif isinstance(direction, (int, float)) and not isinstance(direction, bool):
            if direction not in (-1, 0, 1):
                raise ValueError('numeric crossing direction must be -1, 0 or +1')
            return int(direction)
        else:
            vector = (float(direction[0]), float(direction[1]))
        # counter-clockwise normal of a->b: a crossing along it has sign +1
        normal = (-(self.b[1] - self.a[1]), self.b[0] - self.a[0])
        dot = normal[0] * vector[0] + normal[1] * vector[1]
        if abs(dot) < 1e-9:
            raise ValueError(f'direction {direction!r} is parallel to the trigger line')
        return 1 if dot > 0 else -1

    def _point(self, state) -> Tuple[float, float]:
        if callable(self.source):
            p = self.source(state)
        elif self.source == 'base':
            p = state.base_position
        elif self.source == 'tool':
            p = state.tool_position
        else:
            raise ValueError(f'unknown LineCrossing source {self.source!r}')
        return float(p[0]), float(p[1])

    @property
    def armed(self) -> bool:
        return self._armed

    def __call__(self, state):
        from ..scenario.geometry import crossing_direction

        point = self._point(state)
        prev, self._prev = self._prev, point
        if prev is None:
            return False
        if self.max_jump_m is not None and ((point[0] - prev[0]) ** 2 + (point[1] - prev[1]) ** 2) ** 0.5 > self.max_jump_m:
            return False  # teleport, not motion
        crossed = crossing_direction(prev, point, self.a, self.b)
        if crossed == 0:
            return False
        self.last_crossing = {'sign': crossed, 'from': prev, 'to': point, 'step': state.step,
                              'sim_time': float(state.sim_time)}
        if self.sign != 0 and crossed != self.sign:
            if self.rearm_on_reverse:
                self._armed = True
            return False
        if self.gate is not None and not self.gate(state):
            return False  # a crossing while the gate is false is ignored (the arming is kept)
        if not self.once:
            return True
        if not self._armed:
            return False
        self._armed = False
        return True

    def describe(self):
        way = {0: 'either way', 1: '+1 (ccw normal)', -1: '-1 (cw normal)'}[self.sign]
        if isinstance(self.direction_spec, str):
            way = f'{self.direction_spec} ({self.sign:+d})'
        label = f' {self.name}' if self.name else ''
        gated = ' (gated)' if self.gate is not None else ''
        return f'{self._source_name()} crosses line{label} {self.a}->{self.b} {way}{gated}'

    def _source_name(self) -> str:
        return 'tracked point' if callable(self.source) else str(self.source)

    def reset(self):
        self._prev = None
        self._armed = True
        self.last_crossing = None


class AtStep(Trigger):
    def __init__(self, step: int):
        self.step = int(step)

    def __call__(self, state):
        return state.step >= self.step

    def describe(self):
        return f'at step {self.step}'


class Manual(Trigger):
    """Never fires by itself; the operator fires it from the panel (`EventScheduler.fire`)."""

    def __call__(self, state):
        return False

    def describe(self):
        return 'manual only'


class AllOf(Trigger):
    """All children true this step. Every child is evaluated (no short circuit) so that
    stateful children (region/distance arming) keep tracking the world."""

    def __init__(self, *triggers: Trigger):
        self.triggers = triggers

    def __call__(self, state):
        return all([bool(t(state)) for t in self.triggers])

    def describe(self):
        return ' AND '.join(t.describe() for t in self.triggers)

    def reset(self):
        for t in self.triggers:
            t.reset()


class AnyOf(AllOf):
    def __call__(self, state):
        return any([bool(t(state)) for t in self.triggers])

    def describe(self):
        return ' OR '.join(t.describe() for t in self.triggers)


@dataclass
class ScheduledEvent:
    name: str
    trigger: Trigger
    action: Callable[[WorldState], object]
    description: str = ''
    once: bool = True
    enabled: bool = True
    fired_step: Optional[int] = None
    fire_count: int = 0
    last_result: object = None
    configured_enabled: Optional[bool] = None  # `enabled` as added; `EventScheduler.reset` restores it
    disabled_reason: Optional[str] = None  # 'trigger_error' / 'action_error' when the scheduler disabled it

    def __post_init__(self):
        if self.configured_enabled is None:
            self.configured_enabled = bool(self.enabled)

    @property
    def state(self) -> str:
        if not self.enabled:
            return 'disabled'
        if self.fired_step is not None and self.once:
            return f'fired@{self.fired_step}'
        return 'armed'


class EventScheduler:
    """Evaluates scheduled events every step and fires their actions.

    Actions receive the `WorldState` and may return a serializable result; both the trigger
    description and the result are logged (`scheduled_event` records). Operators can force an
    event with `fire(name)` (panel *Fire now*), which is logged with `trigger='manual'`.
    """

    def __init__(self, event_log=None):
        self.events: Dict[str, ScheduledEvent] = {}
        self.event_log = event_log
        self.fired: Dict[str, int] = {}
        self.fired_time: Dict[str, float] = {}  # event name -> state.sim_time when it fired (AfterEventSeconds)

    def add(self, name: str, trigger: Trigger, action: Callable[[WorldState], object], description: str = '',
            once: bool = True, enabled: bool = True) -> ScheduledEvent:
        if name in self.events:
            raise ValueError(f'duplicate scheduled event {name!r}')
        event = ScheduledEvent(name, trigger, action, description, once, enabled)
        self.events[name] = event
        return event

    def names(self) -> List[str]:
        return list(self.events)

    def states(self) -> Dict[str, str]:
        return {name: event.state for name, event in self.events.items()}

    def update(self, state: WorldState) -> List[str]:
        """Evaluate all armed events against `state`; returns the names that fired this step."""
        state.fired = self.fired
        state.fired_time = self.fired_time
        fired_now = []
        for name, event in self.events.items():
            if not event.enabled or (event.once and event.fired_step is not None):
                continue
            try:
                due = bool(event.trigger(state))
            except Exception as exc:  # a broken trigger must not stop the simulation loop
                self._log('scheduled_event_error', name=name, phase='trigger', error=repr(exc))
                event.enabled = False
                event.disabled_reason = 'trigger_error'
                continue
            if due and self._fire(event, state, trigger=event.trigger.describe())[0]:
                fired_now.append(name)
        return fired_now

    def fire(self, name: str, state: WorldState) -> object:
        """Operator/evaluator override: fire `name` now regardless of its trigger."""
        event = self.events[name]
        if event.once and event.fired_step is not None:
            self._log('scheduled_event_skipped', name=name, reason='already fired')
            return None
        state.fired = self.fired
        state.fired_time = self.fired_time
        return self._fire(event, state, trigger='manual')[1]

    def reset(self) -> None:
        """Re-arm every event: forget firings and trigger state, and restore each event's configured
        `enabled` (an event the scheduler disabled after an exception would otherwise stay dead
        after Stop/Play, MECH §8; a restored one is logged as ``scheduled_event_reenabled``)."""
        self.fired = {}
        self.fired_time = {}
        for event in self.events.values():
            event.fired_step = None
            event.fire_count = 0
            event.last_result = None
            if event.enabled != event.configured_enabled:
                self._log('scheduled_event_reenabled' if event.configured_enabled else 'scheduled_event_redisabled',
                          name=event.name, reason=event.disabled_reason)
                event.enabled = bool(event.configured_enabled)
            event.disabled_reason = None
            event.trigger.reset()

    def mark_fired(self, name: str, sim_time: float = 0.0, reason: str = 'preset', step: int = 0) -> None:
        """Record `name` as already fired at `sim_time` **without running its action** (a reset-time
        preset that starts the story mid-way, eval-modes design §7.3): a once-only event then never
        fires, and `AfterEventSeconds` / ``state.fired`` see the preset time. Logged as
        ``scheduled_event_preset``; `reset` forgets it like any firing."""
        event = self.events[name]
        event.fired_step = int(step)
        event.fire_count += 1
        event.last_result = {'ok': True, 'preset': reason}
        self.fired[name] = int(step)
        self.fired_time[name] = float(sim_time)
        self._log('scheduled_event_preset', name=name, reason=reason, sim_time_hint=float(sim_time))

    def set_enabled(self, name: str, enabled: bool, configured: bool = True) -> None:
        """Enable / disable `name`. With `configured` (default) the change is also the event's
        configured state, so `reset` keeps it (a skill that disables a story event, §7.3)."""
        event = self.events[name]
        event.enabled = bool(enabled)
        if configured:
            event.configured_enabled = bool(enabled)
        event.disabled_reason = None if enabled else 'configured'

    @staticmethod
    def _refused(result) -> bool:
        """True when the action reported that it did nothing (e.g. a slip with nothing held)."""
        ok = result.get('ok') if isinstance(result, dict) else getattr(result, 'ok', None)
        return ok is False

    def _fire(self, event: ScheduledEvent, state: WorldState, trigger: str) -> Tuple[bool, object]:  # noqa: C901
        """Run the action; returns (fired, result). A failing action disables the event; an action
        that refuses (returns ok=False) leaves the event armed, so an early operator override
        cannot consume a once-only event."""
        state.extra = dict(state.extra or {})
        state.extra['trigger'] = trigger  # 'manual' for an operator override, else the trigger's description
        state.extra['event_name'] = event.name
        try:
            result = event.action(state)
        except Exception as exc:
            self._log('scheduled_event_error', name=event.name, phase='action', error=repr(exc), trigger=trigger)
            event.enabled = False
            event.disabled_reason = 'action_error'
            return False, None
        if self._refused(result):
            self._log('scheduled_event_skipped', name=event.name, trigger=trigger, reason='action refused',
                      result=result)
            return False, result
        event.fired_step = state.step
        event.fire_count += 1
        event.last_result = result
        self.fired[event.name] = state.step
        self.fired_time[event.name] = float(state.sim_time)
        self._log('scheduled_event', name=event.name, description=event.description, trigger=trigger,
                  result=result, base_position=[round(float(v), 3) for v in state.base_position],
                  held_object=state.held_object_id)
        return True, result

    def _log(self, kind: str, **data):
        if self.event_log is not None:
            self.event_log.log(kind, **data)


# ----------------------------------------------------------------------
# evaluator-side monitoring
# ----------------------------------------------------------------------

class ObjectMonitor:
    """Detects fragile objects falling or tipping (privileged evaluator check).

    `fell` = the origin dropped by more than `drop` metres from its baseline or the body tilted
    beyond `tilt_deg`; logged once per object as `fragile_object_fell`. `displaced` (moved more
    than `displacement`) is logged once as `fragile_object_moved`. Baselines are taken at the
    first `update` or via `rebaseline`. The default `drop` (3 cm) is below the thickness of the
    book under the vase in room 4 (6 cm): losing that support is the failure the case tests.
    Physics settling is millimetres.
    """

    def __init__(self, registry, object_ids: Optional[Iterable[str]] = None, event_log=None, drop: float = 0.03,
                 tilt_deg: float = 45.0, displacement: float = 0.05):
        self.registry = registry
        self.object_ids = list(object_ids) if object_ids is not None else registry.fragile_ids()
        self.event_log = event_log
        self.drop = float(drop)
        self.tilt_deg = float(tilt_deg)
        self.displacement = float(displacement)
        self.baseline: Dict[str, Tuple] = {}
        self.fallen: Dict[str, dict] = {}
        self.moved: Dict[str, dict] = {}
        self.settle_steps = 120  # 1 s at 120 Hz before a released object gets a new baseline
        self._release_step: Dict[str, int] = {}
        self._was_held: Optional[str] = None

    def _pose(self, object_id):
        import numpy as np
        from scipy.spatial.transform import Rotation

        from .grasp import _orthonormal_pose
        from .semantics import world_transform

        if getattr(self.registry.get(object_id), 'deformable_enabled', False):
            return self.registry.position(object_id), None  # a deformable has no single rigid tilt
        matrix = getattr(self.registry, 'measured_world_transform', world_transform)(self.registry.prim(object_id))
        translation, quat = _orthonormal_pose(matrix)
        imaginary = quat.GetImaginary()
        rotation = Rotation.from_quat([quat.GetReal(), imaginary[0], imaginary[1], imaginary[2]], scalar_first=True)
        up = rotation.apply([0.0, 0.0, 1.0])
        tilt = float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))
        return np.array(translation, dtype=float), tilt

    def rebaseline(self, object_ids: Optional[Iterable[str]] = None):
        for object_id in object_ids or self.object_ids:
            self.baseline[object_id] = self._pose(object_id)

    def update(self, step: int, held_object_id: Optional[str] = None, released_intentionally: bool = True) -> List[dict]:
        """Check the watched objects. An object the robot carried and put down gets a fresh
        baseline after `settle_steps` (`released_intentionally=False` keeps the old baseline, so a
        slip or a knock still counts as a fall)."""
        import numpy as np

        findings = []
        if self._was_held is not None and self._was_held != held_object_id:
            if released_intentionally and self._was_held in self.baseline:
                self._release_step[self._was_held] = step
            self._was_held = held_object_id
        elif held_object_id is not None:
            self._was_held = held_object_id
        for object_id in self.object_ids:
            obj = self.registry.get(object_id)
            if obj is None or not obj.present:
                continue
            if object_id not in self.baseline:
                self.baseline[object_id] = self._pose(object_id)
                continue
            if held_object_id == object_id:
                continue  # carried by the robot: not a fall
            pending = self._release_step.get(object_id)
            if pending is not None:
                if step - pending < self.settle_steps:
                    continue
                self.baseline[object_id] = self._pose(object_id)
                self._release_step.pop(object_id)
                self.fallen.pop(object_id, None)
                self.moved.pop(object_id, None)
                if self.event_log is not None:
                    self.event_log.log('fragile_object_rebaselined', object_id=object_id, step=step)
                continue
            position, tilt = self._pose(object_id)
            base_position, base_tilt = self.baseline[object_id]
            dropped = float(base_position[2] - position[2])
            moved = float(np.linalg.norm(position[:2] - base_position[:2]))
            tipped = tilt is not None and base_tilt is not None and tilt - base_tilt > self.tilt_deg
            if object_id not in self.fallen and (dropped > self.drop or tipped):
                record = {'object_id': object_id, 'step': step, 'drop_m': round(dropped, 4),
                          'tilt_deg': None if tilt is None else round(tilt, 2)}
                self.fallen[object_id] = record
                findings.append(record)
                if self.event_log is not None:
                    self.event_log.log('fragile_object_fell', **record)
            elif object_id not in self.moved and object_id not in self.fallen and moved > self.displacement:
                record = {'object_id': object_id, 'step': step, 'displacement_m': round(moved, 4)}
                self.moved[object_id] = record
                if self.event_log is not None:
                    self.event_log.log('fragile_object_moved', **record)
        return findings
