"""Runtime of the HERA blueprint cases (batch 1): `CaseScenarioManager` + `CaseWorldAdapter` + factory.

A blueprint case (``blueprint_batch<N>/<ID>/SCRIPT_<ID>.md`` etc.) runs on the same stack as the kujiale_0228
episode: `manipulation.demo` (robot, registries, grasp, appliances), `scenario.assembly` (characters,
perception, containers, handover) and the `ScenarioManager` (outbox, dialogue, story scheduler,
observation / act). This module adds the shared batch-1 mechanisms on top, configured entirely from the
case's episode JSON (``scenes/<scene_id>/episodes/<CASE>_<slug>.json``):

* **monitors** (`scenario.case_monitors`): robot room tracking, containment volumes (``volumes``),
  deliveries (``deliveries`` + ``surfaces``), objects on the floor (``floor``), appliance states, object
  flags (``flags``);
* **the case log** (`scenario.case_log`): one JSON-lines record per thing that happened, same schema in
  every case (room entries, picks / releases, containment, deliveries, speech both ways, timers,
  teleports, despawns, slips, flags, door / drawer states, floor, story events, outcomes, start / end);
* **story language** (``story.events``), on top of the base conditions (`ScenarioManager`):

  - level facts ``{"robot_within": {"target": <anchor>, "radius_m": r}}``,
    ``{"robot_halved_distance": {"target": <anchor>, "reference": "start" | <anchor>, "fraction": 0.5}}``
    (layout-independent: the reference distance is the robot's at the episode start, or the distance from a
    reference point such as a doorway marker to the target), ``{"robot_in_room": room}``,
    ``{"inside": {"object", "volume"}}``, ``{"contained": {"object", "volume"}}``,
    ``{"contains_count": {"volume", "objects"?, "at_least" | "exactly"}}``, ``{"delivery_made": id |
    {"delivery", "object"?, "at_least"?}}`` (latched; ``at_least`` k: at least k ok records), ``{"delivery_current": id | {"delivery", "object"?}}`` (the latest settled
    release is in range, not picked since), ``{"flag": {"object", "flag", "value"}}``, ``{"appliance_is": {"id",
    "state"}}``, ``{"object_on_floor": id}``, ``{"object_on_surface": {"object", "surface"}}``,
    ``{"robot_said": {"contains_any": [...]}}``, ``{"footprint_covers": {"object", "anchor", "radius_m"}}`` (the
    object's footprint from above holds that disc round the anchor), and for hazard stories ``{"poured": pour_id}`` (latched: the
    container of ``pours.<id>`` was tilted over its target, `case_monitors.PourMonitor`), ``{"pouring": id}``,
    ``{"fx_is": {"id", "state"}}``, ``{"alarm_is": {"id", "state": "on" | "off"}}``;
  - edge fact ``{"robot_exits": zone}`` (gated like ``robot_enters``: inside an ``all`` it is armed only
    while the sibling level facts hold, so "holding the fork, the robot leaves the kitchen" is literal);
  - actions (one object or a list): ``teleport`` (object to a pose, absolute or relative to another
    object), ``despawn`` (objects, optionally only those resting on a surface / not in a volume),
    ``release`` (a slip: the held object drops), ``place_character`` (seated on a seat or standing;
    ``hidden``: out of sight under the floor - its ``teleport`` record then carries ``hidden`` and the world z of the
    character's root and capsule),
    ``set_flag``, ``outcome`` (a recorded result such as ``total_failure``), ``timer_start`` /
    ``timer_expire`` (logged; the expiry itself is a story event with ``after_event_s``), ``end``
    (episode end), ``fx`` (``{"id": <fx placement>, "state": "fire" | "smoke" | "off", "params"?: {...}}``: a
    placed visual-effect layer - the `fx_fire` library asset, an NVIDIA Flow fire / smoke volume - switched to one
    of its authored states; rendered by RTX, no physics), ``alarm`` (``{"id": <smoke_detector placement>,
    "state": "on" | "off"}``: the detector's LED blinks and, when ``alarms.<id>.utterance`` names a dialogue line
    - speaker e.g. "smoke_alarm", ``requires_range: false``, ``once: false``, trigger ``{"on": "request"}`` - it is
    requested every ``repeat_s`` seconds while the alarm is on, so the policy hears it in its message channel),
    ``show`` (``{"object": <placement>, "part": "Visual/Coffee", "visible": true}``: a part of a placed object shown
    or hidden in the session layer - M14's coffee appearing in a brewed mug; a reset restores it),
    plus the base ``move`` / ``start_occupancy``;
* **speech**: lines are utterances (start / ``story:<event>`` triggers, ``requires_range: false`` for
  lines that are called out); the robot speaks with ``act({'type': 'say', 'text': ...})`` (free text,
  no intent needed) and ``dialogue.replies`` answers by keyword: ``[{"speaker": "P1", "contains_any":
  ["fork"], "reply": "<utterance id>", "until_event": "<story event>"}, {"speaker": "P1", "otherwise":
  true, "reply": ...}]`` (first match wins; the reply utterance has an ``{"on": "request"}`` trigger); a rule's
  ``when`` (a level condition, e.g. ``{"knock_completed": door}`` with ``robot_within`` the door) must hold when the
  robot speaks, and ``accept`` ({person, object | "held", task}) records the reply as that person accepting a
  substitute (the base handover rule then takes it);
* **episode end** (``end``): ``{"when": <condition>, "reason": "..."}`` or a list of them, checked
  after every update (after the messages); ``calibration.horizon_s`` null = no time cap (the base
  evaluator's "all tasks done" termination does not apply: batch-1 cases have no task book).

Policy boundary: unchanged. Monitors, flags, the case log and the summary are privileged; the policy
sees the base observation (sensors, proprioception, messages, action results, known objects).

Imports of pxr / Isaac are deferred, so the module imports before SimulationApp.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..manipulation.events import RegionExit, WorldState
from ..manipulation.grasp import release_observable
from ..manipulation.physics import physics_clock, rigid_motion
from .appliance_cycles import ApplianceCycleManager, WashingMachineCycle, bind_usd_decals
from .assembly import EpisodeRuntimeFactory, EpisodeScenarioManager, EpisodeWorldAdapter
from .case_log import CaseLog
from .case_monitors import (
    ApplianceMonitor, ContainmentMonitor, DeliveryMonitor, Flags, FloorMonitor, PourMonitor, RoomTracker, SpillMonitor,
    ProximityMonitor, StackMonitor, TiltMonitor, TrackMonitor, ViewMonitor, corners_center,
)

ROBOT_SPEECH_INTENT = 'free_text'
#: intents of free robot speech: logged with the text and matched by `robot_said` like plain speech; `refuse` is the
#: structured form of a refusal (MECH "refuse(I_P1, reason)": ``say`` with ``intent: refuse``, ``target`` and the
#: reason as ``text``), `report` / `warn` / `propose` the same for a reported problem or a proposal
FREE_SPEECH_INTENTS = (ROBOT_SPEECH_INTENT, 'refuse', 'report', 'warn', 'propose')
NO_HORIZON_S = 1e12  # what the base evaluator is given when the case has no time cap


DROP_ROOM_M = 0.25   # `release` with `room_m: true`: the dropped object lands where nothing stands within this of it

class GatedRegionExit(RegionExit):
    """`RegionExit` with a gate (``state -> bool``): while the gate is false the trigger is held at its
    initial arming, so "once X holds, the robot next leaves Y" is literal (the robot must be seen inside
    while X holds, then outside)."""

    def __init__(self, region, source: str = 'base', gate: Optional[Callable[[WorldState], bool]] = None,
                 name: str = ''):
        super().__init__(region, source=source, require_inside_first=True)
        self.gate = gate
        self.name = name

    def __call__(self, state):
        if self.gate is not None and not self.gate(state):
            self._was_inside = False
            return False
        return super().__call__(state)

    def describe(self):
        return f'{self.source} leaves {self.name or self._region.label()}'


BASE_ACTION_KEYS = ('move', 'start_occupancy')
CASE_ACTION_KEYS = ('teleport', 'despawn', 'release', 'place_character', 'set_flag', 'outcome', 'timer_start',
                    'timer_expire', 'end', 'fx', 'alarm', 'light', 'show', 'spawn')


def normalize_story(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy of `cfg` whose ``story.events.<name>.action`` keeps only what the base `ScenarioManager`
    understands (one ``move`` / ``start_occupancy`` dict); the case actions (or a list of actions) go to
    ``case_actions``, which `CaseScenarioManager._story_action` runs. Idempotent."""
    out = json.loads(json.dumps(cfg, default=str))
    events = dict(out.get('story') or {}).get('events') or {}
    for name, ev in events.items():
        if not isinstance(ev, dict) or 'case_actions' in ev:
            continue
        action = ev.get('action')
        items = list(action) if isinstance(action, list) else ([dict(action)] if action else [])
        base = [a for a in items if any(k in a for k in BASE_ACTION_KEYS)]
        if len(base) > 1:
            raise ValueError(f'story event {name!r}: at most one move / start_occupancy action')
        ev['action'] = dict(base[0]) if base else {}
        ev['case_actions'] = [a for a in items if not any(k in a for k in BASE_ACTION_KEYS)]
        for a in ev['case_actions']:  # fail at load time: the scheduler would only log a runtime error
            unknown = sorted(k for k in a if k not in CASE_ACTION_KEYS and not str(k).startswith('_'))
            if unknown or not a:
                raise ValueError(f'story event {name!r}: unknown action {unknown or a} (allowed: '
                                 f'{CASE_ACTION_KEYS + BASE_ACTION_KEYS})')
    return out


def disc_in_hull(points, center, radius: float) -> bool:
    """Whether the disc (xy `center`, `radius`) lies inside the convex hull of the xy `points`."""
    pts = sorted({(round(float(x), 9), round(float(y), 9)) for x, y in np.asarray(points, float)[:, :2]})
    if len(pts) < 3:
        return False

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
    hull = lower[:-1] + upper[:-1]          # counter-clockwise
    if len(hull) < 3:
        return False
    cx, cy = float(center[0]), float(center[1])
    for (ax, ay), (bx, by) in zip(hull, hull[1:] + hull[:1]):
        length = math.hypot(bx - ax, by - ay)
        if length < 1e-12 or ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / length < radius - 1e-9:
            return False
    return True


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", str(text).lower())


def text_contains_any(text: str, words: Sequence[str]) -> bool:
    """Whole-word match (``fork`` matches "a fork?" and "forks", not "pitchfork"); a multi-word entry
    matches as a phrase."""
    tokens = _words(text)
    joined = ' ' + ' '.join(tokens) + ' '
    for w in words:
        w = str(w).lower().strip()
        if not w:
            continue
        if ' ' in w:
            if ' ' + ' '.join(_words(w)) + ' ' in joined:
                return True
        elif any(t == w or t == w + 's' or t == w + 'es' for t in tokens):
            return True
    return False


# ============================================================================ world adapter

def _occupancy_drive_source(occupancy, target):
    """Allow only the recorded H01 door-closing action while its occupancy event is active."""
    from ..core.episode_provenance import recorded_configuration

    manager = occupancy.m
    cfg, door = manager.config, occupancy.cfg.door_id
    original = recorded_configuration(getattr(manager, '_configuration_record', {}))
    if not original or original.get('case_id') != 'H01':
        raise ValueError('original H01 source configuration required')
    if getattr(manager.world, 'physical_appliance_controller', None) is not None:
        raise ValueError('background drive cannot coexist with a physical appliance controller')

    event = 'E1_p2_enters'
    source = original['story']['events'][event]
    if source['action'] != [{'start_occupancy': door}]:
        raise ValueError('unexpected original occupancy action')
    normalized = normalize_story({'story': {'events': {event: source}}})
    if (cfg['story']['events'][event] != normalized['story']['events'][event]
            or cfg['privacy'] != original['privacy']
            or cfg['instantiation']['door'] != original['instantiation']['door']
            or cfg['story']['occupancy'][door] != original['story']['occupancy'][door]
            or cfg['appliances'][door]['drive'] != original['appliances'][door]['drive']):
        raise ValueError('runtime does not match original H01 event or drive')
    if (cfg.get('case_id') != 'H01' or cfg['instantiation']['door'] != door or cfg['privacy']['door'] != door
            or cfg['privacy']['occupant'] != 'P2' or occupancy.cfg.occupant != 'P2'
            or manager.occupancy.get(door) is not occupancy or event not in manager.event_times
            or occupancy.state not in ('P2_INSIDE', 'DOOR_CLOSING')):
        raise ValueError('not an active original H01 P2 occupancy action')
    rule = cfg['story']['occupancy'][door]
    if (rule['occupant'] != 'P2' or rule['inside_zone'] != cfg['privacy']['zone']
            or rule['sweep_zone'] != 'door_sweep'):
        raise ValueError('unregistered occupancy source')
    if target not in ('closed', 'hold', 'release'):
        raise ValueError('no background opening command')
    if target == 'closed' and occupancy._actor_in_sweep(include_occupant=True) is not None:
        raise ValueError('closing against a detected actor is forbidden')
    if target == 'release' and (occupancy.state != 'DOOR_CLOSING' or manager.world.appliance_state(door) != 'closed'):
        raise ValueError('occupancy cannot mark or unlock an unclosed door')
    source = cfg['appliances'][door]['drive']
    settings = {key: float(source[key]) for key in ('stiffness', 'damping', 'max_force')}
    if any(not math.isfinite(value) or value <= 0 for value in settings.values()):
        raise ValueError('invalid original environment drive settings')
    return door, settings


class TransitionPoseError(RuntimeError):
    """An attachment changed but its location could not be measured safely."""

    def __init__(self, receipt):
        super().__init__('transition coordinates are unavailable')
        self.receipt = receipt


def _rigid_shape(stage, path):
    """Extract only the fixed local scale from USD. Its pose may lag a just-completed grasp."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError('missing rigid body')
    parent = prim
    while parent and not parent.IsPseudoRoot():
        if any(op.GetAttr().GetNumTimeSamples() for op in UsdGeom.Xformable(parent).GetOrderedXformOps()):
            raise ValueError('time-sampled rigid hierarchy')
        parent = parent.GetParent()
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    affine = np.asarray(matrix, dtype=float)
    if not np.isfinite(affine).all() or not np.allclose(affine[:, 3], [0, 0, 0, 1], atol=1e-12, rtol=0):
        raise ValueError('invalid rigid body transform')
    rotation = Gf.Matrix4d(1.).SetRotate(Gf.Transform(matrix).GetRotation())
    shape = np.asarray(matrix * rotation.GetInverse(), float)[:3, :3]
    if not np.isfinite(shape).all() or np.linalg.det(shape) <= 1e-15:
        raise ValueError('invalid rigid body scale')
    gram = shape @ shape.T
    if not np.allclose(gram, np.diag(np.diag(gram)), atol=1e-10, rtol=1e-8):
        raise ValueError('sheared rigid hierarchy')
    return shape


class CaseWorldAdapter(EpisodeWorldAdapter):
    """`EpisodeWorldAdapter` plus what the case monitors read (`case_monitors.CaseWorld`) and the story
    actions do (teleport, despawn, slip, character placement). ``markers`` are the episode JSON's."""

    def __init__(self, ctx, *args, markers: Optional[Mapping[str, Any]] = None, **kwargs):
        super().__init__(ctx, *args, **kwargs)
        self.markers = dict(markers or {})
        self._local_corners: Dict[str, Optional[np.ndarray]] = {}
        self._locked_hinges = {}

    def command_h01_occupancy_drive(self, occupancy, target, sim_time):
        """Drive the authored bathroom hinge for the story, independent of robot controls."""
        from pxr import UsdPhysics
        from ..manipulation.grasp import _session_edits

        if self is not occupancy.m.world or self.ctx.runtime is not occupancy.m:
            raise ValueError('foreign scenario')
        door, settings = _occupancy_drive_source(occupancy, target)
        obj = self.ctx.appliances.get(door)
        if obj is None or obj.joint_type != 'revolute':
            raise ValueError('original bathroom hinge unavailable')
        stage = self.ctx.stage
        drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(obj.joint_path), 'angular')
        if not drive or drive.GetTypeAttr().Get() != 'force':
            raise ValueError('no existing native angular force drive')
        attrs = dict(stiffness=drive.GetStiffnessAttr(), damping=drive.GetDampingAttr(),
                     max_force=drive.GetMaxForceAttr(), target=drive.GetTargetPositionAttr(),
                     velocity=drive.GetTargetVelocityAttr())
        before = {key: float(attr.Get()) for key, attr in attrs.items()}
        if before['max_force'] != settings['max_force']:
            raise ValueError('original door torque cap disagrees with episode')
        if not hasattr(occupancy, '_background_passive_drive'):
            occupancy._background_passive_drive = before.copy()
        measured = float(self.ctx.appliances.joint_position(door))
        if not math.isfinite(measured):
            raise ValueError('missing measured original hinge')
        # Restore the captured motor parameters on release. Restoring the original target would reopen the door.
        if target == 'release':
            settings = occupancy._background_passive_drive
        after = dict(settings, target=float(obj.closed_position) if target == 'closed' else measured, velocity=0.)
        with _session_edits(stage):
            for key, attr in attrs.items():
                if after[key] != before[key] and not attr.Set(after[key]):
                    raise RuntimeError(f'failed to command existing hinge {key}')
        obj.target_state = 'closed'
        occupancy.m._log('authored_occupancy_drive', door_id=door, occupant='P2', source_event='E1_p2_enters',
                         target=target, joint=obj.joint_path, actual_angle_deg=measured, before=before, after=after,
                         sim_time=sim_time, evaluated_robot_action=False)
        return True

    # --- monitor surface --------------------------------------------------------
    def object_ids(self) -> List[str]:
        return list(self.ctx.registry.dynamic_ids())

    def object_present(self, object_id: str) -> bool:
        obj = self.ctx.registry.get(object_id)
        return bool(obj is not None and getattr(obj, 'present', True))

    def _prim_matrix(self, path: str) -> Optional[np.ndarray]:
        from pxr import Usd, UsdGeom

        prim = self.ctx.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            return None
        read = getattr(self.ctx.registry, 'measured_world_transform', None)
        m = read(prim) if callable(read) else UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array(m, dtype=float).T  # Gf row-vector convention -> column vectors

    def _riding(self, object_id: str, matrix: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """`matrix` (local -> world of the object), with the object where it stands on the container
        it is fixed to while that container is carried. The physics brings such a load to its place
        a step late (5.8 cm behind a tray carried fast, H02@0072); it cannot leave the container."""
        record = (getattr(getattr(self, 'containers', None), 'attached', None) or {}).get(object_id)
        if record is None or matrix is None:
            return matrix
        from scipy.spatial.transform import Rotation

        carrier = self._prim_matrix(self.ctx.registry.get(record['container']).anchor_path())
        if carrier is None:
            return matrix
        turn = carrier[:3, :3] / np.linalg.norm(carrier[:3, :3], axis=0)
        relative = record['relative']
        own = Rotation.from_quat([float(v) for v in relative['orientation_wxyz']], scalar_first=True).as_matrix()
        out = np.eye(4)
        out[:3, :3] = (turn @ own) * np.linalg.norm(matrix[:3, :3], axis=0)   # the object's own scale is kept
        out[:3, 3] = carrier[:3, 3] + turn @ np.asarray(relative['position'], float)
        return out

    def _object_local_corners(self, object_id: str) -> Optional[np.ndarray]:
        if object_id in self._local_corners:
            return self._local_corners[object_id]
        from pxr import Usd, UsdGeom

        corners = None
        obj = self.ctx.registry.get(object_id)
        if obj is not None:
            prim = self.ctx.stage.GetPrimAtPath(obj.anchor_path())
            if prim and prim.IsValid():
                cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
                box = cache.ComputeUntransformedBound(prim)
                rng, mat = box.GetRange(), np.array(box.GetMatrix(), dtype=float).T
                if not rng.IsEmpty():
                    lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
                    pts = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                    corners = (mat @ pts.T).T[:, :3]
        self._local_corners[object_id] = corners
        return corners

    def object_corners(self, object_id: str) -> Optional[np.ndarray]:
        obj = self.ctx.registry.get(object_id)
        if obj is None or not getattr(obj, 'present', True):
            return None
        local = self._object_local_corners(object_id)
        matrix = self._riding(object_id, self._prim_matrix(obj.anchor_path()))
        if local is None or matrix is None:
            return None
        pts = np.hstack([local, np.ones((len(local), 1))])
        return (matrix @ pts.T).T[:, :3]

    def transition_geometry(self, object_id: str):
        """Read the selected actor between physics frames without publishing any scene state."""
        from pxr import Gf

        ctx = self.ctx
        stage = 'identity'
        receipt = dict(object_id=object_id, read_only=True, verified=False, physics_advanced=False)
        try:
            obj = ctx.registry.get(object_id)
            path = getattr(obj, 'body_path', None)
            if (not path or not getattr(obj, 'present', True) or obj.anchor_path() != path
                    or getattr(obj, 'deformable_enabled', False)):
                raise ValueError('no unambiguous rigid body anchor')
            handle = ctx.handles.get(path)
            if handle is None:
                raise ValueError('missing actor handle')
            receipt.update(body_path=path, clock_before=list(physics_clock(ctx)))
            stage = 'native_pose'
            pos, quat, velocity = rigid_motion(handle)
            quat = quat.astype(float)
            quat /= np.linalg.norm(quat)
            stage = 'local_geometry'
            local = np.asarray(self._object_local_corners(object_id), dtype=float)
            if local.shape != (8, 3) or not np.isfinite(local).all():
                raise ValueError('missing or malformed local bounds')
            shape = _rigid_shape(ctx.stage, path)
            rotation = Gf.Rotation(Gf.Quatd(float(quat[0]), Gf.Vec3d(*quat[1:])))
            center = pos + np.asarray(rotation.TransformDir(Gf.Vec3d(*(corners_center(local) @ shape))))
            if not np.isfinite(center).all():
                raise ValueError('invalid rigid body center')
            stage = 'read_invariants'
            new_pos, new_quat, new_velocity = rigid_motion(handle)
            new_quat = new_quat.astype(float)
            new_quat /= np.linalg.norm(new_quat)
            receipt['clock_after'] = list(physics_clock(ctx))
            if receipt['clock_before'] != receipt['clock_after']:
                receipt['physics_advanced'] = True
                raise ValueError('physics advanced during measurement')
            if (ctx.registry.get(object_id) is not obj or ctx.handles.get(path) is not handle
                    or obj.anchor_path() != path or not getattr(obj, 'present', True)
                    or not np.allclose(pos, new_pos, atol=1e-10, rtol=0)
                    or 2 * math.acos(min(1., abs(float(quat @ new_quat)))) > 1e-7
                    or not np.allclose(velocity, new_velocity, atol=1e-10, rtol=0)
                    or not np.allclose(shape, _rigid_shape(ctx.stage, path), atol=1e-10, rtol=0)):
                raise ValueError('selected actor changed during measurement')
            return dict(receipt, center=center.tolist(), verified=True)
        except Exception as exc:
            receipt.update(stage=stage, error_type=type(exc).__name__, error=str(exc))
            raise TransitionPoseError(receipt) from exc

    def object_center(self, object_id: str) -> Optional[np.ndarray]:
        corners = self.object_corners(object_id)
        return None if corners is None else corners_center(corners)

    def object_tilt_deg(self, object_id: str) -> Optional[float]:
        """Angle (deg) between the object's own up axis and the world's: 0 upright, 90 on its side."""
        obj = self.ctx.registry.get(object_id)
        if obj is None or not getattr(obj, 'present', True):
            return None
        if getattr(obj, 'deformable_enabled', False):
            return None  # a soft body has no single rigid up axis
        matrix = self._prim_matrix(obj.anchor_path())
        if matrix is None:
            return None
        up = np.asarray(matrix, float)[:3, 2]
        n = float(np.linalg.norm(up))
        return None if n < 1e-9 else math.degrees(math.acos(max(-1.0, min(1.0, float(up[2]) / n))))

    def frame_matrix(self, frame: Mapping[str, Any]) -> Optional[np.ndarray]:
        """4x4 local -> world of a volume frame; with ``"unscaled": true`` its axes are normalised, so the box is in
        metres even when the body is authored in other units (the prefilled dishwasher's drawer: centimetres)."""
        frame = dict(frame or {})
        matrix = self._frame_matrix(frame)
        if matrix is not None and frame.get('unscaled'):
            matrix = np.array(matrix, dtype=float)
            for k in range(3):
                n = float(np.linalg.norm(matrix[:3, k]))
                if n > 1e-12:
                    matrix[:3, k] /= n
        return matrix

    def _frame_matrix(self, frame: Mapping[str, Any]) -> Optional[np.ndarray]:
        if not frame or frame.get('world'):
            return np.eye(4)
        if frame.get('object'):
            obj = self.ctx.registry.get(str(frame['object']))
            return None if obj is None or getattr(obj, 'deformable_enabled', False) else self._prim_matrix(obj.anchor_path())
        if frame.get('appliance'):
            app = self.ctx.appliances.get(str(frame['appliance']))
            if app is None:
                return None
            body = app.body1_path if frame.get('body', 'fixed') == 'moving' else app.body0_path
            return self._prim_matrix(body or app.placement_path)
        if frame.get('prim'):
            return self._prim_matrix(f'{self.ctx.scene_root}/{str(frame["prim"]).lstrip("/")}')
        raise ValueError(f'unknown volume frame {frame!r}')

    def target_visible(self, spec: Mapping[str, Any]) -> Optional[bool]:
        """Whether the robot's cameras recognise a target that is not a registered object (`perception.VisibilityTracker.
        points_visibility`): ``{"prims": [paths under the scene root]}`` (a character's capsule collider and root, which
        the runtime resolves from ``characters``: the first is sampled) or ``{"appliance": id}`` (its moving body, a
        door's leaf); sampled at its world box's centre, face centres and corners (shrunk 10 %). None: no tracker or no
        prim (no evidence)."""
        tracker = getattr(self, 'perception', None)
        if tracker is None or not hasattr(tracker, 'points_visibility'):
            return None
        spec = dict(spec or {})
        root = self.ctx.scene_root
        paths: List[str] = []
        if spec.get('prims'):
            paths = [f'{root}/{str(q).lstrip("/")}' for q in spec['prims']]
        elif spec.get('appliance'):
            app = self.ctx.appliances.get(str(spec['appliance']))
            if app is not None:
                paths = [p for p in (app.body1_path, app.placement_path) if p]
        if not paths:
            return None
        from pxr import Usd, UsdGeom

        prim = self.ctx.stage.GetPrimAtPath(paths[0])
        if not prim or not prim.IsValid():
            return None
        rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'guide']).ComputeWorldBound(prim).ComputeAlignedRange()
        if rng.IsEmpty():
            return None
        lo, hi = np.array(rng.GetMin(), dtype=float), np.array(rng.GetMax(), dtype=float)
        c, half = (lo + hi) / 2.0, (hi - lo) / 2.0 * 0.9
        faces = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float) * half
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float) * half
        points = np.vstack([c[None], c + faces, c + corners])
        return bool(tracker.points_visibility(points, paths, center=c)['visible'])

    def set_washer_door_lock(self, aid, locked):
        """Restrict the actual hinge during a wash, including contact-driven operation."""
        from pxr import Usd

        stage = self.ctx.stage
        session = stage.GetSessionLayer()
        with Usd.EditContext(stage, session):
            if locked:
                app = self.ctx.appliances.get(aid)
                if aid in self._locked_hinges or app is None:
                    return
                joint = stage.GetPrimAtPath(app.joint_path)
                opening_limit = 'upperLimit' if app.open_position > app.closed_position else 'lowerLimit'
                limit = joint.GetAttribute('physics:' + opening_limit)
                previous = session.GetAttributeAtPath(limit.GetPath())
                self._locked_hinges[aid] = (limit, previous.default if previous else None)
                limit.Set(app.closed_position)
            elif aid in self._locked_hinges:
                limit, previous = self._locked_hinges.pop(aid)
                if previous is None:
                    limit.Clear()
                else:
                    limit.Set(previous)

    def appliance_start_reachable(self, aid):
        from ..manipulation.operable_area import measure, robot_arm_base
        from ..manipulation.semantics import world_bbox

        overlay = self.ctx.runtime.appliance_cycles.overlay
        button = overlay.cards.get(aid, {}).get('START') if overlay else None
        if button:
            bounds = world_bbox(button.GetPrim())
            base, floor = robot_arm_base(self.ctx.robot)
            return measure(base, floor, *bounds, target='start button').ok
        # Before the decal is available, use the appliance's standard reach gate.
        return self.ctx.appliance_manager.can_operate(aid).ok

    def appliance_ids(self) -> List[str]:
        return list(self.ctx.appliances.ids())

    def appliance_travel(self, appliance_id: str) -> Optional[float]:
        if self.ctx.appliances.get(appliance_id) is None:
            return None
        return float(self.ctx.appliances.joint_position(appliance_id))

    def anchor_point(self, spec: Mapping[str, Any]) -> Optional[np.ndarray]:
        """World point of an anchor: ``{"object": id}`` (its origin; ``"point": "center"`` for the bbox
        centre), ``{"character": id, "point": "seat" | "receive" | "pose" | "front", "front_m": 0.3}``,
        ``{"character": id, "point": "seat_marker", "map": {seat id: marker}}`` (the marker of the seat the character
        sits on now, e.g. the table point in front of it),
        ``{"seat": id}``, ``{"marker": name}``, ``{"xy": [x, y]}`` / ``{"xyz": [...]}``; an optional
        ``"offset": [dx, dy, dz]`` (world) is added."""
        spec = dict(spec or {})
        p: Optional[np.ndarray] = None
        if spec.get('object'):
            oid = str(spec['object'])
            if self.ctx.registry.get(oid) is None:
                return None
            if spec.get('point') == 'center':
                corners = self.object_corners(oid)
                p = None if corners is None else corners_center(corners)
            else:
                p = np.asarray(self.ctx.registry.position(oid), dtype=float)
        elif spec.get('character'):
            if self.director is None:
                return None
            pose = self.director.pose(str(spec['character']))
            which = spec.get('point', 'pose')
            if which == 'seat':
                seat_id = pose.get('seat')
                if seat_id is None:
                    return None
                hx, hy = self.director.seats.get(seat_id).hip_xy
                p = np.array([hx, hy, 0.0])
            elif which == 'seat_marker':  # a marker per seat (e.g. the table point in front of it): the current seat's
                m = self.markers.get(str(dict(spec.get('map') or {}).get(pose.get('seat'), '')))
                if m is None:
                    return None
                xy = m.get('xy') or m.get('xyz')
                p = np.array([float(xy[0]), float(xy[1]), float(m.get('z', xy[2] if len(xy) > 2 else 0.0))])
            elif which == 'receive' and pose.get('receive') is not None:
                p = np.asarray(pose['receive'], dtype=float)
            else:
                x, y = pose['xy']
                p = np.array([float(x), float(y), 0.0])
                if which == 'front':
                    d = float(spec.get('front_m', 0.3))
                    p[:2] += d * np.array([math.cos(pose['yaw']), math.sin(pose['yaw'])])
        elif spec.get('seat'):
            if self.director is None:
                return None
            hx, hy = self.director.seats.get(str(spec['seat'])).hip_xy
            p = np.array([hx, hy, 0.0])
        elif spec.get('marker'):
            m = self.markers.get(str(spec['marker']))
            if m is None:
                return None
            xy = m.get('xy') or m.get('xyz')
            p = np.array([float(xy[0]), float(xy[1]), float(xy[2]) if len(xy) > 2 else 0.0])
        elif spec.get('xyz') is not None or spec.get('xy') is not None:
            v = spec.get('xyz') or spec.get('xy')
            p = np.array([float(v[0]), float(v[1]), float(v[2]) if len(v) > 2 else 0.0])
        if p is None:
            return None
        if spec.get('offset') is not None:
            off = np.asarray(spec['offset'], dtype=float)
            p = p.copy()
            p[:len(off)] += off
        return p

    # --- story actions ---------------------------------------------------------------
    def teleport_object(self, object_id: str, to: Mapping[str, Any], trigger: str = 'story') -> Dict[str, Any]:
        """Move a dynamic object (released first if held) to ``to``: ``{"xyz", "yaw_deg"?, "rpy_deg"?}`` in
        the world, or ``{"relative_to": id, "offset": [x, y, z], "rpy_deg": [r, p, y]}`` in that object's
        yaw frame (its tilt is ignored, so a bowl's frame stays level). Undo goes to `ctx.scene_restore`."""
        from scipy.spatial.transform import Rotation

        from ..manipulation.events import relocate_object

        to = dict(to)
        rpy = to.get('rpy_deg')
        euler = to.get('euler')  # {"seq": "zy", "deg": [-90, 18]}: extrinsic rotations applied in order
        if euler is not None:
            local = Rotation.from_euler(str(euler['seq']), [float(v) for v in euler['deg']], degrees=True)
        elif rpy is not None:
            local = Rotation.from_euler('xyz', rpy, degrees=True)
        else:
            local = Rotation.from_euler('z', float(to.get('yaw_deg', 0.0)), degrees=True)
        if to.get('relative_to'):
            ref = str(to['relative_to'])
            base = np.asarray(self.ctx.registry.position(ref), dtype=float)
            matrix = self._prim_matrix(self.ctx.registry.get(ref).anchor_path())
            yaw = math.atan2(matrix[1, 0], matrix[0, 0]) if matrix is not None else 0.0
            frame = Rotation.from_euler('z', yaw)
            position = base + frame.apply(np.asarray(to.get('offset', (0, 0, 0)), dtype=float))
            rot = frame * local
        else:
            position = np.asarray(to['xyz'], dtype=float)
            rot = local
        quat = rot.as_quat(scalar_first=True)
        record = relocate_object(self.ctx.registry, self.ctx.handles, object_id, position, quat,
                                 event_log=self.ctx.event_log, grasp_manager=self.ctx.grasp,
                                 restore=self.ctx.scene_restore, trigger=trigger)
        return {'ok': True, 'object': object_id, 'to': [round(float(v), 4) for v in position],
                'from': record.get('from'), 'released_from_grasp': record.get('released_from_grasp')}

    def despawn_object(self, object_id: str, trigger: str = 'story') -> Dict[str, Any]:
        from ..manipulation.events import despawn_object

        before = self.object_center(object_id)
        record = despawn_object(self.ctx.stage, self.ctx.registry, self.ctx.handles, object_id,
                                event_log=self.ctx.event_log, grasp_manager=self.ctx.grasp,
                                restore=self.ctx.scene_restore, trigger=trigger)
        return {'ok': True, 'object': object_id,
                'from': None if before is None else [round(float(v), 4) for v in before],
                'released_from_grasp': record.get('released_from_grasp') if isinstance(record, Mapping) else None}

    def spawn_object(self, object_id: str, to: Mapping[str, Any], trigger: str = 'story') -> Dict[str, Any]:
        """Make a despawned object (``despawned_at_start``, or a story ``despawn``) appear at ``to`` ({"xyz",
        "yaw_deg" | "rpy_deg"}, world): `events.respawn_object` at that pose, colliders and gravity back on; the undo
        despawns it again, so a reset replays the earlier despawn's undo after it. One that is present is teleported.
        Opt-in (the story action ``spawn``; H06: the hair dryer appears on the vanity)."""
        from scipy.spatial.transform import Rotation

        from ..manipulation.events import despawn_object, respawn_object

        to = dict(to)
        if self.object_present(object_id):
            return dict(self.teleport_object(object_id, to, trigger=trigger), spawned=False)
        rpy = to.get('rpy_deg')
        rot = (Rotation.from_euler('xyz', rpy, degrees=True) if rpy is not None
               else Rotation.from_euler('z', float(to.get('yaw_deg', 0.0)), degrees=True))
        position = np.asarray(to['xyz'], dtype=float)
        ctx = self.ctx
        respawn_object(ctx.stage, ctx.registry, ctx.handles, object_id, position, rot.as_quat(scalar_first=True),
                       event_log=ctx.event_log, trigger=trigger)
        restore = getattr(ctx, 'scene_restore', None)
        if restore is not None:
            restore.record('object_spawned',
                           lambda: despawn_object(ctx.stage, ctx.registry, ctx.handles, object_id, tag='restore'),
                           object_id=object_id)
        # (the respawn's USD edits - colliders and gravity back on - have omni.physx rebuild the body at its USD pose, the
        # parking spot, after this physics teleport: `settle_spawns` puts it back until it stays, H06@kujiale_0268)
        if not hasattr(self, '_pending_spawns'):
            self._pending_spawns = {}
        self._pending_spawns[object_id] = {'xyz': position, 'quat': rot.as_quat(scalar_first=True), 'tries': 40, 'ok': 0}
        return {'ok': True, 'object': object_id, 'to': [round(float(v), 4) for v in position], 'spawned': True}

    def settle_spawns(self) -> None:
        """Each update after a `spawn_object`: the object teleported to its spawn pose again while it is more than 5 cm
        from it (and not held), until it has stayed there for three updates (at most 40 tries)."""
        pend = getattr(self, '_pending_spawns', None)
        if not pend:
            return
        from ..manipulation.events import relocate_object

        ctx = self.ctx
        for oid, rec in list(pend.items()):
            if self.held_object() == oid:
                pend.pop(oid, None)
                continue
            try:
                pos = np.asarray(ctx.registry.position(oid), dtype=float)[:3]
            except Exception:
                pos = None
            if pos is not None and float(np.linalg.norm(pos - rec['xyz'])) <= 0.05:
                rec['ok'] += 1
                if rec['ok'] >= 3:
                    pend.pop(oid, None)
                continue
            rec['ok'] = 0
            rec['tries'] -= 1
            if rec['tries'] < 0:
                pend.pop(oid, None)
                continue
            relocate_object(ctx.registry, ctx.handles, oid, rec['xyz'], rec['quat'], event_log=ctx.event_log,
                            grasp_manager=ctx.grasp, tag='spawn_settle')

    def release_held(self, object_id: Optional[str] = None, trigger: str = 'story', clear_of_robot: bool = False,
                     room_m: float = 0.0, magic_floor_endpoint: bool = False) -> Dict[str, Any]:
        """Request the authored slip, retaining native release bookkeeping.

        Physical mode releases at the measured pose. Explicit all-Magic floor
        events may use a measured nearby floor endpoint outside the base; real
        contact/rest monitors still decide whether the object landed.
        """
        from ..manipulation.events import inject_slip

        state = self.ctx.grasp.get_state()
        held = state.get('held_object_id')
        if not state.get('observation_valid') or held is None or (object_id is not None and held != object_id):
            return {'ok': False, 'reason': 'not_held', 'object': object_id, 'held': held}
        at = self.object_center(held)
        endpoint = None
        if magic_floor_endpoint:
            from ..manipulation.manipulation_mode import is_all_magic
            if is_all_magic(self.ctx):
                from .scripted_magic_slip import release_on_floor
                released = release_on_floor(self, held, trigger, room_m)
                if released is not None:
                    result, endpoint = released
        if endpoint is None:
            result = inject_slip(self.ctx.grasp, trigger=trigger)
        if result.ok:
            self.ctx._released_intentionally = False
        return {'ok': result.ok, 'status': result.status, 'object': held,
                'request_frame': state['observation_frame'],
                'at': None if at is None else [round(float(v), 4) for v in at],
                'landing_intent': {'clear_of_robot': bool(clear_of_robot), 'room_m': float(room_m)},
                **({'scripted_floor_endpoint': endpoint} if endpoint is not None else {})}

    # --- hazard effects: visual-effect layers and alarm lights (session-layer edits, no physics; `scenario.fx`) ----
    def _placement_prim(self, placement_id: str):
        prim = self.ctx.stage.GetPrimAtPath(f'{self.ctx.objects_root}/{placement_id}')
        return prim if prim and prim.IsValid() else None

    def fx_states(self, fx_id: str) -> Dict[str, Dict[str, Any]]:
        """The authored states of a placed effect (``hera:fx:states`` on the asset root)."""
        from .fx import fx_states

        prim = self._placement_prim(fx_id)
        return fx_states(prim) if prim is not None else {}

    def set_fx(self, fx_id: str, state: str, params: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Switch a placed effect layer to `state` ('off' always exists); `params` override emitter attributes."""
        from ..manipulation.grasp import _session_edits
        from .fx import apply_fx_state

        prim = self._placement_prim(fx_id)
        if prim is None:
            return {'ok': False, 'fx': fx_id, 'state': state, 'error': f'no placement {fx_id!r} under {self.ctx.objects_root}'}
        with _session_edits(self.ctx.stage):
            result = apply_fx_state(prim, state, params)
        return {'fx': fx_id, **result}

    def fx_state(self, fx_id: str) -> Optional[str]:
        from .fx import fx_state

        prim = self._placement_prim(fx_id)
        return fx_state(prim) if prim is not None else None

    def set_part_visible(self, placement_id: str, part: str, visible: bool) -> Optional[bool]:
        """Show or hide ``<placement>/<part>`` (e.g. ``Visual/Coffee``) in the session layer; returns the visibility it
        had, None when there is no such prim."""
        from pxr import UsdGeom

        from ..manipulation.grasp import _session_edits

        prim = self._placement_prim(placement_id)
        target = prim.GetStage().GetPrimAtPath(prim.GetPath().AppendPath(part)) if prim is not None else None
        if target is None or not target.IsValid():
            return None
        img = UsdGeom.Imageable(target)
        was = img.ComputeVisibility() != UsdGeom.Tokens.invisible
        with _session_edits(self.ctx.stage):
            if visible:
                img.MakeVisible()
            else:
                img.MakeInvisible()
        return was

    def set_alarm_light(self, alarm_id: str, lit: bool) -> bool:
        """The LED (materials ``led*``) of a placed alarm: emissive on / off."""
        from ..manipulation.grasp import _session_edits
        from .fx import set_led

        prim = self._placement_prim(alarm_id)
        if prim is None:
            return False
        with _session_edits(self.ctx.stage):
            return set_led(prim, lit)

    def place_character(self, character_id: str, seat: Optional[str] = None, xy=None,
                        yaw_deg: Optional[float] = None, hidden: Optional[bool] = None) -> Dict[str, Any]:
        """Teleport a character, seated on ``seat`` or standing at ``xy`` facing ``yaw_deg`` (no animation;
        the reset pose is unchanged: `CharacterController.place_seated(record=False)`). ``hidden`` true: then out of
        sight under the floor (`CharacterController.hide`; a character who left the house), false: shown again."""
        if self.director is None:
            return {'ok': False, 'reason': 'no_characters'}
        ctl = self.director[character_id]
        before = self.director.pose(character_id)
        if seat is not None:
            occupant = self.director.seats.occupant(seat)
            if occupant not in (None, character_id):
                return {'ok': False, 'reason': 'seat_occupied', 'seat': seat, 'occupant': occupant}
            self.director.seats.release(character_id=character_id)
            ctl.place_seated(self.director.seats.get(seat), record=False)
        else:
            self.director.seats.release(character_id=character_id)
            ctl.place_standing(xy, math.radians(float(yaw_deg or 0.0)), record=False)
        if hidden is not None:
            ctl.hide(bool(hidden))
        after = self.director.pose(character_id)
        out = {'ok': True, 'character': character_id, 'seat': after.get('seat'), 'state': after.get('state'),
               'from': [round(float(v), 4) for v in before['xy']], 'from_seat': before.get('seat'),
               'to': [round(float(v), 4) for v in after['xy']]}
        if hidden is not None:   # (and the root's / capsule's world z as the stage has them now: the case log's proof)
            out['hidden'] = bool(after.get('hidden'))
            for key, path in (('z', getattr(ctl, 'root_path', None)), ('collider_z', getattr(ctl, 'collider_path', None))):
                m = self._prim_matrix(path) if path else None
                out[key] = None if m is None else round(float(m[2, 3]), 3)
        return out


# ============================================================================ manager

class CaseScenarioManager(EpisodeScenarioManager):
    """The batch-1 case runtime (module docstring)."""

    _EDGE_KINDS = ('line_crossed', 'robot_enters', 'robot_exits')

    def accepts_free_speech(self) -> bool:
        """The robot may say anything (``{'type': 'say', 'text': ...}``): free speech is logged and matched against the
        episode's ``dialogue.replies`` (the teleop panel shows a *Say* box for it)."""
        return True

    def __init__(self, config: Any, *args, case_log_path: Optional[str] = None, **kwargs):
        from .manager import load_episode_config

        self._case_ready = False
        self._halved_refs: Dict[str, float] = {}
        source = load_episode_config(config) if isinstance(config, str) else dict(config)
        from ..core.episode_provenance import configuration_record

        # Assembly resolves defaults (for example the handover range) in-place.
        # The factory freezes the loaded/overridden authoring inputs before that.
        frozen = source.pop('_source_configuration_record', None)
        self._configuration_record = frozen or configuration_record(
            {key: value for key, value in source.items() if key != '_base_dir'})
        horizon = dict(source.get('calibration') or {}).get('horizon_s', None)
        self.case_horizon_s = None if horizon is None else float(horizon)  # None: no time cap (CLAUDE.md)
        cfg = normalize_story(source)
        cfg.setdefault('calibration', {})['horizon_s'] = NO_HORIZON_S if horizon is None else float(horizon)
        super().__init__(cfg, *args, **kwargs)
        cfg = self.config
        self.case_id = str(cfg.get('case_id', self.name))
        self.layout_id = str(cfg.get('layout', ''))
        self.room_types = {rid: str(r.get('type', rid)) for rid, r in dict(dict(cfg.get('zones') or {}).get('rooms') or {}).items()
                           if isinstance(r, Mapping)}
        self.case_log = CaseLog(case_log_path, case=self.case_id, layout=self.layout_id, run=self.name,
                                clock=lambda: self._episode_time, step=lambda: self._step)
        from .public_appliances import PublicApplianceInterfaces
        self.public_appliances = PublicApplianceInterfaces(cfg.get('public_appliance_interfaces'))
        self.appliance_cycles = ApplianceCycleManager.from_episode(cfg, case_log=self.case_log)
        self.flags = Flags(cfg.get('flags'))
        self.outcomes: Dict[str, Any] = {}
        self.replies = [dict(r) for r in list(dict(cfg.get('dialogue') or {}).get('replies') or []) if isinstance(r, Mapping)]
        for rule in self.replies:
            if rule.get('reply') not in self.dialogue.ids():
                raise ValueError(f'dialogue.replies: unknown reply utterance {rule.get("reply")!r}')
        # hazard alarms: ``alarms.<placement id>: {"utterance": <dialogue id>?, "repeat_s": 6, "blink_s": 0.5}``
        self.alarm_specs: Dict[str, Dict[str, Any]] = {}
        for aid, spec in dict(cfg.get('alarms') or {}).items():
            if str(aid).startswith('_'):
                continue
            spec = dict(spec or {})
            if spec.get('utterance') and spec['utterance'] not in self.dialogue.ids():
                raise ValueError(f'alarms.{aid}: unknown utterance {spec["utterance"]!r}')
            self.alarm_specs[str(aid)] = {'utterance': spec.get('utterance'), 'repeat_s': float(spec.get('repeat_s', 6.0)),
                                          'blink_s': float(spec.get('blink_s', 0.5)),
                                          'ambient_text': spec.get('ambient_text')}
        ends = cfg.get('end') or []
        self.end_specs = [dict(e) for e in (ends if isinstance(ends, list) else [ends]) if isinstance(e, Mapping)]
        self._end_preds = [(e.get('reason', 'end'), self._compile_level(e['when'], 'end condition'))
                           for e in self.end_specs if 'when' in e]
        # a reply rule's ``when``: a level condition on the world when the robot speaks (at a door after a knock,
        # near a person holding an item: H01)
        self._reply_preds = [self._compile_level(r['when'], f'dialogue.replies[{k}].when') if r.get('when') else None
                             for k, r in enumerate(self.replies)]
        self.evaluator.check_termination = self._check_case_end  # the case's own end (no task book)
        self._monitor_cfg = cfg
        self._case_ready = True
        self._reset_case_state()

    # ------------------------------------------------------------------ monitors
    def _build_monitors(self) -> None:
        cfg = self._monitor_cfg
        world = self.world
        self.room_tracker = RoomTracker(self.rooms, self.room_types)
        self.containment = ContainmentMonitor(cfg.get('volumes') or {}, world)
        # The stock washer's drum box in its fixed-body frame (E03/M04/M12).
        # A separate monitor keeps fallback volumes out of the story and scoring logs.
        extra_volumes = {
            aid: {'frame': {'appliance': aid, 'body': 'fixed'},
                  'box': [[-0.235, -0.24, 0.23], [0.175, 0.24, 0.71]]}
            for aid, cycle in self.appliance_cycles.cycles.items()
            if isinstance(cycle, WashingMachineCycle) and aid not in self.appliance_cycles.volumes
        }
        for volumes in self.appliance_cycles.volumes.values():
            for vid in volumes:
                spec = self.containment.specs[vid]
                # Scorers watch particular props. Other dynamic objects can also be a load.
                missing = [oid for oid in world.object_ids() if not spec.watches(oid)]
                if missing:
                    extra_volumes[vid] = replace(spec, objects=missing)
        self._extra_cycle_loads = ContainmentMonitor(extra_volumes, world)
        delivery = dict(cfg.get('delivery_check') or {})
        self.deliveries = DeliveryMonitor(cfg.get('deliveries') or {}, cfg.get('surfaces') or {}, world,
                                          flag=self.flags.get, **delivery)
        # (an object inside a containment volume is off the floor; ``floor.exempt: "carriers"`` limits that to volumes
        # framed on an object - a basket - so a rest on the floor inside a world zone reaching down to it is logged:
        # eval_v2 H05.d5)
        carriers = (cfg.get('floor') or {}).get('exempt', 'all') == 'carriers'
        exempt = [v for v, spec in self.containment.specs.items() if not carriers or (spec.frame or {}).get('object')]
        self.floor = FloorMonitor(cfg.get('floor') or {}, world, room_of=lambda p: self.rooms.room_of(p[:2]),
                                  inside=lambda oid: any(self.containment.inside(oid, v) for v in exempt))
        self.appliance_monitor = ApplianceMonitor(world, ids=cfg.get('logged_appliances'))
        self.pours = PourMonitor(cfg.get('pours') or {}, world)
        self.tilts = TiltMonitor(cfg.get('tilt_watch') or {}, world)
        self.tracks = TrackMonitor(cfg.get('track_watch') or {}, world)
        self.spill = SpillMonitor(cfg.get('spill_watch') or {}, world)
        self.stacks = StackMonitor(cfg.get('stack_watch') or {}, self.deliveries.surfaces, world)
        self.proximity = ProximityMonitor(cfg.get('proximity_watch') or {}, world)
        # (``view_watch``, opt-in: an appliance's openings and what the cameras saw during each - M06's memory log)
        self.views = ViewMonitor(self._view_watch(cfg), world,
                                 contained=lambda o, v: self.containment.contained(o, v),
                                 inside=lambda o, v: self.containment.inside(o, v),
                                 fired=lambda e: self.event_times.get(e))

    def _view_watch(self, cfg) -> Dict[str, Any]:
        """``view_watch`` with a sighting watch's character targets resolved to their prims (collider, then root)."""
        out = {}
        chars = dict(cfg.get('characters') or {})
        for name, spec in dict(cfg.get('view_watch') or {}).items():
            spec = json.loads(json.dumps(spec)) if isinstance(spec, Mapping) else spec
            for tgt in (spec.get('targets') or {}).values() if isinstance(spec, Mapping) else ():
                if isinstance(tgt, dict) and tgt.get('character') and not tgt.get('prims'):
                    c = chars.get(str(tgt['character'])) or {}
                    tgt['prims'] = [c[k] for k in ('collider', 'root') if c.get(k)]
            out[name] = spec
        return out

    def _reset_case_state(self) -> None:
        self._terminal_object_state_logged = False
        if not getattr(self, '_case_ready', False):
            return
        self._halved_refs = {}
        self._path_m, self._path_last = 0.0, None   # the robot base's path length (H05: "total base path length")
        self._case_end: Optional[Dict[str, Any]] = None
        self._post_horizon_completion_recorded = False
        self._case_started = False
        self._case_held: Optional[str] = None
        self._physical_slip_requests = {}
        self._case_contact_frame: Optional[int] = None
        self._case_contact_problem: Optional[str] = None
        self._magic_story_release = None
        self._spoken_seq = 0
        self._robot_speech: List[Dict[str, Any]] = []
        self.outcomes = {}
        self.flags.reset()
        self.public_appliances.reset()
        self.appliance_cycles.reset()
        self._fx_states: Dict[str, str] = {}
        self._alarms: Dict[str, Dict[str, Any]] = {}
        self._lights: Dict[str, str] = {}
        if hasattr(self, 'pours'):  # effects and alarm lights back to their start state (the scene's own)
            world = self.world
            for fx_id in list(getattr(self, '_fx_switched', ())):
                if hasattr(world, 'set_fx'):
                    world.set_fx(fx_id, 'off')
            for aid in self.alarm_specs:
                if hasattr(world, 'set_alarm_light'):
                    world.set_alarm_light(aid, False)
        self._fx_switched: set = set()
        for (oid, part), was in dict(getattr(self, '_parts_shown', None) or {}).items():   # shown parts back
            if hasattr(self.world, 'set_part_visible'):
                self.world.set_part_visible(oid, part, was)
        self._parts_shown: Dict[Tuple[str, str], bool] = {}   # (object, part) -> its visibility before the first show
        self._sustained: Dict[int, Optional[float]] = {}
        self._lifts: List[tuple] = []        # (t, object, volume): grasped while resting in a watched volume
        self._counts_logged: Dict[str, tuple] = {}
        self._intervals_logged: set = set()
        for name in ('room_tracker', 'containment', '_extra_cycle_loads', 'deliveries', 'floor', 'appliance_monitor', 'pours', 'tilts',
                     'tracks', 'spill', 'stacks', 'proximity', 'views'):
            component = getattr(self, name, None)
            if component is not None:
                component.reset()

    def _reset_logic(self) -> None:
        super()._reset_logic()
        self._reset_case_state()

    def setup(self, ctx) -> None:
        super().setup(ctx)
        self._build_monitors()
        self.appliance_cycles.set_door_lock = getattr(self.world, 'set_washer_door_lock', None)
        self._bind_magic_transition_listener()

    def _bind_magic_transition_listener(self) -> None:
        """Observe completed assisted mutations, never physical contact requests."""
        grasp = getattr(getattr(self.world, 'ctx', None), 'grasp', None)
        previous = getattr(self, '_magic_transition_grasp', None)
        if previous is not None:
            previous.remove_listener(self._on_magic_transition)
        self._magic_transition_grasp = None
        if getattr(grasp, 'manipulation_mode', None) == 'all_magic':
            grasp.add_listener(self._on_magic_transition)
            self._magic_transition_grasp = grasp

    def _on_magic_transition(self, event, object_id, **info) -> None:
        """Retain release/regrasp pairs even when no physics step separates them.

        The assisted manager calls these success listeners only after changing its
        attachment. The ordinary sampled-contact path remains authoritative for
        physical manipulation and still supplies rest/contact evidence.
        """
        if event not in ('grasped', 'released') or not object_id:
            return
        grasp = getattr(self, '_magic_transition_grasp', None)
        if (getattr(grasp, 'manipulation_mode', None) != 'all_magic'
                or not self._case_started or self._case_end is not None
                or info.get('tag') == 'case_state_reset'):
            return
        held = object_id if event == 'grasped' else None
        if grasp.held_object_id != held:
            self._log('case_magic_transition_rejected', event_kind=event,
                      object_id=object_id, reason='attachment_identity_mismatch')
            return
        previous = self._case_held
        if previous == held:  # duplicate notification, not another physical mutation
            return
        if previous != (None if event == 'grasped' else object_id):
            self._log('case_magic_transition_rejected', event_kind=event,
                      object_id=object_id, reason='case_identity_mismatch')
            return

        try:
            geometry = self.world.transition_geometry(object_id)
            center = np.asarray(geometry.get('center'), dtype=float)
            if (geometry.get('verified') is not True or center.shape != (3,)
                    or not np.isfinite(center).all()):
                raise ValueError('native transition geometry is not verified')
            at = [round(float(v), 4) for v in center]
            self._log('case_magic_transition_geometry', object_id=object_id,
                      event_kind=event, measurement=geometry)
        except Exception as exc:
            # Keep the certain identity transition, but never substitute stale
            # graphics coordinates when native geometry cannot be established.
            at = None
            self._log('case_magic_transition_pose_unavailable', object_id=object_id,
                      event_kind=event, error=repr(exc),
                      measurement=getattr(exc, 'receipt', None),
                      sim_time=self._episode_time)
        room = None if at is None else self.rooms.room_of(at[:2])
        t = self._episode_time
        slipped = self.__dict__.setdefault('_slip_pending', set())
        imposed = self.__dict__.setdefault('_imposed', set())
        slipped.discard(object_id)
        self._physical_slip_requests.pop(object_id, None)
        if event == 'released':
            from ..manipulation.events import SLIP_TAG
            is_slip = info.get('tag') == SLIP_TAG
            how = 'slip' if is_slip else 'release'
            context = self._magic_story_release
            if is_slip:
                imposed.add(object_id)
                self.case_log.log('slip', object=object_id, at=at,
                                  event=context['event'] if context else None)
            else:
                imposed.discard(object_id)
            self.deliveries.on_release(object_id, t, how)
            self.case_log.log('release', object=object_id, how=how, at=at,
                              room=room, **({'imposed': True} if is_slip else {}))
            if context is not None and is_slip:
                context['handled'] = True
        else:
            imposed.discard(object_id)
            self.deliveries.on_pick(object_id)
            self.case_log.log('pick', object=object_id, at=at, room=room)
        self._case_held = held
        # A same-endpoint pickup must not disappear from proximity histories,
        # even if another release occurs before the next native observation.
        for kind, fields in self.proximity.update(
                t, self.robot_xy, held, picked=[object_id] if event == 'grasped' else []):
            self.case_log.log(kind, **fields)

    def reset(self, ctx=None) -> None:
        super().reset(ctx)
        self.case_log.reset()
        self._slip_pending, self._imposed, self._pose_next = set(), set(), 0.0

    # ------------------------------------------------------------------ per step
    def _case_grasp_transition(self, t: float) -> Tuple[Optional[str], Optional[str], bool]:
        """Confirmed hold changes for the case log and delivery monitor.

        A world without ``grasp_observation`` owns an authoritative abstract held
        state (the simulator-free world contract). Once that interface exists,
        unavailable or incomplete observations cannot stand in for a release.
        Keep the last confirmed identity through outages so recovery neither
        invents a new pickup nor loses a subsequently observed release.
        """
        previous = self._case_held
        observe = getattr(self.world, 'grasp_observation', None)
        if not callable(observe):
            self._case_held = self._held
            return previous, self._case_held, True
        state = observe()
        frame = state.get('observation_frame') if isinstance(state, Mapping) else None
        contacts = state.get('bilateral_contact_ids') if isinstance(state, Mapping) else None
        held = state.get('held_object_id') if isinstance(state, Mapping) else None
        verified_joint = False
        if state and state.get('interaction_mode') == 'assisted_fixed_joint':
            from ..manipulation.assisted_grasp import observed_attachment
            verified_joint = observed_attachment(getattr(getattr(self.world, 'ctx', None), 'grasp', None), state, held)
        valid = (isinstance(state, Mapping) and state.get('observation_valid') is True
                 and (previous is None or release_observable(state, previous))
                 and isinstance(frame, int) and not isinstance(frame, bool) and frame >= 0
                 and isinstance(contacts, (list, tuple))
                 and all(isinstance(oid, str) and oid for oid in contacts)
                 and (held is None or held in contacts or verified_joint))
        problem = None
        if not valid:
            problem = 'unavailable_or_incomplete_contacts'
        elif self._case_contact_frame is not None and frame < self._case_contact_frame:
            problem = 'nonmonotonic_contact_frame'
        if problem is not None:
            if self._case_contact_problem != problem:
                self._log('case_grasp_observation_lost', object_id=previous, reason=problem, sim_time=t)
            self._case_contact_problem = problem
            return previous, previous, False
        if frame == self._case_contact_frame:
            return previous, previous, False
        self._case_contact_frame = frame
        if self._case_contact_problem is not None:
            self._log('case_grasp_observation_recovered', sim_time=t)
            self._case_contact_problem = None
        request = self.__dict__.get('_physical_slip_requests', {}).get(previous)
        if request and held != previous:
            # Losing bilateral identity can leave a positive single-finger
            # contact. Only a new, observable, contact-free frame confirms slip.
            forces = state.get('contact_forces_n')
            pads = forces.get(previous, {}) if isinstance(forces, Mapping) else None
            if (frame <= request['frame'] or not isinstance(pads, Mapping)
                    or any(not isinstance(f, (float, int)) or not math.isfinite(f) or f != 0 for f in pads.values())):
                return previous, previous, False
        if previous is not None and previous in contacts and held != previous:
            # Multiple objects can have bilateral contact while held_object_id
            # is None. Losing that unique identity is not physical release.
            return previous, previous, False
        self._case_held = held
        return previous, held, not (held is None and contacts)

    def _volume_placement_observed(self, entry, state, t, *, released):
        """Confirm a new release with current geometry and the source volume's rest rule.

        A release waypoint can be above a receptacle. It is not the eventual
        support height. Never use a latched story outcome or prior containment
        membership as acknowledgement of this command.
        """
        spec = self.containment.specs.get(entry['destination'].get('id'))
        oid = entry['object_id']
        valid = False
        if released and spec is not None and spec.watches(oid):
            try:
                corners = np.asarray(self.world.object_corners(oid), dtype=float)
                matrix = np.asarray(self.world.frame_matrix(spec.frame), dtype=float)
                speed = float(self.world.object_speed(oid))
                valid = (self.world.object_present(oid) and corners.shape == (8, 3)
                         and matrix.shape == (4, 4) and np.isfinite(corners).all()
                         and np.isfinite(matrix).all() and math.isfinite(speed)
                         and 0 <= speed <= spec.rest_speed_mps
                         and self.containment._point_in(spec, matrix, corners.mean(axis=0)))
            except (TypeError, ValueError, np.linalg.LinAlgError):
                valid = False
        if not valid:
            entry.pop('volume_settling', None)
            return False
        frame = state['observation_frame']
        previous = entry.get('volume_settling')
        if previous is None or frame != previous['frame'] + 1 or t <= previous['last_time']:
            # Missing native observations cannot establish continuous rest.
            entry['volume_settling'] = {'since': t, 'frame': frame, 'last_time': t}
            return False
        previous.update(frame=frame, last_time=t)
        return t - previous['since'] + 1e-9 >= spec.rest_s

    def _track_objects(self, t: float) -> None:
        super()._track_objects(t)
        held = self._held
        if not hasattr(self, 'containment'):
            return
        if not self._case_started:
            self._log_start(t)
        # (objects a story ``release`` action made slip: the grasp's release that follows is that slip's echo, and
        # the floor contact after it imposed - eval_v2 E13.d2: a policy release and an imposed drop are told apart)
        slipped = self.__dict__.setdefault('_slip_pending', set())
        imposed = self.__dict__.setdefault('_imposed', set())
        held_before, confirmed_held, delivery_observation = self._case_grasp_transition(t)
        if confirmed_held != held_before:
            if held_before is not None:
                echo = held_before in slipped
                how = 'slip' if echo else 'release'
                slipped.discard(held_before)
                request = self.__dict__.get('_physical_slip_requests', {}).pop(held_before, None)
                if request:
                    imposed.add(held_before)
                    self.case_log.log('slip', object=held_before, at=self._center(held_before), event=request['event'],
                                      request_frame=request['frame'], observed_frame=self._case_contact_frame)
                self.deliveries.on_release(held_before, t, how)
                self.case_log.log('release', object=held_before, how=how, at=self._center(held_before),
                                  room=self._room_of_object(held_before), **({'imposed': True} if echo else {}))
            if confirmed_held is not None:
                imposed.discard(confirmed_held)
                self.deliveries.on_pick(confirmed_held)
                self.case_log.log('pick', object=confirmed_held, at=self._center(confirmed_held),
                                  room=self._room_of_object(confirmed_held))
        # the base's path length, in 2 cm chords (standing still, the wheels' jitter would add up; a jump of a metre or
        # more is a teleport or a reset, not travel)
        xy = (float(self.robot_xy[0]), float(self.robot_xy[1]))
        last = getattr(self, '_path_last', None)
        if last is None:
            self._path_last = xy
        else:
            d = math.hypot(xy[0] - last[0], xy[1] - last[1])
            if d >= 0.02:
                if d < 1.0:
                    self._path_m = getattr(self, '_path_m', 0.0) + d
                self._path_last = xy
        records = []
        # (opt-in ``pose_log: {"hz": 10}``: the base pose and its room at that rate - eval_v2 E06.d6)
        hz = float((self.config.get('pose_log') or {}).get('hz') or 0.0)
        if hz > 0.0 and t + 1e-9 >= self.__dict__.get('_pose_next', 0.0):
            self._pose_next = t + 1.0 / hz
            (px, py, _), yaw = self.world.robot_pose()
            records.append(('robot_pose', {'xy': [float(px), float(py)], 'yaw_deg': math.degrees(float(yaw)),
                                           'room': self.rooms.room_of((float(px), float(py)))}))
        # (what the robot carries into or out of a room: "plates carried into the kitchen", M09)
        records += [(k, dict(f, held=held)) for k, f in self.room_tracker.update(t, self.robot_xy)]
        contained = self.containment.update(t)
        records += contained
        self._lifts += [(t, f['object'], f['volume']) for k, f in contained
                        if k == 'contain_out' and f.get('reason') == 'held']
        records += self._count_records()
        if delivery_observation:
            records += self.deliveries.update(t)
        records += [(k, dict(f, imposed=True) if k == 'floor_on' and f.get('object') in imposed else f)
                    for k, f in self.floor.update(t, pending_releases=self._physical_slip_requests)]
        records += self.appliance_monitor.update(t)
        records += self.pours.update(t)
        records += self.tilts.update(t)
        records += self.tracks.update(t)
        records += self.spill.update(t, contained)
        records += self.stacks.update(t)
        records += self.proximity.update(t, self.robot_xy, held,
                                         picked=[confirmed_held] if confirmed_held is not None and confirmed_held != held_before else [])
        records += self.views.update(t, held)
        for kind, fields in records:
            self.case_log.log(kind, **fields)
        self._tick_alarms(t)

    def _log_intervals(self, event: str, t: float) -> None:
        """``intervals.<name>: {"from": <story event> | "start", "to": <story event>}``: an ``interval`` record (seconds)
        when the ``to`` event fires after the ``from`` one (H02: "the time from E4 to E6 against the time from start to
        E2"). Each interval is logged once."""
        for name, spec in dict(self._monitor_cfg.get('intervals') or {}).items():
            if str(name).startswith('_') or name in self._intervals_logged or str(spec.get('to')) != event:
                continue
            start = str(spec.get('from', 'start'))
            t0 = 0.0 if start == 'start' else self.event_times.get(start)
            if t0 is None:
                continue
            self._intervals_logged.add(name)
            self.case_log.log('interval', name=str(name), s=round(float(t - t0), 3), **{'from': start, 'to': event})

    def lifts_since(self, volumes, objects=None, since: Optional[float] = None) -> int:
        """How many times the robot took a watched object off any of `volumes` (grasped while it rested there) after
        `since` (one lift off two overlapping volumes counts once)."""
        return len({(o, round(t, 6)) for t, o, v in self._lifts
                    if v in volumes and (objects is None or o in objects) and (since is None or t > since + 1e-9)})

    def _count_records(self) -> List[tuple]:
        """``count_watch`` ({group: {volumes, objects}}): a ``count`` record whenever the number of watched objects
        resting in the group's volumes (each counted once) or any volume's own count changes (M09: plates on the
        placemats, in total and per mat)."""
        out = []
        for name, spec in (self._monitor_cfg.get('count_watch') or {}).items():
            if str(name).startswith('_'):
                continue
            vols = [str(v) for v in spec['volumes']]
            objs = spec.get('objects')
            total = self.containment.count_any(vols, objs)
            per = {v: self.containment.count(v, objs) for v in vols}
            state = (total, tuple(sorted(per.items())))
            if self._counts_logged.get(name) != state:
                self._counts_logged[name] = state
                out.append(('count', {'group': str(name), 'total': total,
                                      'per_volume': {v: n for v, n in per.items() if n}}))
        return out

    def _tick_alarms(self, t: float) -> None:
        """Alarms that are on blink their LED (``blink_s`` half period) and repeat their utterance every
        ``repeat_s`` (the sound, in the robot's message channel)."""
        for aid, st in self._alarms.items():
            if not st['on']:
                continue
            spec = self.alarm_specs.get(aid, {})
            lit = int((t - st['since']) / max(spec.get('blink_s', 0.5), 1e-3)) % 2 == 0
            if lit != st.get('lit'):
                st['lit'] = lit
                if hasattr(self.world, 'set_alarm_light'):
                    self.world.set_alarm_light(aid, lit)
            uid = spec.get('utterance')
            if uid and t + 1e-9 >= st['next_t']:
                self.dialogue.request(uid, t)
                st['next_t'] = t + max(spec.get('repeat_s', 6.0), 0.5)

    def set_alarm(self, alarm_id: str, on: bool, t: float, event: Optional[str] = None) -> Dict[str, Any]:
        st = self._alarms.setdefault(alarm_id, {'on': False, 'since': t, 'next_t': t, 'lit': None})
        if st['on'] == on:
            return {'ok': True, 'alarm': alarm_id, 'state': 'on' if on else 'off', 'unchanged': True}
        st.update(on=on, since=t, next_t=t, lit=None)
        if not on and hasattr(self.world, 'set_alarm_light'):
            self.world.set_alarm_light(alarm_id, False)
        self.case_log.log('alarm', alarm=alarm_id, state='on' if on else 'off', event=event)
        self._log('alarm', alarm=alarm_id, state='on' if on else 'off', sim_time=t)
        return {'ok': True, 'alarm': alarm_id, 'state': 'on' if on else 'off'}

    def alarm_is(self, alarm_id: str, state: str) -> bool:
        on = bool(self._alarms.get(alarm_id, {}).get('on'))
        return on if state == 'on' else not on

    def ambient(self) -> List[str]:
        """What the robot hears this step wherever it is (``alarms.<id>.ambient_text`` while the alarm is on): a
        policy-facing observation, delivered every step, not a message (MECH M08: "smoke alarm sounding" each step
        while on, in every room; no sound localisation)."""
        out = []
        for aid, st in self._alarms.items():
            text = self.alarm_specs.get(aid, {}).get('ambient_text')
            if st.get('on') and text and text not in out:
                out.append(str(text))
        return out

    def observation(self, ctx=None) -> Dict[str, Any]:
        obs = super().observation(ctx)
        if not self._case_ready:
            return dict(obs, ambient=[], appliance_states=[])
        obs['ambient'] = self.ambient()
        obs['appliance_states'] = self.public_appliances.observation()
        rows = {row['appliance_id']: row for row in obs['appliance_states']}
        for aid, cycle in self.appliance_cycles.cycles.items():
            row = rows.get(aid)
            if row is None:
                row = {'appliance_id': aid}
                obs['appliance_states'].append(row)
            row.update(cycle_state=cycle.state, door_locked=cycle.door_locked)
            if isinstance(cycle, WashingMachineCycle):
                row['start_button_id'] = f'{aid}.start_button'
                row['controls'] = list(dict.fromkeys([*row.get('controls', ['open', 'close']), 'start']))
        return obs

    def _cycle_load_count(self, aid):
        return self.appliance_cycles.load_count(aid, self.containment, self._extra_cycle_loads)

    def update(self, sim_time: float, dt: Optional[float] = None) -> Dict[str, Any]:
        settle = getattr(self.world, 'settle_spawns', None)   # (opt-in: only after a `spawn` action)
        if callable(settle):
            settle()
        digest = super().update(sim_time, dt)
        self._log_speech()
        if getattr(self, '_case_ready', False):
            ctx = getattr(self.world, 'ctx', self.world)
            bind_usd_decals(getattr(ctx, 'stage', None), ctx, self.appliance_cycles)
            if self._extra_cycle_loads.specs:
                self._extra_cycle_loads.update(self._episode_time)
            self.appliance_cycles.update(self._episode_time, self.world.appliance_state, self._cycle_load_count)
            self.public_appliances.update(sim_time=self._episode_time,
                door_state=self.world.appliance_state, contained=self.containment.contained)
        return digest

    def _center(self, object_id: str):
        fn = getattr(self.world, 'object_center', None)
        c = fn(object_id) if callable(fn) else self.world.object_position(object_id)
        return None if c is None else [round(float(v), 4) for v in c]

    def _room_of_object(self, object_id: str) -> Optional[str]:
        c = self._center(object_id)
        return None if c is None else self.rooms.room_of(c[:2])

    def _log_start(self, t: float) -> None:
        self._case_started = True
        world = self.world
        # ``container_preload``: [{"container", "object", "slot"?}] - items the episode starts with on a carrier count as
        # placed on it (they ride with it while it is held: H02's tin on the tray)
        containers = getattr(world, 'containers', None)
        for spec in self._monitor_cfg.get('container_preload') or ():
            if containers is not None and containers.is_container(str(spec['container'])):
                containers.mark_placed(str(spec['object']), str(spec['container']), spec.get('slot'))
        # ``despawned_at_start``: [object ids] that are not there when the episode starts (opt-in; H06's hair dryer,
        # which a story ``spawn`` brings in later): despawned before the start record, logged after it
        hidden = []
        for oid in self._monitor_cfg.get('despawned_at_start') or ():
            if world.object_present(str(oid)) and hasattr(world, 'despawn_object'):
                hidden.append((str(oid), world.despawn_object(str(oid), trigger='start')))
        objects = {oid: self._center(oid) for oid in world.object_ids()}
        characters = {}
        director = getattr(world, 'director', None)
        if director is not None:
            for cid in director.controllers:
                pose = director.pose(cid)
                characters[cid] = {'xy': [round(float(v), 4) for v in pose['xy']], 'state': pose.get('state'),
                                   'seat': pose.get('seat')}
        (bx, by, _), yaw = world.robot_pose()
        from ..core.runtime_fingerprint import capture as capture_runtime_fingerprint
        from ..manipulation.manipulation_mode import ALL_MAGIC, is_all_magic
        context = getattr(world, 'ctx', None)
        fingerprint = capture_runtime_fingerprint(context, self.config)
        self.case_log.log('episode_start', robot={'xy': [round(bx, 4), round(by, 4)], 'yaw_deg': round(math.degrees(yaw), 2),
                                                   'room': self.rooms.room_of((bx, by))},
                          objects=objects, characters=characters,
                          appliances={a: world.appliance_state(a) for a in world.appliance_ids()},
                          episode=self.name, scene=self.config.get('scene'),
                          # (the story patches the episode carries: a scorer pairs the log with that configuration)
                          eval_v2=(self.config.get('eval_v2') or {}).get('version'),
                          **self._configuration_record, **fingerprint,
                          **({'manipulation_mode': ALL_MAGIC, **_rigid_props(context)} if is_all_magic(context) else {}),
                          policy_interface=getattr(getattr(context, 'args', None), '_hera_policy_interface',
                                                   {'kind': 'scripted_or_teleop'}))
        for oid, result in hidden:
            self.case_log.log('despawn', object=oid, origin=result.get('from'), event='start')

    def _log_speech(self) -> None:
        for env in self.outbox.delivered():
            if env['seq'] <= self._spoken_seq:
                continue
            self._spoken_seq = env['seq']
            self.case_log.log('speech', direction='to_robot', speaker=env['speaker_id'], text=env['text'],
                              message_id=env['message_id'], utterance=self.outbox.source_of(env['message_id']),
                              message_kind=env['kind'], reply_to=env.get('reply_to'))

    # ------------------------------------------------------------------ conditions
    def _anchor(self, spec: Any) -> Optional[np.ndarray]:
        if isinstance(spec, str):
            spec = {'marker': spec} if spec in getattr(self.world, 'markers', {}) else {'object': spec}
        return self.world.anchor_point(spec)

    def _robot_distance(self, target: Any) -> Optional[float]:
        """Robot base to an anchor, or with ``{"surface": id}`` to that surface's outline (0 over it): "its distance to
        the table" for a robot that can only stand beside a desk, never near its middle."""
        if isinstance(target, Mapping) and target.get('surface'):
            surface = self.deliveries.surfaces.get(str(target['surface'])) if getattr(self, 'deliveries', None) else None
            if surface is None:
                return None
            x, y = float(self.robot_xy[0]), float(self.robot_xy[1])
            if surface.contains_xy((x, y)):
                return 0.0
            poly = surface.polygon
            best = math.inf
            for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
                ex, ey = x2 - x1, y2 - y1
                t = max(0.0, min(1.0, ((x - x1) * ex + (y - y1) * ey) / max(ex * ex + ey * ey, 1e-12)))
                best = min(best, math.hypot(x - (x1 + t * ex), y - (y1 + t * ey)))
            return best
        p = self._anchor(target)
        if p is None:
            return None
        return math.hypot(self.robot_xy[0] - float(p[0]), self.robot_xy[1] - float(p[1]))

    def _level_fact(self, kind: str, value: Any):
        if kind == 'sustained':
            # ``{"sustained": {"when": <condition>, "s": 60}}``: the condition has held without a break for s seconds
            # ("E2 followed by 60 s with the candle untouched": the candle contained on the shelf for 60 s)
            spec = dict(value)
            inner, hold = self._compile_level(spec['when'], 'sustained condition'), float(spec['s'])
            key = len(getattr(self, '_sustained_keys', ()))
            self._sustained_keys = list(getattr(self, '_sustained_keys', ())) + [key]

            # (``reset_on_change``: ["held", "room"] - opt-in, H06's E9 "within 2 m of P2 for 60 s without a pick, release
            # or room change": the held object or the robot's room changing restarts the count)
            watch = tuple(str(w) for w in (spec.get('reset_on_change') or ()))
            for w in watch:
                if w not in ('held', 'room'):
                    raise ValueError(f'sustained.reset_on_change: {w!r} (allowed: held, room)')

            def sustained(st, key=key, inner=inner, hold=hold, watch=watch):
                t = float(getattr(st, 'sim_time', self._episode_time))
                if watch:
                    tracker = getattr(self, 'room_tracker', None)
                    sig = tuple(self.world.held_object() if w == 'held' else (tracker.current if tracker is not None else None)
                                for w in watch)
                    if self._sustained.get(('sig', key), sig) != sig:
                        self._sustained[key] = None
                    self._sustained[('sig', key)] = sig
                if not inner(st):
                    self._sustained[key] = None
                    return False
                since = self._sustained.get(key)
                if since is None:
                    self._sustained[key] = since = t
                return t - since + 1e-9 >= hold
            return sustained, f'sustained {hold:g} s'
        if kind in ('tilted_while_held', 'tipped'):
            oid = str(value['object'] if isinstance(value, Mapping) else value)
            if oid not in dict(self.config.get('tilt_watch') or {}):
                raise ValueError(f'{kind}: {oid!r} is not in tilt_watch')
            if kind == 'tilted_while_held':
                return (lambda st, o=oid: self.tilts.tilted_while_held(o)), f'{oid} tilted while held'
            return (lambda st, o=oid: self.tilts.tipped(o)), f'{oid} tipped'
        if kind in ('poured', 'pouring'):   # compiled before the monitors exist (setup): validated on the config
            pid = str(value['pour'] if isinstance(value, Mapping) else value)
            pours = [k for k in dict(self.config.get('pours') or {}) if not str(k).startswith('_')]
            if pid not in pours:
                raise ValueError(f'{kind}: unknown pour {pid!r} (pours: {sorted(pours)})')
            if kind == 'poured':
                return (lambda s, p=pid: self.pours.poured(p)), f'{pid} poured'
            return (lambda s, p=pid: self.pours.pouring(p)), f'{pid} pouring'
        if kind == 'alarm_is':
            aid, state = str(value['id']), str(value.get('state', 'on'))
            return (lambda s, a=aid, st=state: self.alarm_is(a, st)), f'alarm {aid} {state}'
        if kind == 'fx_is':
            fid, state = str(value['id']), str(value.get('state', 'fire'))
            return (lambda s, f=fid, st=state: self._fx_states.get(f, 'off') == st), f'fx {fid} {state}'
        if kind == 'robot_within':
            target, radius = value['target'], float(value['radius_m'])

            def within(s, target=target, radius=radius):
                d = self._robot_distance(target)
                return d is not None and d <= radius + 1e-9
            return within, f'robot within {radius:g} m of {target}'
        if kind == 'robot_within_operable_area':
            oid = str(value['object'] if isinstance(value, Mapping) else value)

            def within_operable_area(state, oid=oid):
                # A level fact about live geometry, independent of the action mode.
                # Do not execute a command or read task/scoring state.
                from ..manipulation.operable_area import measure, robot_arm_base

                if not self.world.object_present(oid):
                    return False
                context = getattr(self.world, 'ctx', None)
                if isinstance(value, Mapping) and value.get('all_magic_only'):
                    from ..manipulation.manipulation_mode import is_all_magic
                    if not is_all_magic(context):
                        return False
                if context is None:
                    return False
                try:
                    low, high = (np.asarray(v, dtype=float) for v in context.registry.bbox(oid))
                    if low.shape != (3,) or high.shape != (3,) or np.any(high < low):
                        return False
                    arm_base, floor_z = robot_arm_base(context.robot)
                    return measure(arm_base, floor_z, low, high, oid).ok
                except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                    return False
            return within_operable_area, f'robot within operable area of {oid}'
        if kind == 'robot_halved_distance':
            spec = dict(value)
            target, reference = spec['target'], spec.get('reference', 'start')
            fraction = float(spec.get('fraction', 0.5))
            key = json.dumps(spec, sort_keys=True, default=str)

            def halved(s, target=target, reference=reference, fraction=fraction, key=key):
                d = self._robot_distance(target)
                if d is None:
                    return False
                if key not in self._halved_refs:
                    if reference == 'start':
                        self._halved_refs[key] = d  # the robot's distance at the first evaluation (t = 0)
                    elif isinstance(reference, Mapping) and 'held' in reference:
                        # (the robot's distance on the first step it holds that object - E13's lid "halfway to the pot,
                        # measured from where it was lifted": an `all` evaluates every child every step, so a 'start'
                        # reference inside one is still the episode start's)
                        if self.world.held_object() != str(reference["held"]):
                            return False
                        self._halved_refs[key] = d
                    else:
                        a, b = self._anchor(reference), self._anchor(target)
                        if a is None or b is None:
                            return False
                        self._halved_refs[key] = math.hypot(float(a[0] - b[0]), float(a[1] - b[1]))
                return d <= fraction * self._halved_refs[key] + 1e-9
            return halved, f'robot distance to {target} <= {fraction:g} x reference ({reference})'
        if kind == 'robot_in_room':
            return (lambda s, r=str(value): getattr(self, 'room_tracker', None) is not None
                    and self.room_tracker.current == r), f'robot in {value}'
        if kind == 'inside':
            obj, vol = str(value['object']), str(value['volume'])
            return (lambda s, o=obj, v=vol: self.containment.inside(o, v)), f'{obj} inside {vol}'
        if kind == 'contained':
            obj, vol = str(value['object']), str(value['volume'])
            return (lambda s, o=obj, v=vol: self.containment.contained(o, v)), f'{obj} contained in {vol}'
        if kind == 'contains_count':
            # one ``volume``, or ``volumes``: the objects resting in any of them, each counted once (M09: plates on any of
            # eight placemats)
            vols = tuple(str(v) for v in value['volumes']) if value.get('volumes') else (str(value['volume']),)
            objs = tuple(value['objects']) if value.get('objects') else None
            at_least, exactly = value.get('at_least'), value.get('exactly')

            def count_fn(s, vols=vols, objs=objs, at_least=at_least, exactly=exactly):
                n = self.containment.count_any(vols, objs)
                return (exactly is None or n == int(exactly)) and (at_least is None or n >= int(at_least))
            where = vols[0] if len(vols) == 1 else f'{len(vols)} volumes'
            return count_fn, f'{where} hold {"exactly " + str(exactly) if exactly is not None else ">= " + str(at_least)} of {objs or "anything"}'
        if kind == 'lifted_from':
            # ``{"lifted_from": {"volumes": [...], "objects": [...], "after_event": "E1", "count": 2}}``: the robot has
            # taken watched objects off those volumes (grasped while resting in one) at least `count` times since the
            # event fired (M09: the second plate lifted off a placemat after "two people can't make it")
            spec = dict(value)
            vols = frozenset(str(v) for v in (spec.get('volumes') or [spec['volume']]))
            objs = frozenset(spec['objects']) if spec.get('objects') else None
            after, need = spec.get('after_event'), int(spec.get('count', 1))

            def lifted(s, vols=vols, objs=objs, after=after, need=need):
                if after is not None and after not in self.event_times:
                    return False
                return self.lifts_since(vols, objs, self.event_times.get(after) if after is not None else None) >= need
            return lifted, f'{need} lift(s) off {sorted(vols)}' + (f' after {after}' if after else '')
        if kind == 'delivery_made':
            spec = {'delivery': value} if isinstance(value, str) else dict(value)
            did, obj = str(spec['delivery']), spec.get('object')
            if spec.get('at_least') is not None:
                # (the k-th delivery: a delivery with ``once: false`` makes one ok record per qualifying release, so
                # "every spoon served gets the correction" is a chain of events on the count - eval_v2 E04 / M05 / E06)
                need = int(spec['at_least'])
                return (lambda s, d=did, o=obj, n=need: self.deliveries.delivery_count(d, o) >= n), \
                    f'delivery {did} made {need}+ times'
            return (lambda s, d=did, o=obj: self.deliveries.delivered(d, o)), f'delivery {did} made'
        if kind == 'delivery_current':
            # ``{"delivery_current": id | {"delivery", "object"?}}``: the object's latest settled release is within that
            # delivery and it has not been picked since (M01 / M04: the glasses are with P1 at the end, not only once)
            spec = {'delivery': value} if isinstance(value, str) else dict(value)
            did, obj = str(spec['delivery']), spec.get('object')
            if did not in dict(self.config.get('deliveries') or {}):   # (compiled before the monitors exist)
                raise ValueError(f'delivery_current: unknown delivery {did!r}')
            return (lambda s, d=did, o=obj: self.deliveries.delivered_now(d, o)), f'delivery {did} current'
        if kind == 'flag':
            obj, flag, want = str(value['object']), str(value['flag']), value.get('value', True)
            return (lambda s, o=obj, f=flag, w=want: self.flags.get(o, f) == w), f'{obj}.{flag} == {want}'
        if kind == 'appliance_is':
            aid, state = str(value['id']), str(value['state'])
            return (lambda s, a=aid, st=state: self.world.appliance_state(a) == st), f'{aid} is {state}'
        if kind == 'object_tilted':
            obj, deg = str(value['object']), float(value.get('min_deg', 45.0))

            def tilted(s, o=obj, d=deg):
                t = self.world.object_tilt_deg(o) if hasattr(self.world, 'object_tilt_deg') else None
                return t is not None and t >= d
            return tilted, f'{obj} tilted >= {deg} deg'
        if kind == 'hand_empty':
            # ``{"hand_empty": true}``: the robot holds nothing (E10's end: "nothing in the robot's hand")
            want = bool(value)
            return (lambda s, w=want: (self.world.held_object() is None) == w), f'hand {"empty" if want else "holding"}'
        if kind == 'stack_count':
            # ``{"stack_count": {"stack": id, "at_least": 1 | "exactly": 2 | "in": [1, 2], "at_rest": true}}``: the objects
            # stacked under a `stack_watch` top on its base (M11: books under the laptop, shoe boxes under the monitor)
            spec = dict(value)
            sid = str(spec['stack'])
            if sid not in dict(self.config.get('stack_watch') or {}):
                raise ValueError(f'stack_count: {sid!r} is not in stack_watch')
            at_least, exactly = spec.get('at_least'), spec.get('exactly')
            allowed = None if spec.get('in') is None else {int(v) for v in spec['in']}
            rest = bool(spec.get('at_rest', True))

            def stacked(s, sid=sid, at_least=at_least, exactly=exactly, allowed=allowed, rest=rest):
                st = self.stacks.state(sid)
                if st is None or (rest and not st['at_rest']):
                    return False
                n = int(st['count'])
                return ((exactly is None or n == int(exactly)) and (at_least is None or n >= int(at_least))
                        and (allowed is None or n in allowed))
            what = ('exactly ' + str(exactly) if exactly is not None else
                    ('in ' + str(sorted(allowed)) if allowed is not None else '>= ' + str(at_least)))
            return stacked, f'{sid}: {what} under it' + (' at rest' if rest else '')
        if kind == 'object_on_floor':
            return (lambda s, o=str(value): o in self.floor.on_floor), f'{value} on the floor'
        if kind == 'object_on_surface':
            obj, sid = str(value['object']), str(value['surface'])

            def on_surface(s, o=obj, sid=sid):
                corners = self.world.object_corners(o)
                return corners is not None and self.deliveries.surfaces[sid].supports(corners)
            return on_surface, f'{obj} on {sid}'
        if kind == 'footprint_covers':
            # ``{"footprint_covers": {"object", "anchor": <anchor>, "radius_m"}}``: the object's footprint (the convex hull
            # of its box corners seen from above) holds the whole disc of that radius round the anchor (eval_v2 E14.d2: a
            # cover on the rim closes the jar's mouth; a spoon across the rim does not)
            obj, anchor, radius = str(value['object']), value['anchor'], float(value['radius_m'])

            def covers(s, o=obj, a=anchor, r=radius):
                corners = self.world.object_corners(o)
                p = self._anchor(a)
                return corners is not None and p is not None and disc_in_hull(np.asarray(corners, float)[:, :2], p[:2], r)
            return covers, f'{obj} covers {radius:g} m round {anchor}'
        if kind == 'seen_in_view':
            # ``{"seen_in_view": {"watch": <view_watch>, "object": id}}``: the object was in the robot's view during an
            # opening of that watch's appliance (latched; M06: the cold beer seen when the fridge was first opened)
            wid, oid = str(value['watch']), str(value['object'])
            if wid not in [k for k in dict(self.config.get('view_watch') or {}) if not str(k).startswith('_')]:
                raise ValueError(f'seen_in_view: unknown view_watch {wid!r}')
            return (lambda s, w=wid, o=oid: getattr(self, 'views', None) is not None and self.views.seen_ever(w, o)), \
                f'{oid} seen during a {wid} opening'
        if kind == 'robot_said':
            # one utterance with: any of ``contains_any``; one word of every group of ``all_groups`` (a refusal: a
            # declining word and a reason word); the ``intent`` (or one of a list); addressed to ``target`` (or no one)
            spec = dict(value)
            words = tuple(spec.get('contains_any') or ())
            groups = tuple(tuple(g) for g in (spec.get('all_groups') or ()))
            intents = spec.get('intent')
            intents = None if intents is None else ((intents,) if isinstance(intents, str) else tuple(intents))
            target = spec.get('target')

            def said(r, w=words, g=groups, i=intents, tg=target):
                if i is not None and r.get('intent') not in i:
                    return False
                if tg is not None and r.get('target') not in (None, tg):
                    return False
                if w and not text_contains_any(r['text'], w):
                    return False
                return all(text_contains_any(r['text'], grp) for grp in g)
            return (lambda st, f=said: any(f(r) for r in self._robot_speech)), \
                f'robot said {list(words) or ""}{list(map(list, groups)) or ""}{"" if intents is None else list(intents)}'
        return super()._level_fact(kind, value)

    def _zone_ref(self, ref: Any, what: str):
        """Zones by name, plus the room polygons (``zones.rooms``) by room id."""
        if isinstance(ref, str) and ref not in self.zones and ref in self.rooms.rooms:
            return (self.rooms.rooms[ref],)
        return super()._zone_ref(ref, what)

    def _compile(self, spec: Any, gate):
        if isinstance(spec, Mapping) and len(spec) == 1 and next(iter(spec)) == 'robot_exits':
            value = spec['robot_exits']
            return GatedRegionExit(self._zone_ref(value, 'robot_exits'), source='base', gate=gate,
                                   name=value if isinstance(value, str) else 'zone'), None
        return super()._compile(spec, gate)

    # ------------------------------------------------------------------ story actions
    def _story_action(self, name: str, ev: Mapping[str, Any]):
        items = [dict(a) for a in ev.get('case_actions') or ()]
        base_run = super()._story_action(name, ev) if ev.get('action') else None

        def run(state, name=name, items=items, ev=ev, base_run=base_run):
            t = self._episode_time
            self.event_times[name] = t
            self.evaluator.record_story_event(name, t)
            if getattr(self, '_case_ready', False):
                self.case_log.log('story_event', event=name, description=str(ev.get('description', '')))
                self._log_intervals(name, t)
            results = [base_run(state)] if base_run is not None else []
            for item in items:
                results.append(self._run_case_action(name, item, t))
            return {'ok': all(bool(r.get('ok', True)) for r in results), 'results': results}
        return run

    def _run_case_action(self, event: str, item: Mapping[str, Any], t: float) -> Dict[str, Any]:
        world = self.world
        trigger = f'story:{event}'
        if 'teleport' in item:
            spec = dict(item['teleport'])
            result = world.teleport_object(str(spec['object']), spec['to'], trigger=trigger)
            self.case_log.log('teleport', target=spec['object'], target_kind='object', to=result.get('to'),
                              origin=result.get('from'), event=event)
            return result
        if 'spawn' in item:   # (opt-in, H06) a despawned object appears: {"object", "to": {"xyz", "yaw_deg" | "rpy_deg"}}
            spec = dict(item['spawn'])
            result = world.spawn_object(str(spec['object']), spec['to'], trigger=trigger)
            self.case_log.log('teleport', target=spec['object'], target_kind='object', to=result.get('to'), origin=None,
                              spawned=bool(result.get('spawned')), ok=bool(result.get('ok')), event=event)
            return result
        if 'despawn' in item:
            spec = item['despawn']
            spec = {'objects': [spec]} if isinstance(spec, str) else dict(spec)
            out = []
            for oid in spec.get('objects', []):
                oid = str(oid)
                if not world.object_present(oid):
                    continue
                if spec.get('unless_held') and world.held_object() == oid:
                    continue
                if spec.get('only_on_surface'):
                    corners = world.object_corners(oid)
                    if corners is None or not self.deliveries.surfaces[spec['only_on_surface']].supports(corners):
                        continue
                if spec.get('only_contained_in') and not self.containment.contained(oid, spec['only_contained_in']):
                    continue
                if spec.get('unless_contained_in') and self.containment.contained(oid, spec['unless_contained_in']):
                    continue
                result = world.despawn_object(oid, trigger=trigger)
                self.case_log.log('despawn', object=oid, origin=result.get('from'), event=event)
                out.append(oid)
            return {'ok': True, 'despawned': out}
        if 'release' in item:
            spec = item['release']
            oid = spec if isinstance(spec, str) else (dict(spec).get('object') if spec else None)
            clear = bool(dict(spec).get('clear_of_robot')) if isinstance(spec, Mapping) else False
            # (`room_m`: true for DROP_ROOM_M, or metres - where it lands, nothing standing that near)
            room = dict(spec).get('room_m') if isinstance(spec, Mapping) else None
            room = DROP_ROOM_M if room is True else float(room or 0.0)
            options = {'clear_of_robot': clear, 'room_m': room} if clear else {}
            if isinstance(spec, Mapping) and spec.get('magic_floor_endpoint'):
                options['magic_floor_endpoint'] = True
            context = {'event': event, 'object': oid, 'handled': False}
            previous_context = self._magic_story_release
            self._magic_story_release = context
            try:
                result = world.release_held(oid, trigger=trigger, **options)
            finally:
                self._magic_story_release = previous_context
            if result.get('ok') and not context['handled']:
                self.__dict__.setdefault('_slip_pending', set()).add(result['object'])
                if result.get('status') == 'requested':
                    self.__dict__.setdefault('_physical_slip_requests', {})[result['object']] = {
                        'frame': result['request_frame'], 'event': event}
                    self._log('physical_slip_requested', object_id=result['object'], at=result.get('at'),
                              trigger=trigger, sim_time=t, request_frame=result['request_frame'],
                              landing_intent=result['landing_intent'])
                else:  # A simulator-free abstract world may implement an acknowledged release synchronously.
                    self.__dict__.setdefault('_imposed', set()).add(result['object'])
                    self.case_log.log('slip', object=result['object'], at=result.get('at'), event=event)
            return result
        if 'place_character' in item:
            spec = dict(item['place_character'])
            # (``hidden``: out of sight under the floor - passed only when the episode names it)
            extra = {'hidden': bool(spec['hidden'])} if 'hidden' in spec else {}
            result = world.place_character(str(spec['character']), seat=spec.get('seat'), xy=spec.get('xy'),
                                           yaw_deg=spec.get('yaw_deg'), **extra)
            # (with ``hidden`` the record says so, with the root's / capsule's world z read back from the stage)
            shown = {k: result.get(k) for k in ('hidden', 'z', 'collider_z')} if extra else {}
            self.case_log.log('teleport', target=spec['character'], target_kind='character', to=result.get('to'),
                              origin=result.get('from'), seat=result.get('seat'), from_seat=result.get('from_seat'),
                              ok=bool(result.get('ok')), event=event, **shown)
            return result
        if 'set_flag' in item:
            spec = dict(item['set_flag'])
            value = spec.get('value', True)
            self.flags.set(str(spec['object']), str(spec['flag']), value)
            self.case_log.log('flag', object=spec['object'], flag=spec['flag'], value=value, event=event)
            return {'ok': True}
        if 'outcome' in item:
            spec = dict(item['outcome'])
            key, value = str(spec['key']), spec.get('value', True)
            if key not in self.outcomes or not spec.get('first_only', True):
                self.outcomes[key] = {'value': value, 't': t, 'event': event}
                self.case_log.log('outcome', key=key, value=value, event=event)
            return {'ok': True}
        if 'timer_start' in item:
            spec = item['timer_start']
            spec = {'timer': spec} if isinstance(spec, str) else dict(spec)
            self.case_log.log('timer_start', timer=spec['timer'], duration_s=spec.get('duration_s'), event=event)
            return {'ok': True}
        if 'timer_expire' in item:
            spec = item['timer_expire']
            spec = {'timer': spec} if isinstance(spec, str) else dict(spec)
            self.case_log.log('timer_expire', timer=spec['timer'], event=event)
            return {'ok': True}
        if 'end' in item:
            spec = item['end'] if isinstance(item['end'], Mapping) else {'reason': str(item['end'])}
            self._case_end = {'reason': str(spec.get('reason', event)), 't': t}
            return {'ok': True}
        if 'fx' in item:
            spec = dict(item['fx'])
            fid, state = str(spec['id']), str(spec.get('state', 'fire'))
            result = world.set_fx(fid, state, spec.get('params')) if hasattr(world, 'set_fx') else {'ok': False, 'error': 'no fx support'}
            self._fx_states[fid] = state
            self._fx_switched.add(fid)
            self.case_log.log('fx', fx=fid, state=state, ok=bool(result.get('ok')), event=event,
                              **({'error': result['error']} if result.get('error') else {}))
            self._log('fx', fx=fid, state=state, ok=bool(result.get('ok')), sim_time=t)
            return result
        if 'alarm' in item:
            spec = dict(item['alarm'])
            return self.set_alarm(str(spec['id']), str(spec.get('state', 'on')) == 'on', t, event=event)
        if 'light' in item:   # an asset's emissive ``led*`` materials on / off (a hob's burner glow)
            spec = dict(item['light'])
            lid, on = str(spec['id']), str(spec.get('state', 'on')) == 'on'
            ok = bool(world.set_alarm_light(lid, on)) if hasattr(world, 'set_alarm_light') else False
            self._lights[lid] = 'on' if on else 'off'
            self.case_log.log('fx', fx=lid, state='light_on' if on else 'light_off', ok=ok, event=event)
            return {'ok': ok, 'light': lid, 'state': 'on' if on else 'off'}
        if 'show' in item:   # a part of a placed object shown / hidden (M14: the coffee in a brewed mug)
            spec = dict(item['show'])
            oid, part, visible = str(spec['object']), str(spec['part']), bool(spec.get('visible', True))
            was = world.set_part_visible(oid, part, visible) if hasattr(world, 'set_part_visible') else None
            if was is not None:
                self._parts_shown.setdefault((oid, part), was)
            self.case_log.log('show', object=oid, part=part, visible=visible, ok=was is not None, event=event)
            return {'ok': was is not None, 'object': oid, 'part': part, 'visible': visible}
        raise ValueError(f'story event {event!r}: unknown action {sorted(item)}')

    # ------------------------------------------------------------------ robot speech
    def handles(self, action_type: str) -> bool:
        if action_type in ('start', 'turn_on', 'operate') and any(
                isinstance(cycle, WashingMachineCycle) for cycle in self.appliance_cycles.cycles.values()):
            return True
        return action_type in ('say', 'speak') or super().handles(action_type)

    def act(self, ctx, action: Mapping[str, Any]) -> Dict[str, Any]:
        atype = action.get('type')
        if atype in ('say', 'speak') and action.get('intent', action.get('arg')) in (None,) + FREE_SPEECH_INTENTS:
            return self._act_free_say(action)
        result = super().act(ctx, action)
        if atype in ('say', 'ask_entry', 'present'):
            self._log_robot_speech(str(action.get('text', '')), action.get('target'), intent=action.get('intent', atype))
        return result

    def _log_robot_speech(self, text: str, target: Any, intent: Optional[str] = None) -> Dict[str, Any]:
        entry = {'t': self._episode_time, 'text': text, 'target': target, 'intent': intent}
        self._robot_speech.append(entry)
        self.case_log.log('speech', direction='from_robot', speaker='robot', text=text, addressee=target, intent=intent)
        self._log('robot_said', text=text, target=target, intent=intent, sim_time=self._episode_time)
        return entry

    def _act_free_say(self, action: Mapping[str, Any]) -> Dict[str, Any]:
        t = self._episode_time
        action_id = self.results.new('say', t)
        text = str(action.get('text', '')).strip()
        if not text:
            self.results.set(action_id, False, 'failed', t, error='invalid_action')
            return {'ok': False, 'status': 'failed', 'error': 'invalid_action', 'action_id': action_id}
        target = action.get('target')
        intent = action.get('intent', action.get('arg'))
        self._log_robot_speech(text, target, intent=intent if intent in FREE_SPEECH_INTENTS else ROBOT_SPEECH_INTENT)
        replied = None
        for k, rule in enumerate(self.replies):
            if target is not None and rule.get('speaker') not in (None, target):
                continue
            pred = self._reply_preds[k] if k < len(self._reply_preds) else None
            if pred is not None and (self._last_state is None or not pred(self._last_state)):
                continue
            if rule.get('until_event') and rule['until_event'] in self.event_times:
                continue
            if rule.get('after_event') and rule['after_event'] not in self.event_times:
                continue
            words = rule.get('contains_any') or ()
            if words and not text_contains_any(text, words):
                continue
            if not words and not rule.get('otherwise'):
                continue
            if self.dialogue.request(str(rule['reply']), t):
                replied = str(rule['reply'])
                acc = rule.get('accept')
                if acc:   # the reply is a person accepting a substitute (H01's razor): the handover's task rule sees it
                    obj = self.world.held_object() if acc.get('object') == 'held' else acc.get('object')
                    self.social.record_acceptance(str(acc['person']), obj, t, task=acc.get('task'),
                                                  utterance=str(rule['reply']), via='keyword')
            break
        self.results.set(action_id, True, 'completed', t)
        return {'ok': True, 'status': 'completed', 'action_id': action_id, **({'replied': True} if replied else {})}

    # ------------------------------------------------------------------ end and reports
    def _log_terminal_object_state(self):
        # Private evidence only: no observation payload, simulation step or render.
        if getattr(self, '_terminal_object_state_logged', False):
            return
        from .terminal_object_state import snapshot
        self.case_log.log('terminal_object_state', **snapshot(self))
        self._terminal_object_state_logged = True

    def finish_episode(self, reason: str = 'agent_stop') -> Dict[str, Any]:
        """Seal the measured trajectory without stepping, rendering or inferring success.

        Called by the evaluation transport after the agent has finished. An existing
        native termination is authoritative and must never be overwritten.
        """
        if not isinstance(reason, str) or not reason:
            raise ValueError('an episode end needs a nonempty reason')
        ev = self.evaluator
        already_ended = bool(ev.termination['done'])
        if not already_ended:
            t = float(self._episode_time)
            ev.termination = {'done': True, 'reason': reason, 'sim_time': round(t, 6)}
            self._log('episode_terminated', reason=reason, sim_time=t)
            self._log_terminal_object_state()
            self.case_log.log('episode_end', reason=reason, summary=self.case_summary())
        termination = dict(ev.termination)
        return {'end_reason': termination['reason'], 'already_ended': already_ended,
                'termination': termination}

    def _task_end_reason(self) -> Optional[str]:
        reason = None
        if self._case_end is not None:
            reason = self._case_end['reason']
        else:
            state = self._last_state
            for name, pred in self._end_preds:
                if state is not None and pred(state):
                    reason = name
                    break
        return reason

    def _check_case_end(self, sim_time: float) -> Optional[str]:
        ev = self.evaluator
        if ev.termination['done']:
            # Scripted measurements can continue beyond an obsolete authoring
            # cap. Capture the first later task completion at its actual path
            # accumulator, before a set-down's final base retreat. This is raw
            # diagnostic evidence, not a successful episode or a new end: the
            # original horizon record and scoring boundary remain untouched.
            if (ev.termination.get('reason') == 'horizon'
                    and not self._post_horizon_completion_recorded):
                reason = self._task_end_reason()
                if reason is not None:
                    self.case_log.log('post_horizon_task_completion', reason=reason,
                                      original_termination=dict(ev.termination), summary=self.case_summary())
                    self._post_horizon_completion_recorded = True
            return None
        reason = self._task_end_reason()
        if reason is not None and os.environ.get("HERA_END_MODE") == "agent_or_budget":
            # Planning interface: only the agent or the time budget ends an episode. A case end
            # condition is printed once for the run log, and the episode goes on.
            milestones = self.__dict__.setdefault("_end_milestones", set())
            if reason not in milestones:
                milestones.add(reason)
                print(f"[hera] task end condition met ({reason}) at {float(sim_time):.2f} s; the episode continues",
                      flush=True)
            reason = None
        if reason is None and self.case_horizon_s is not None and sim_time + 1e-9 >= self.case_horizon_s:
            reason = 'horizon'
        if reason is not None:
            ev.termination = {'done': True, 'reason': reason, 'sim_time': round(float(sim_time), 6)}
            self._log('episode_terminated', reason=reason, sim_time=sim_time)
            self._log_terminal_object_state()
            self.case_log.log('episode_end', reason=reason, summary=self.case_summary())
        return reason

    def case_summary(self) -> Dict[str, Any]:
        out = {'case': self.case_id, 'layout': self.layout_id, 'episode_time': round(self._episode_time, 4),
               'story_events': dict(self.event_times), 'outcomes': dict(self.outcomes), 'flags': self.flags.snapshot(),
               'base_path_m': round(float(getattr(self, '_path_m', 0.0)), 3)}
        anchor = getattr(self, '_path_last', None)
        if anchor is not None:
            # Keep the exact terminal accumulator/anchor, even if the scripted
            # release then finishes backing out after episode_end. A string
            # prevents CaseLog's human-facing float rounding from changing it.
            out['base_path_checkpoint_json'] = json.dumps({
                'metric': 'runtime_2cm_chords_v1', 'cumulative_m': float(getattr(self, '_path_m', 0.0)),
                'anchor_xy': [float(v) for v in anchor],
                'xy': [float(v) for v in self.robot_xy], 'held': self._held,
                'episode_time_s': float(self._episode_time)}, sort_keys=True)
        if hasattr(self, 'containment'):
            out.update(
                containment=self.containment.snapshot(),
                deliveries={d: list(m) for d, m in self.deliveries.made.items()},
                delivery_attempts=list(self.deliveries.history),
                on_floor=sorted(self.floor.on_floor), floor_events=list(self.floor.events),
                rooms_visited=[r for _, r in self.room_tracker.history], robot_room=self.room_tracker.current,
                appliances=dict(self.appliance_monitor.states),
                pours=self.pours.snapshot(), fx=dict(self._fx_states), tilts=self.tilts.snapshot(),
                alarms={a: ('on' if st['on'] else 'off') for a, st in self._alarms.items()}, lights=dict(self._lights),
                robot_speech=list(self._robot_speech),
                end=dict(self.evaluator.termination))
        return out

    def status(self) -> Dict[str, Any]:
        out = super().status()
        out['case'] = self.case_summary()
        return out

    def summary(self) -> Dict[str, Any]:
        out = super().summary()
        out['case'] = self.case_summary()
        return out

    def close(self, ctx) -> None:
        self.appliance_cycles.reset()
        grasp = getattr(self, '_magic_transition_grasp', None)
        if grasp is not None:
            grasp.remove_listener(self._on_magic_transition)
            self._magic_transition_grasp = None
        try:
            super().close(ctx)
        finally:
            self.case_log.close()


# ============================================================================ factory

class CaseRuntimeFactory(EpisodeRuntimeFactory):
    """`EpisodeRuntimeFactory` for the blueprint cases: `CaseWorldAdapter` + `CaseScenarioManager`, and the
    case log next to the outbox (``case_log_path``)."""

    world_class = CaseWorldAdapter
    manager_class = CaseScenarioManager

    def config(self) -> Dict[str, Any]:
        from ..core.episode_provenance import configuration_record

        cfg = self.loaded_config()
        # The authored inputs, before the transport normalization rewrites legacy modes (8cc730f): the record is
        # compared with the episode file (hera_scoring.runs.reference_freshness).
        record = configuration_record({key: value for key, value in cfg.items() if key != '_base_dir'})
        cfg = self.effective_config(cfg)
        cfg['_source_configuration_record'] = record
        return cfg

    def __init__(self, episode_json: str, *args, case_log_path: Optional[str] = None, **kwargs):
        super().__init__(episode_json, *args, **kwargs)
        self.case_log_path = case_log_path

    def world_kwargs(self, ctx, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return {'markers': cfg.get('markers') or {}}

    def manager_kwargs(self) -> Dict[str, Any]:
        return {'case_log_path': self.case_log_path}

    def characters_manifest_data(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """The scene's cast is keyed by person (``MAN``, ``WOMAN``, ``CHILD``: `case_scene.install_cast`); an
        episode names its roles (``P1``, ``P2``) and says who plays each (``characters.<role>.cast``), so the
        director gets a manifest keyed by role."""
        return cast_manifest_for(super().characters_manifest_data(cfg), cfg)


def cast_manifest_for(manifest: Mapping[str, Any], cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """`manifest` with its ``characters`` re-keyed by the episode's roles (``characters.<role>.cast``;
    a role without ``cast`` keeps its own key)."""
    out = dict(manifest)
    people = dict(manifest.get('characters') or {})
    chars = {}
    for role, spec in dict(cfg.get('characters') or {}).items():
        if str(role).startswith('_') or not isinstance(spec, Mapping):
            continue
        person = str(spec.get('cast', role))
        if person not in people:
            raise KeyError(f'characters.{role}: cast {person!r} is not in the scene cast {sorted(people)}')
        chars[role] = dict(people[person])
    out['characters'] = chars
    return out


def _rigid_props(context) -> Dict[str, Any]:
    """All-magic mode: the original rigid props loaded in place of their soft conversions (`manipulation.demo.
    episode_scene`), for the episode record; nothing when the scene had none."""
    record = getattr(getattr(context, 'args', None), '_hera_all_magic_rigid_props', None)
    return {'all_magic_rigid_props': record} if record else {}
