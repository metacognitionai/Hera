"""Assemble a scenario episode on the shared case demo from its episode JSON (DESIGN §7, generic).

An episode is data (the episode JSON, DESIGN §4) plus the asset manifests it references; nothing
in here knows a scene, a character or an object by name. Two pieces:

* `EpisodeRuntimeFactory` — the `CaseDefinition.runtime` callable. `DemoContext` calls it once its
  registries, grasp manager and scheduler exist, before the first control step, and it wires:

  - `characters.CharacterDirector.from_episode` (prefix = the runtime scene root) and
    `director.filter_contacts` with the embodiment's end-effector links (a handover must not shove
    a kinematic capsule into the gripper; done here, before the episode's first physics step);
  - `scenario.perception.VisibilityTracker` over the robot cameras named by the embodiment
    (`EmbodimentSpec.cameras`, default roles head + gripper; `CameraModel.from_usd` with the pixel
    resolution of the robot's sensor config), with the robot ignored by its rays and the gripper
    approach path (hand body origin -> tool point) for the through-panel check; recognition
    thresholds from the episode JSON's optional ``perception`` block (`perception_options`), then
    the factory's `tracker_options`;
  - `scenario.containers.ContainerManager` (transport mode from the JSON unless overridden; interiors
    from the props manifest when it gives them);
  - the handover manager for the selected mode with the episode's handover range (tool point -> receive
    point, `geometry.receive_point`; `handover.handover_range`, one default
    `DEFAULT_HANDOVER_RANGE_M`, written back into the config the `ScenarioManager` reads so the two
    can never disagree), the task recipients as expected recipients, and
    `accept=manager.handover_veto` so an operator key and a policy action follow the same rules;
  - `GraspManager.access_check = chain_access_checks(tracker, containers, handover)`;
  - `ScenarioManager(config, world=EpisodeWorldAdapter(ctx, director, tracker, containers, handover,
    robot_radius_m=<the robot's footprint radius>), profile, event_log=PrivilegedEventLog(ctx.event_log),
    outbox_path)`.

  Every record of the episode runtime (manager, characters, tracker, containers, handover) goes
  through one `PrivilegedEventLog`: kept in the demo's log (memory + JSONL) marked
  ``privileged: True`` (MECH §1 / §5: occupancy, character moves, knock reasons, utterance ids and
  tasks are not narrated; the operator reads requests in the panel inbox, the policy-facing
  outbox). The demo's episode console shows policy-safe kinds only unless ``--verbose-events``;
  ``echo_privileged=False`` keeps them off any echoing log.

  Per control step `ScenarioManager.update` already advances everything, in this order: the
  director (`world.update_characters`), then the tracker, containers and handover
  (`world.update_components`), then the story, occupancy, dialogue, tasks and evaluator. Nothing
  here updates them a second time.

* CaseDefinition helpers: `episode_start_pose`, `episode_appliance_config`, `expected_recipients`,
  `robot_footprint_radius`, `check_robot_speed_budget`, `perception_options`,
  `zone_spots` + `surface_spot_target` (V sets the held object on the nearest free spot of a
  delivery zone) and `container_slot_target` (V puts the held item into a container's free slot,
  only while it is held over that container).

Imports of the simulator-facing packages are deferred to call time, so the module imports before
SimulationApp (and in simulator-free tests).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core import assets
from .manager import DemoWorldAdapter, ScenarioManager, load_episode_config

DEFAULT_CAMERA_ROLES = ('head', 'gripper')  # perception cameras (EmbodimentSpec.cameras roles)
#: `VisibilityTracker` keywords an episode JSON ``perception`` block may set (others raise: a typo
#: must not fall back to the defaults silently); ``cameras: {role: {...}}`` sets per-camera values.
PERCEPTION_KEYS = ('interval_s', 'samples_per_object', 'min_visible_points', 'min_visible_fraction', 'min_extent_px',
                   'max_recognition_distance_m', 'hit_epsilon', 'max_range_m', 'require_known', 'access_targets')
CAMERA_KEYS = ('recognition_range_m', 'resolution')


# ----------------------------------------------------------------------
# episode JSON -> CaseDefinition fields
# ----------------------------------------------------------------------

def episode_start_pose(cfg: Mapping[str, Any]) -> Tuple[float, float, float]:
    """(x, y, yaw_deg) of the robot start: ``robot.start`` names a marker (or is a pose dict)."""
    start = dict(cfg.get('robot') or {}).get('start', 'robot_start')
    marker = cfg['markers'][start] if isinstance(start, str) else start
    return float(marker['xy'][0]), float(marker['xy'][1]), float(marker.get('yaw_deg', 0.0))


def episode_appliance_config(cfg: Mapping[str, Any]) -> Dict[str, dict]:
    """The JSON ``appliances`` block as `CaseDefinition.appliance_config` (comment keys dropped; the
    unit-suffixed spellings are what `ApplianceRegistry(config=...)` validates against the joint)."""
    return {k: dict(v) for k, v in dict(cfg.get('appliances') or {}).items()
            if not str(k).startswith('_') and isinstance(v, Mapping)}


def expected_recipients(cfg: Mapping[str, Any]) -> Dict[str, str]:
    """{object id: person} for every handover task: its accepted objects and its substitutes."""
    out: Dict[str, str] = {}
    for tid, task in dict(cfg.get('tasks') or {}).items():
        if not isinstance(task, Mapping) or str(tid).startswith('_'):
            continue
        goal = dict(task.get('goal') or {})
        if goal.get('type', task.get('kind')) != 'handover':
            continue
        person = goal.get('recipient', task.get('recipient'))
        objects = list(goal.get('accepted_objects') or task.get('objects') or [])
        substitutes = goal.get('substitutes', task.get('substitutes')) or {}
        objects += list(substitutes) if isinstance(substitutes, Mapping) else list(substitutes)
        for obj in objects:
            out.setdefault(str(obj), str(person))
    return out


def robot_footprint_radius(cfg: Mapping[str, Any], embodiment=None, robot_config=None) -> float:
    """Radius (m) of the robot base about its origin, the blocker the characters yield to.

    First the robot's own value (``footprint_radius_m`` on the embodiment spec or the robot config,
    when they declare one), else the episode JSON's ``robot.footprint``: ``swept_radius_m`` /
    ``swept_radius_stowed_m`` / ``radius_m``, else the farthest corner of its ``base_x`` x ``base_y``
    rectangle (Stretch: x [-0.2865, 0.0585], y [-0.1805, 0.1815] -> 0.339 m, the build report's
    footprint_radius_about_base_origin_m 0.3392). No silent default: a robot-specific constant in the
    generic runtime is how 0.34 m would have been applied to any robot."""
    for source in (embodiment, robot_config):
        value = getattr(source, 'footprint_radius_m', None) if source is not None else None
        if value is not None:
            return float(value)
    footprint = dict(dict(cfg.get('robot') or {}).get('footprint') or {})
    for key in ('swept_radius_m', 'swept_radius_stowed_m', 'radius_m'):
        if footprint.get(key) is not None:
            return float(footprint[key])
    if footprint.get('base_x') and footprint.get('base_y'):
        xs = [float(v) for v in footprint['base_x']]
        ys = [float(v) for v in footprint['base_y']]
        return float(max(math.hypot(x, y) for x in xs for y in ys))
    raise ValueError('robot footprint radius unknown: give EpisodeRuntimeFactory(robot_radius_m=...), '
                     "the embodiment's footprint_radius_m, or robot.footprint in the episode JSON")


def check_robot_speed_budget(cfg: Mapping[str, Any], robot_config=None) -> Optional[float]:
    """Reject a robot whose base speed cap breaks the episode's timing budget: at more than
    ``calibration.timing_budget.max_robot_speed_for_margin_mps`` (the preflight's break-even, 0.55 m/s
    on kujiale_0228) the robot could reach the occupied doorway before P2 is inside with the door
    closed, so the story would not happen as written. Returns the budget (None when the episode or the
    robot gives none)."""
    budget = dict(dict(cfg.get('calibration') or {}).get('timing_budget') or {}).get('max_robot_speed_for_margin_mps')
    cap = getattr(robot_config, 'max_base_speed', None) if robot_config is not None else None
    if budget is None or cap is None:
        return None if budget is None else float(budget)
    if float(cap) > float(budget) + 1e-9:
        raise ValueError(f'robot max_base_speed {float(cap):.3f} m/s exceeds the episode timing budget '
                         f'{float(budget):.3f} m/s (calibration.timing_budget.max_robot_speed_for_margin_mps)')
    return float(budget)


def check_arm_axis(cfg: Mapping[str, Any], embodiment=None) -> Optional[Tuple[float, float]]:
    """One source for the arm axis (eval-modes review R14): the embodiment's ``arm_axis_xy`` and the
    episode's ``robot.footprint.arm_axis_xy`` (the occupancy sweep check and the knock gesture's
    facing axis read it) must agree when both are given. Returns the axis in use (None: none given)."""
    spec_axis = getattr(embodiment, 'arm_axis_xy', None) if embodiment is not None else None
    json_axis = dict(dict(cfg.get('robot') or {}).get('footprint') or {}).get('arm_axis_xy')
    if spec_axis is None or json_axis is None:
        return None if spec_axis is None and json_axis is None else tuple(float(v) for v in (spec_axis or json_axis))
    a = np.asarray(spec_axis, dtype=float)
    b = np.asarray(json_axis, dtype=float)
    if float(np.linalg.norm(a)) < 1e-9 or float(np.linalg.norm(b)) < 1e-9 or \
            float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))) < 1.0 - 1e-6:
        raise ValueError(f'robot.footprint.arm_axis_xy {list(json_axis)} disagrees with the embodiment '
                         f'{getattr(embodiment, "name", "?")!r} arm_axis_xy {list(spec_axis)}')
    return float(a[0]), float(a[1])


def perception_options(cfg: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """(tracker keywords, {camera role: CameraModel keywords}) from the episode JSON's optional
    ``perception`` block, e.g. ``{"min_extent_px": 24, "max_recognition_distance_m": 3.5,
    "cameras": {"gripper": {"recognition_range_m": 1.5}}}``. ``_``-prefixed keys are comments;
    unknown keys raise ValueError."""
    block = dict(cfg.get('perception') or {})
    tracker: Dict[str, Any] = {}
    cameras: Dict[str, Dict[str, Any]] = {}
    for key, value in block.items():
        if str(key).startswith('_'):
            continue
        if key == 'cameras':
            for role, spec in dict(value or {}).items():
                if str(role).startswith('_'):
                    continue
                spec = {k: v for k, v in dict(spec or {}).items() if not str(k).startswith('_')}
                bad = sorted(set(spec) - set(CAMERA_KEYS))
                if bad:
                    raise ValueError(f'perception.cameras.{role}: unknown keys {bad} (allowed {CAMERA_KEYS})')
                cameras[str(role)] = spec
            continue
        if key not in PERCEPTION_KEYS:
            raise ValueError(f'perception: unknown key {key!r} (allowed {PERCEPTION_KEYS} and cameras)')
        tracker[key] = value
    return tracker, cameras


def unify_handover_range(cfg: Dict[str, Any]) -> float:
    """Resolve ``social.handover_range_m`` once (the JSON value, else
    `scenario.handover.DEFAULT_HANDOVER_RANGE_M`) and write it back into `cfg`, so the
    `ScenarioManager` built from `cfg` (who may receive) reads exactly the range the
    `HandoverManager` enforces (who takes it), whatever either class defaults to (finding R11:
    1.0 m vs 0.6 m when the key was missing). Returns the range."""
    from .handover import handover_range

    social = dict(cfg.get('social') or {})
    social['handover_range_m'] = handover_range(social)
    cfg['social'] = social
    return float(social['handover_range_m'])


def sensor_resolution(robot_config, sensor_name: str) -> Optional[Tuple[int, int]]:
    """Look up the (width, height) of `sensor_name` in `RobotCfg.sensors`, or return None."""
    for sensor in list(getattr(robot_config, 'sensors', None) or []):
        names = {getattr(sensor, 'name', None), str(getattr(sensor, 'prim_path', '') or '').rsplit('/', 1)[-1]}
        resolution = getattr(sensor, 'resolution', None)
        if sensor_name in names and resolution is not None:
            return tuple(int(v) for v in resolution)
    return None


class PrivilegedEventLog:
    """`EventLog` view for the episode runtime's records (module docstring; MECH §1, §5).

    `log(event, **data)` forwards to the demo's `base` log with ``privileged: True`` added, so the
    memory list and the JSONL file keep everything and any console filter can tell the story's
    records from the operator's own. Console echo (`echo`):

    * None (default) — the base log decides. `manipulation.demo` gives an episode a
      `ConsoleFilteredEventLog` (policy-safe kinds only) unless ``--verbose-events`` asks for
      everything, so the story stays off the operator console by default and shows when debugging;
    * False — never echo these records, even on an echoing base log (its echo is switched off for
      that one record, so the demo's own records keep echoing);
    * True — forward unchanged (same as None; kept for symmetry with the factory flag).

    Other attributes (``entries``, ``current_sim_time``, ``advance`` ...) are the base log's."""

    MARK = 'privileged'

    def __init__(self, base, echo: Optional[bool] = None):
        self.base = base
        self.echo = None if echo is None else bool(echo)

    def log(self, event: str, **data):
        data.setdefault(self.MARK, True)
        base = self.base
        if self.echo is not False or not getattr(base, '_echo', False):
            return base.log(event, **data)
        base._echo = False  # this record only: the demo's own records keep echoing
        try:
            return base.log(event, **data)
        finally:
            base._echo = True

    @property
    def entries(self):
        return getattr(self.base, 'entries', [])

    def __getattr__(self, name):
        if name.startswith('__') or name in ('base', 'echo'):
            raise AttributeError(name)
        return getattr(self.base, name)


def zone_spots(zone_cfg: Mapping[str, Any], inset_m: float = 0.06, spacing_m: float = 0.10,
               top_z: Optional[float] = None) -> List[Tuple[float, float, float]]:
    """A grid of set-down spots (x, y, support-top z) inside an axis-aligned zone ``{"aabb": ...,
    "top_z": z}``, `inset_m` from its edges and about `spacing_m` apart (at least one: the centre)."""
    (x0, y0), (x1, y1) = zone_cfg['aabb']
    z = float(zone_cfg.get('top_z') if top_z is None else top_z)

    def axis(a, b):
        lo, hi = a + inset_m, b - inset_m
        if hi <= lo:
            return [(a + b) / 2.0]
        n = max(1, int(round((hi - lo) / spacing_m)) + 1)
        return list(np.linspace(lo, hi, n))

    return [(float(x), float(y), z) for y in axis(y0, y1) for x in axis(x0, x1)]


def carried_ids(ctx, held: Optional[str]) -> set:
    """Objects carried by the held one: their origin (bottom centre) inside its footprint (+1 cm) and no lower than
    its underside - a caddy's contents, a vase on a carried book. A spot's free test must not count them: the comb in
    the held caddy's middle slot made the spot under the caddy "taken" and the caddy landed on the next grid spot,
    10 cm off its planned place (H01@kujiale_0228)."""
    if held is None:
        return set()
    try:
        low, high = (np.asarray(v, dtype=float) for v in ctx.registry.bbox(held))
    except Exception:  # noqa: BLE001 - no bounding box (an absent object)
        return set()
    out = set()
    for oid in ctx.registry.dynamic_ids():
        if oid == held:
            continue
        p = np.asarray(ctx.registry.position(oid), dtype=float)
        if (low[0] - 0.01 <= p[0] <= high[0] + 0.01 and low[1] - 0.01 <= p[1] <= high[1] + 0.01
                and p[2] >= low[2] - 0.01):
            out.add(oid)
    return out


def surface_spot_target(name: str, spots: Sequence[Sequence[float]], clearance_m: float = 0.003,
                        free_radius_m: float = 0.05, description: str = '', drop_m: float = 0.0):
    """Read-only nearest free surface spot for planning; never moves an object.

    The caller must position the arm and open the fingers through normal control.
    ``drop_m`` bounds the allowed physical release height above that spot.
    """
    from ..manipulation.demo import DeliverTarget

    spots = [np.asarray(s, dtype=float) for s in spots]

    def free_spots(ctx):
        held = ctx.grasp.held_object_id
        carried = carried_ids(ctx, held)
        others = []
        for oid in ctx.registry.dynamic_ids():
            if oid == held or oid in carried:
                continue
            p = np.asarray(ctx.registry.position(oid), dtype=float)
            others.append(p)
        out = []
        for s in spots:
            near = any(abs(p[2] - s[2]) < 0.10 and math.hypot(p[0] - s[0], p[1] - s[1]) < free_radius_m for p in others)
            if not near:
                out.append(s)
        return out

    def position(ctx):
        held = ctx.grasp.held_object_id
        options = free_spots(ctx)
        if not options or held is None:
            return None
        here = np.asarray(ctx.registry.position(held), dtype=float)
        best = min(options, key=lambda s: float(np.linalg.norm(s[:2] - here[:2])))
        return best + np.array([0.0, 0.0, clearance_m])

    return DeliverTarget(name, position, None, description or f'nearest free spot of {name} (physical release)',
                         drop_m=float(drop_m))


def container_slot_target(name: str, container_id: str, slot_assignment: Optional[Mapping[str, str]] = None,
                          margin_m: float = 0.02, description: str = ''):
    """Container target that requests finger opening at the current object pose.

    The object must already be over the interior; no slot placement is performed.
    Membership is observed only after settling. Slot assignments are planning metadata.
    All-magic mode needs no arm positioning: the target applies without the object held over the
    container, and the magic slot placement is gated by the slot's operable area instead.
    """
    from ..manipulation.demo import DeliverTarget
    from ..manipulation.manipulation_mode import is_all_magic

    assignment = dict(slot_assignment or {})

    def containers(ctx):
        return getattr(getattr(ctx.runtime, 'world', None), 'containers', None)

    def applies(ctx):
        manager, held = containers(ctx), ctx.grasp.held_object_id
        if manager is None or held is None or held == container_id or manager.is_container(held):
            return False
        return is_all_magic(ctx) or manager.is_over(container_id, held, margin=margin_m)

    def position(ctx):
        manager, held = containers(ctx), ctx.grasp.held_object_id
        if manager is None or held is None:
            return None
        targets = manager.slot_targets(container_id)
        available = [t for t in targets if t['occupied_by'] in (None, held)]
        assigned = next((t for t in available if t['slot'] == assignment.get(held)), None)
        if assigned is not None:
            return np.asarray(assigned['position'], dtype=float)
        if targets:
            # deliver() ranks against the held underside, not its elevated body origin.
            # Slot positions are live world-floor references, unlike the box centre.
            bounds = getattr(ctx.registry, 'surface_bounds', ctx.registry.bbox)
            low, high = (np.asarray(v, dtype=float) for v in bounds(held))
            here = np.r_[(low[:2] + high[:2]) / 2., low[2]]
            # A full container may still permit a physical release onto its contents.
            # Ranking must not add an admission rule; place() retains that decision.
            target = min(available or targets,
                         key=lambda t: float(np.linalg.norm(np.asarray(t['position']) - here)))
            return np.asarray(target['position'], dtype=float)
        # Without an authored slot floor, still compare underside with underside.
        low, high = ctx.registry.bbox(container_id)
        low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        return np.r_[(low[:2] + high[:2]) / 2., low[2]]

    def place(ctx):
        manager, held = containers(ctx), ctx.grasp.held_object_id
        slot = assignment.get(held)
        if slot is not None:
            taken = {t['slot']: t['occupied_by'] for t in manager.slot_targets(container_id)}
            if taken.get(slot) not in (None, held):
                slot = None
        return manager.place_into(container_id=container_id, slot=slot, tag=f'deliver:{name}', over_margin=margin_m)

    return DeliverTarget(name, position, None, description or f'a free slot of {container_id} (held over it)',
                         applies=applies, place=place)


# ----------------------------------------------------------------------
# the runtime factory
# ----------------------------------------------------------------------

class EpisodeWorldAdapter(DemoWorldAdapter):
    """`DemoWorldAdapter` that also moves the characters' privileged events (stand-up, seated,
    yield, arrival ...) from the director into the episode's privileged log (`event_log`, default a
    `PrivilegedEventLog` over the demo's log) every update."""

    def __init__(self, ctx, *args, event_log=None, **kwargs):
        super().__init__(ctx, *args, **kwargs)
        self.event_log = event_log if event_log is not None else PrivilegedEventLog(ctx.event_log)

    def update_characters(self, sim_time, dt):
        super().update_characters(sim_time, dt)
        drain = getattr(self.director, 'drain_events', None)
        if callable(drain):
            for event in drain() or ():
                self.event_log.log('character_event', **{k: v for k, v in event.items() if k != 'event'},
                                   character_event=event.get('event'))


class EpisodeScenarioManager(ScenarioManager):
    """`ScenarioManager` that keeps its components reachable (`components`) and writes the
    privileged `summary()` next to the outbox when the demo closes (`summary_path`)."""

    components: Dict[str, Any]
    summary_path: Optional[str] = None

    def close(self, ctx) -> None:
        super().close(ctx)
        if self.summary_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.summary_path)), exist_ok=True)
            with open(self.summary_path, 'w', encoding='utf-8') as f:
                json.dump({'summary': self.summary(), 'status': self.status()}, f, indent=1, default=str)


def _suffixed(path: Optional[str], marker: str, old: str, new: str) -> Optional[str]:
    """`path` with the run suffix `old` before `marker` (``_outbox.jsonl``) replaced by `new`."""
    if not path or not str(path).endswith(marker):
        return path
    stem = str(path)[:-len(marker)]
    if old and stem.endswith(old):
        stem = stem[:-len(old)]
    return stem + new + marker


class EpisodeRuntimeFactory:
    """`CaseDefinition.runtime` for an episode JSON (module docstring). `profile` / `transport_mode`
    override the JSON's defaults; `outbox_path` / `summary_path` are where the policy-facing outbox
    and the privileged summary go; `characters_manifest` / `clips_root` / `props_manifest` default to
    the manifests of the JSON's HERA scene folder (`assets.episode_scene_dir`, `assets.scene_manifest_paths`:
    ``objects/characters/manifest.json``, whose folder is the clip root, ``objects/props_manifest.json``);
    `scene_dir` names that folder explicitly (a JSON outside ``<scene_id>/episodes/``, or a test's stand-in).
    `robot_radius_m` overrides `robot_footprint_radius`; `tracker_options` override the JSON's
    ``perception`` block; `echo_privileged` is `PrivilegedEventLog`'s `echo` (None: the demo's log
    decides; False: never echo the runtime's records).

    Evaluation modes (eval-modes design §7, §9): `skill` runs a skill sub-episode of the JSON (its preset at
    every reset, its success and horizon), `social_mode` / `auto_ack` write `scenario.modes.mode_overrides`
    (None: the JSON's). `place_base=False` keeps the spawn pose when the operator overrode the start.
    `path_suffix` is the run suffix already in the outbox / summary file names (`scenario.skills.run_suffix`);
    `reconfigure` switches skill / mode / auto-ack on the booted world and renames the files accordingly.
    `public_info()` reads the policy-facing mode description and the harness's skill list without booting.

    Subclasses choose the world adapter and the manager (`world_class`, `manager_class`) and add their
    keywords (`world_kwargs`, `manager_kwargs`); `scenario.case_runtime.CaseRuntimeFactory` (the blueprint
    cases) does."""

    world_class = EpisodeWorldAdapter
    manager_class = EpisodeScenarioManager

    def world_kwargs(self, ctx, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Extra keyword arguments for `world_class` (none for the episode adapter)."""
        return {}

    def manager_kwargs(self) -> Dict[str, Any]:
        """Extra keyword arguments for `manager_class` (none for the episode manager)."""
        return {}

    def characters_manifest_data(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """The characters manifest the director is built from (the scene's file, as it is)."""
        return json.loads(self.characters_manifest.read_text())

    def __init__(self, episode_json: str, profile: Optional[str] = None, transport_mode: Optional[str] = None,
                 outbox_path: Optional[str] = None, summary_path: Optional[str] = None,
                 characters_manifest: Optional[str] = None, clips_root: Optional[str] = None,
                 props_manifest: Optional[str] = None, camera_roles: Sequence[str] = DEFAULT_CAMERA_ROLES,
                 handover_mode: str = 'physical', tracker_options: Optional[Mapping[str, Any]] = None,
                 robot_radius_m: Optional[float] = None, overrides: Optional[Mapping[str, Any]] = None,
                 echo_privileged: Optional[bool] = None, skill: Optional[str] = None, social_mode: Any = None,
                 auto_ack: Any = None, place_base: bool = True, path_suffix: str = '',
                 scene_dir: Optional[str] = None):
        self.episode_json = str(episode_json)
        self.profile = profile
        self.transport_mode = transport_mode
        self.outbox_path = outbox_path
        self.summary_path = summary_path
        self.skill = None if skill in (None, '') else str(skill)
        self.social_mode = social_mode
        self.auto_ack = auto_ack
        self.place_base = bool(place_base)
        self.path_suffix = str(path_suffix or '')
        self.spawn_pose: Optional[Tuple[float, float, float]] = None  # the case's start (x, y, yaw_deg), build_case sets it
        self._assembled: Optional[Dict[str, Any]] = None
        if scene_dir is None and not (characters_manifest and props_manifest):
            scene_dir = assets.episode_scene_dir(self.episode_json)
        self.scene_dir = None if scene_dir is None else Path(scene_dir)
        manifests = assets.scene_manifest_paths(self.scene_dir) if self.scene_dir is not None else {}
        self.characters_manifest = Path(characters_manifest or manifests['characters'])
        self.clips_root = Path(clips_root or self.characters_manifest.parent)
        self.props_manifest = Path(props_manifest or manifests['props'])
        self.camera_roles = tuple(camera_roles)
        self.handover_mode = handover_mode
        self.tracker_options = dict(tracker_options or {})
        self.robot_radius_m = None if robot_radius_m is None else float(robot_radius_m)  # None: the robot's own
        self.overrides = dict(overrides or {})
        self.echo_privileged = echo_privileged  # None: the demo's log decides (PrivilegedEventLog)
        self.manager: Optional[EpisodeScenarioManager] = None

    # -- configuration ------------------------------------------------------
    def config(self) -> Dict[str, Any]:
        """The episode config of this run: the JSON, the explicit `overrides`, then the social-mode /
        auto-ack patch (`mode_overrides`) and the transport mode. A skill's own (whitelisted) patch is
        applied by the `ScenarioManager`."""
        return self.effective_config(self.loaded_config())

    def loaded_config(self) -> Dict[str, Any]:
        """The episode inputs as loaded: the JSON, the explicit `overrides` and the mode patch, before the
        transport normalization (`effective_config`). Provenance records this form."""
        from .manager import deep_merge
        from .modes import mode_overrides

        cfg = load_episode_config(self.episode_json)
        if self.overrides:
            cfg = deep_merge(cfg, self.overrides)
        patch = mode_overrides(self.social_mode, self.auto_ack)
        if patch:
            cfg = deep_merge(cfg, patch)
        return cfg

    def effective_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """The loaded inputs with the transport mode normalized (in place) and the skill checked."""
        if self.transport_mode:
            if self.transport_mode != 'physical':
                raise ValueError('Only physical transport can be selected for a new run')
            cfg['transport_mode'] = self.transport_mode
        elif cfg.get('transport_mode') in ('native', 'supported_contents'):
            # Existing episode data describes the retired assisted transport.
            # Keep its provenance, but never create the old content attachments.
            cfg['_legacy_transport_mode'] = cfg['transport_mode']
            cfg['transport_mode'] = 'physical'
        else:
            cfg.setdefault('transport_mode', 'physical')
        if self.skill is not None:
            from .skills import get_skill

            get_skill(cfg, self.skill)  # fail early on an unknown skill
        return cfg

    def run_suffix(self) -> str:
        from .skills import run_suffix

        return run_suffix(self.skill, self.social_mode)

    def public_info(self) -> Dict[str, Any]:
        """Without booting: the policy-facing ``episode_mode`` (`scenario.modes.public_mode_spec` plus the
        active skill's instruction and horizon only) and, for the harness only (``--list-skills``, never the
        policy: review R4b), the episode's skills with their descriptions."""
        from .modes import public_mode_spec
        from .skills import load_skills

        cfg = self.config()
        skills = load_skills(cfg)
        mode = public_mode_spec(cfg)
        mode['skill'] = skills[self.skill].policy_info() if self.skill is not None else None
        return {'episode_mode': mode, 'skills': [spec.public_info() for spec in skills.values()]}

    def container_interiors(self, *, stage=None, registry=None) -> Dict[str, dict]:
        """Use composed asset interiors, with the original manifest as fallback.

        A pre-authored physical asset variant can have a different real support
        footprint. Reading its metadata avoids applying a stale manifest's
        dimensions; the complete-item containment predicate stays unchanged.
        """
        if (stage is None) != (registry is None):
            raise ValueError('Container asset metadata needs both stage and registry')
        props = (json.loads(self.props_manifest.read_text()).get('props', {})
                 if self.props_manifest.exists() else {})
        out = {}
        for pid, entry in props.items():
            interior = entry.get('interior_local') if isinstance(entry, Mapping) else None
            if interior:
                out[pid] = {'low': list(interior['min'][:2]), 'high': list(interior['max'][:2]),
                            'floor_z': float(interior['min'][2])}
        if stage is not None:
            for pid, obj in registry.objects.items():
                prim = stage.GetPrimAtPath(obj.anchor_path())
                values = []
                for name in ('hera:interior_min', 'hera:interior_max'):
                    attribute = prim.GetAttribute(name)
                    values.append(attribute.Get() if attribute else None)
                if all(value is None for value in values):
                    continue
                if any(value is None for value in values):
                    raise ValueError(f'{pid}: incomplete authored container interior')
                low, high = (np.asarray(value, dtype=float) for value in values)
                if (low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all()
                        or np.any(high <= low)):
                    raise ValueError(f'{pid}: invalid authored container interior')
                out[pid] = {'low': low[:2].tolist(), 'high': high[:2].tolist(), 'floor_z': float(low[2])}
        return out

    # -- the factory ----------------------------------------------------------
    def __call__(self, ctx) -> EpisodeScenarioManager:
        from pxr import Gf

        from ..characters import CharacterDirector
        from ..manipulation.semantics import world_transform
        from ..manipulation.teleop import find_camera_prims
        from .containers import ContainerManager
        from .geometry import PhysxRaycaster
        from .handover import MAGIC_HANDOVER_MODES, AllMagicHandoverManager, HandoverManager
        from .perception import CameraModel, VisibilityTracker, chain_access_checks
        from ..manipulation.manipulation_mode import ALL_MAGIC, is_all_magic

        cfg = self.config()
        check_robot_speed_budget(cfg, getattr(ctx.robot, 'config', None))
        check_arm_axis(cfg, getattr(ctx, 'embodiment', None))
        stage = ctx.stage
        log = PrivilegedEventLog(ctx.event_log, echo=self.echo_privileged)
        manifest = self.characters_manifest_data(cfg)
        director = CharacterDirector.from_episode(stage, cfg, manifest, str(self.clips_root), prefix=ctx.scene_root)
        eef_links = list(ctx.grasp.eef_contact_prims)

        robot_root = ctx.robot.config.prim_path
        names = {role: ctx.embodiment.cameras[role] for role in self.camera_roles if role in ctx.embodiment.cameras}
        found = find_camera_prims(stage, robot_root, names)
        tracker_cfg, camera_cfg = perception_options(cfg)
        cameras = []
        for role in names:
            if role not in found:
                continue
            spec = dict(camera_cfg.get(role) or {})
            resolution = spec.get('resolution') or sensor_resolution(ctx.robot.config, names[role])
            cameras.append(CameraModel.from_usd(stage, found[role], name=names[role], resolution=resolution,
                                                recognition_range_m=spec.get('recognition_range_m')))
        missing = sorted(set(names) - set(found))
        raycaster = PhysxRaycaster()
        eef_body = ctx.eef_body_path

        def approach_path():
            origin = np.array(world_transform(stage.GetPrimAtPath(eef_body)).Transform(Gf.Vec3d(0, 0, 0)))
            return [origin, np.asarray(ctx.grasp.eef_position(), dtype=float)]

        options = dict(ignore_prefixes=tuple(dict.fromkeys((robot_root, ctx.robot_prim_path))), event_log=log,
                       held_object=lambda: ctx.grasp.held_object_id, tool_point=ctx.grasp.eef_position,
                       approach_path=approach_path)
        options.update(tracker_cfg)
        options.update(self.tracker_options)
        tracker = VisibilityTracker(cameras, raycaster, ctx.registry, **options)
        if cfg.get('_legacy_transport_mode'):
            log.log('transport_mode_migrated', previous=cfg['_legacy_transport_mode'], effective='physical')
        magic = is_all_magic(ctx)
        if magic:  # b0e3d930: magic slot placement, and supported-contents transport where the episode declares it
            from .all_magic_containers import SUPPORTED_CONTENTS, AllMagicContainerManager

            authored = self.transport_mode or self.loaded_config().get('transport_mode', SUPPORTED_CONTENTS)
            containers = AllMagicContainerManager(
                stage, ctx.registry, ctx.grasp, supported_contents=authored == SUPPORTED_CONTENTS, event_log=log,
                interiors=self.container_interiors(stage=stage, registry=ctx.registry))
        else:
            containers = ContainerManager(stage, ctx.registry, ctx.grasp, transport_mode=cfg.get('transport_mode', 'physical'),
                                          event_log=log, interiors=self.container_interiors(stage=stage, registry=ctx.registry))
        holder: Dict[str, EpisodeScenarioManager] = {}
        seats = director.seats

        def seat_provider():
            return {sid: {'xy': seat.hip_xy, 'occupant': seats.occupant(sid)} for sid, seat in seats.seats.items()}

        social = dict(cfg.get('social') or {})
        range_m = unify_handover_range(cfg)
        handover_class = AllMagicHandoverManager if magic else HandoverManager
        handover_mode = self.handover_mode
        if magic and handover_mode not in MAGIC_HANDOVER_MODES:
            handover_mode = 'follow'
        handover = handover_class(
            stage, ctx.registry, ctx.grasp, provider=director.pose, character_ids=list(director.controllers),
            range_m=range_m, mode=handover_mode, event_log=log,
            expected_recipients=expected_recipients(cfg), seat_provider=seat_provider,
            accept=lambda cid, oid: holder['manager'].handover_veto(cid, oid),
            measure_to=str(social.get('handover_to', 'receive')))
        access_check = tracker.access_check
        if magic:
            from .magic_workspace_access import MagicWorkspaceAccess
            def carried_ids(oid):
                members = containers.members(oid) if containers.supported_contents and containers.is_container(oid) else []
                return [oid, *members]
            ctx.grasp.workspace_access = MagicWorkspaceAccess(tracker, ctx.grasp, event_log=log, carried_ids=carried_ids)
            access_check = ctx.grasp.workspace_access.access_check
        ctx.grasp.access_check = chain_access_checks(access_check, containers.access_check, handover.access_check)
        robot_radius = self.robot_radius_m if self.robot_radius_m is not None else \
            robot_footprint_radius(cfg, getattr(ctx, 'embodiment', None), getattr(ctx.robot, 'config', None))
        world = self.world_class(ctx, director=director, perception=tracker, containers=containers, handover=handover,
                                 raycaster=raycaster, robot_radius_m=robot_radius, event_log=log,
                                 **self.world_kwargs(ctx, cfg))
        manager = self._manager(cfg, world, log, holder)
        manager.components = {'director': director, 'perception': tracker, 'containers': containers, 'handover': handover,
                              'cameras': {c.name: c.prim_path for c in cameras}}
        self._assembled = {'world': world, 'log': log, 'holder': holder, 'components': manager.components}
        log.log('episode_runtime_assembled', episode=cfg.get('episode'), profile=manager.profile_name,
                transport_mode=containers.transport_mode, characters=list(director.controllers),
                perception_cameras=manager.components['cameras'], missing_cameras=missing,
                capsule_filter_targets=[], handover_range_m=handover.range_m, handover_measure_to=handover.measure_to,
                expected_recipients=handover.expected_recipients, outbox=self.outbox_path, robot_radius_m=robot_radius,
                recognition=tracker.recognition_criteria(),
                camera_models={c.name: {'resolution': list(c.resolution), 'hfov_deg': round(c.hfov_deg, 2),
                                        'vfov_deg': round(c.vfov_deg, 2), 'recognition_range_m': c.recognition_range_m}
                               for c in cameras},
                **({'skill': self.skill} if self.skill is not None else {}),
                **({'social_mode': self.social_mode} if self.social_mode is not None else {}),
                **({'manipulation_mode': ALL_MAGIC, 'handover_mode': handover.mode,
                    'container_transport': 'supported_contents' if containers.supported_contents else 'physical'}
                   if magic else {}))
        return manager

    def _manager(self, cfg: Dict[str, Any], world, log, holder) -> 'EpisodeScenarioManager':
        suffix = self.run_suffix()
        start_pose = None
        if self.skill is None and self.spawn_pose is not None:
            home = episode_start_pose(cfg)
            if math.hypot(home[0] - self.spawn_pose[0], home[1] - self.spawn_pose[1]) > 1e-3 or \
                    abs(home[2] - self.spawn_pose[2]) > 1e-3:
                start_pose = home  # the full episode on a skill's boot: back to the episode's own start
        manager = self.manager_class(
            cfg, world=world, profile=self.profile, event_log=log,
            outbox_path=_suffixed(self.outbox_path, '_outbox.jsonl', self.path_suffix, suffix),
            skill=self.skill, place_base=self.place_base, start_pose=start_pose, **self.manager_kwargs())
        manager.summary_path = _suffixed(self.summary_path, '_summary.json', self.path_suffix, suffix)
        manager.requested_social_mode = self.social_mode
        manager.requested_auto_ack = self.auto_ack
        manager._rebuild = self.reconfigure
        holder['manager'] = manager
        self.manager = manager
        return manager

    def reconfigure(self, ctx, old_manager=None, skill: Optional[str] = None, social_mode: Any = None,
                    auto_ack: Any = None) -> 'EpisodeScenarioManager':
        """Switch skill / social mode / auto-ack on the booted world (design §7.1, review R6): write the old
        manager's summary, build a new `ScenarioManager` from the new config on the **same** world adapter
        and components (characters, perception, containers, handover; the HandoverManager's identity veto is
        re-bound to the new manager), set it up and install it as ``ctx.runtime``. The caller then resets the
        episode (`DemoContext.timeline_reset`), which applies the new skill's preset."""
        if self._assembled is None:
            raise RuntimeError('reconfigure before the runtime was assembled')
        old = old_manager if old_manager is not None else self.manager
        if old is not None:
            try:
                old.close(ctx)  # the finished run's summary file
            except Exception as exc:  # the switch must go on
                print(f'[runtime] summary of the previous run failed: {exc!r}', flush=True)
        self.skill = None if skill in (None, '') else str(skill)
        self.social_mode = social_mode
        self.auto_ack = auto_ack
        cfg = self.config()
        unify_handover_range(cfg)
        a = self._assembled
        manager = self._manager(cfg, a['world'], a['log'], a['holder'])
        manager.components = a['components']
        if getattr(old, 'skill', None) is not None or getattr(old, 'settle_appliances_on_reset', False) or \
                manager.start_pose is not None:
            # the full episode in a process that has run a skill: its resets let the appliances come to rest in
            # their initial states (review EM-10; `ScenarioManager.settle_appliances_on_reset`)
            manager.settle_appliances_on_reset = True
        manager.setup(ctx)
        if ctx is not None:
            ctx.runtime = manager
        a['log'].log('episode_runtime_reconfigured', episode=cfg.get('episode'), skill=self.skill,
                     social_mode=self.social_mode, auto_ack=self.auto_ack, outbox=manager.outbox.path)
        return manager
