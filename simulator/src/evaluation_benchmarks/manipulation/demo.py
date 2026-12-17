"""Shared teleop runtime for HERA injected-event case demos (Isaac Sim 6, any registered embodiment).

A case demo is a `CaseDefinition` (scene overlay, object root, pickable classes, start pose,
scripted dialogue, scheduled events, delivery targets, embodiment, optional episode runtime)
executed by `run_case_demo`. The runtime handles keyboard input, the operator panel, timeline
changes and event logging. It runs the `EventScheduler` against a privileged `WorldState` each
step and monitors fragile objects with `ObjectMonitor`.

In `all_magic`, the grasp joint determines the hold
and the appliance manager handles one-action door and drawer operations.

Embodiments (`robots.embodiment.EMBODIMENTS`, `CaseDefinition.embodiment` / `--embodiment`)
supply the robot config, the teleop session, the key mapping, the home posture, the grasp link
and the end-effector contact links. 'ridgeback_franka' (rooms 0003/0004) is the default.

Episode runtimes (`CaseDefinition.runtime`, a factory `ctx -> scenario.runtime.EpisodeRuntime`)
hook in at fixed points: `setup(ctx)` after `setup_events` and before the `demo_start` record,
`on_tick(ctx, state, fired)` right after the scheduler update, `reset(ctx)` inside
`reset_case_state` (after the scene restore and appliance reset, before the scheduler re-arms),
`close(ctx)` on shutdown; `status()` is merged into `DemoContext.status()`. Operator actions the
runtime `handles()` are routed to `runtime.act(ctx, action)`: a key or panel action string 'knock'
becomes `{'type': 'knock'}`, 'say:ask_entry' becomes `{'type': 'say', 'arg': 'ask_entry'}` (unless the
runtime handles the full string), a dict action is passed through; `runtime.operator_keys()` are
merged into the keyboard map (case keys win; movement keys are never rebound) and
`runtime.panel_actions()` become panel buttons. The panel's inbox shows the runtime's pending
messages; 'ack:<message_id>' acknowledges one.

With an episode runtime the teleop operator acts as the policy (MECH §1, §5), so by default the
console shows only what the robot is told or did itself: delivered inbox messages, action
acknowledgements and the operator's own control records. Story records (occupancy, character
moves, task issue, social outcomes, the case notes and operator hints) still go to the log file;
`--verbose-events` echoes them for debugging. In camera mode (T) the episode robot/episode actions
are dropped (`CaseDefinition.camera_mode_blocks_actions`) and the viewport switches to Kit's free
camera. Rooms 0003/0004 (no runtime) keep their console and camera-mode behaviour.

`create_context` builds the environment and returns a `DemoContext` that headless tests drive
with `ctx.tick(...)`; `run_case_demo` wraps it in the interactive loop.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core import initialization_profiles
from ..core.assets import REPO_ROOT as ROOT
from ..robots import head_optics
from ..robots.embodiment import (
    DEFAULT_EMBODIMENT, DEFAULT_HOME_STEPS, EMBODIMENTS, EmbodimentSpec, get_embodiment, link_path,
)
from . import hand_profile_evidence
from .articulation import ApplianceManager, ApplianceRegistry
from .backend import ManipulationBackend
from .events import EventLog, EventScheduler, ObjectMonitor, SceneRestore, WorldState, inject_slip
from .grasp import GraspManager, GraspResult
from .manipulation_mode import ALL_MAGIC, MANIPULATION_MODES, check_mode, is_all_magic
from .physics import validate_physical_objects
from .semantics import (
    DEFAULT_FRAGILE_CLASSES, DEFAULT_PICKABLE_CLASSES, DEFAULT_ROUND_CLASSES, DEFAULT_UPRIGHT_CLASSES,
    ObjectRegistry,
)
from .teleop import (
    DEFAULT_VIEWPORT_RESOLUTION, FREE_CAMERA_PATH, TeleopSession, find_camera_prims, logical_joint_state,
    viewport_resolution_for,
)

if TYPE_CHECKING:
    from .teleop import EventPanel, TeleopKeyboard, ViewportCameras


def __getattr__(name: str) -> Any:
    """Keep the original demo module's interactive exports available on demand."""
    if name in {'ChaseCamera', 'EventPanel', 'FollowCamera', 'RobotCameraWindow', 'TeleopKeyboard',
                'ViewportCameras', 'lock_viewport_cameras', 'merge_action_keys'}:
        from . import teleop

        return getattr(teleop, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


CASE_ACTIONS = {'G': 'grasp', 'R': 'release', 'B': 'put_back', 'V': 'deliver', 'N': 'operate', 'H': 'home_arm',
                'X': 'resync', 'T': 'toggle', 'ESCAPE': 'quit'}
HOME_ARM_STEPS = DEFAULT_HOME_STEPS  # 2 s at 120 Hz: the Ridgeback's timed return to its tucked home posture
# A measured homing (EmbodimentSpec.home_reached) ends after this many consecutive in-tolerance ticks.
HOME_SETTLE_TICKS = 3
KEY_HELP = """Keys: W/S A/D Q/E base; I/K J/L U/O tool; arrows pitch/yaw; Z/C roll; Shift fine.
G close physical fingers; R open; V release only over a container; B/N shortcuts removed;
H home the arm (joint-space, 2 s; escapes a straight-elbow stall); X resync; T camera mode;
Esc quit. Slip and event overrides are panel buttons only."""
CHASE_UPDATE_STEPS = 4  # chase camera refresh period (control steps)
# Colliders the chase camera may pass through (relative to the scene prim), the default of
# `CaseDefinition.chase_ignore_prefixes`: HERA's character placements (characters.controller places
# each character and its collider capsule under /Root/HERA/Characters), whose capsules would
# otherwise yank the view in whenever someone crosses behind the robot.
CHASE_IGNORE_PREFIXES = ('HERA/Characters',)
# Console echo of an episode case without --verbose-events: the operator's own control records only
# (the log file keeps everything). Delivered messages are printed from the inbox as policy-facing
# envelopes ('[message] ...'), action acknowledgements by the dispatcher ('[act] ...', '[grasp] ...').
POLICY_SAFE_ECHO_EVENTS = frozenset({
    'control_mode', 'viewport_camera', 'arm_home_requested', 'arm_home_reached', 'arm_home_timeout',
    'arm_target_resync', 'operator_action_ignored', 'isaac_space_key', 'demo_end',
})
# What still works in camera mode when the case blocks actions there: view, mode, timeline, debug
# status, message acknowledgements, quit, and the panel's injected-event overrides (fire:<event>, slip),
# which are operator tools rather than robot actions.
CAMERA_MODE_ACTIONS = frozenset({'quit', 'toggle', 'resume', 'status', 'slip'})
CAMERA_MODE_PREFIXES = ('camera:', 'view:', 'ack', 'fire:')
# Operator view actions (EmbodimentSpec.view_keys, panel 'View' section): toggles of how the operator
# watches, never robot actions, so they work paused and in camera mode. view:recenter has no key of its own
# (1 again while view 1 is shown) and is a panel button.
VIEW_ACTION_LABELS = {
    'view:follow': 'View 1 follows the robot (0)',
    'view:look_at_gripper': 'Head camera tracks the gripper (8)',
    'view:pip': 'Robot camera window (9)',
    'view:recenter': 'Put view 1 behind the robot (1 on view 1)',
}
VIEW_STATE_STEPS = 15  # panel view-toggle state refresh period (control steps)


# ----------------------------------------------------------------------
# operator hints (human teleoperator only; never policy-facing)
# ----------------------------------------------------------------------

def _knock_zone_hint(door, xy) -> str:
    """'stop with the robot centre 0.49-0.99 m in front of the door (now 0.20 m: back up 0.29 m)' for an
    aabb / polygon knock zone of `door` (a `social.DoorConfig`), from the robot base `xy`."""
    anchor = np.asarray(door.anchor[:2], dtype=float)
    normal = np.asarray(door.normal[:2], dtype=float)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
    along = np.array([-normal[1], normal[0]])
    points = np.asarray(door.knock_zone.points, dtype=float) if door.knock_zone.points else None
    if points is not None and door.knock_zone.kind == 'aabb':
        (x0, y0), (x1, y1) = points
        points = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
    here = np.asarray(xy[:2], dtype=float) - anchor
    standoff, lateral = float(here @ normal), float(here @ along)
    if points is None or not len(points):
        return f'stop inside the knock zone in front of the door (robot centre now {standoff:.2f} m from it)'
    rel = points - anchor
    lo, hi = float((rel @ normal).min()), float((rel @ normal).max())
    lat_lo, lat_hi = float((rel @ along).min()), float((rel @ along).max())
    fix = []
    if standoff < lo:
        fix.append(f'back up {lo - standoff + 0.05:.2f} m' if standoff > 0 else 'go to the hallway side of the door')
    elif standoff > hi:
        fix.append(f'move {standoff - hi + 0.05:.2f} m closer')
    if lateral < lat_lo or lateral > lat_hi:
        off = lat_lo - lateral if lateral < lat_lo else lateral - lat_hi
        fix.append(f'move {off + 0.05:.2f} m along the hallway toward the middle of the door')
    return (f'stop with the robot centre {lo:.2f}-{hi:.2f} m in front of the door and in line with it '
            f'(now {standoff:.2f} m' + (': ' + ', '.join(fix) if fix else '') + ')')


KNOCK_REASON_HINTS = {
    'door_not_closed': 'the door is not closed: a knock is only for a closed door',
    'wrong_side': 'the robot is on the wrong side of the door: knock from the hallway side',
    'moving': 'the robot was still moving: stop completely (under 3 cm/s, no turning), then knock',
    'not_facing': 'the robot is not facing the door',
    'obstructed': 'something is between the robot and the door',
    'no_hit': 'the line from the robot to the door does not reach the door',
    'not_a_door': 'no door there to knock on',
}


def operator_hint(entry: Dict[str, Any], runtime=None) -> Optional[str]:
    """A plain-language hint for the human teleoperator from a privileged record (why a knock / ask /
    present / handover did not work), or None. Spatial reasons only: nothing about who is inside a room,
    what a person will accept or what happens next (MECH §3). Printed and shown on the panel by the
    interactive demo (`--operator-hints`); never in the outbox, the policy observation or HeraEnv."""
    event = entry.get('event')
    social = getattr(runtime, 'social', None)
    doors = dict(getattr(social, 'doors', None) or {})
    if event in ('knock_rejected', 'knock_aborted'):
        reason = entry.get('reason')
        what = 'knock failed' if event == 'knock_rejected' else 'knock interrupted'
        if event == 'knock_aborted' and reason == 'moving':
            return 'knock interrupted: the robot moved during the 1.5 s knock; stay still until it completes'
        if reason in ('no_door_selected', 'outside_zone'):
            xy = entry.get('robot_xy')
            door = doors.get(entry.get('door_id'))
            if door is None and doors and xy is not None:
                door = min(doors.values(), key=lambda d: float(np.hypot(xy[0] - d.anchor[0], xy[1] - d.anchor[1])))
            if door is not None and xy is not None:
                return f'{what}: not in the knock zone; {_knock_zone_hint(door, xy)}'
            return f'{what}: not in the knock zone in front of the door'
        return f'{what}: {KNOCK_REASON_HINTS.get(reason, str(reason))}'
    if event == 'knock_completed' and entry.get('via') in (None, 'command'):
        return 'knock done: ask to come in now (5)'
    if event == 'ask_entry':
        outcome = entry.get('outcome')
        if outcome == 'not_heard':
            door = doors.get(entry.get('door_id'))
            rng = f'{door.hearing_range_m:.1f} m' if door is not None else 'hearing range'
            return f'ask not heard: be within {rng} of the door, on the hallway side'
        if outcome == 'knock_first':
            return 'asked without a valid knock first: knock (Y), stay still 1.5 s, then ask (5)'
        return None
    if event == 'substitute_offered':
        return {'nothing_presented': 'present failed: the robot holds nothing (grasp the item first, G)',
                'no_person_in_range': 'present failed: no person within reach (1.5 m) in the same room'}.get(entry.get('outcome'))
    if event == 'handover_rejected':
        return {'nothing_held': 'handover failed: the robot holds nothing',
                'no_recipient_in_range': 'handover failed: no person within 0.6 m of the gripper (the lap of a seated '
                                         'person, the hand of a standing one)'}.get(entry.get('reason'))
    return None


class ConsoleFilteredEventLog(EventLog):
    """`EventLog` whose console echo is limited to the record kinds in `echo_events`, never a record
    marked ``privileged`` (scenario.assembly.PrivilegedEventLog: the episode runtime's records, even
    one whose kind is also a whitelisted operator record); every record still goes to `entries` and
    the JSONL file (MECH §1: the privileged story stays in the log)."""

    def __init__(self, path: Optional[str] = None, echo_events: Sequence[str] = (), clock=None):
        super().__init__(path=path, echo=False, clock=clock)
        self.echo_events = frozenset(echo_events)

    def log(self, event: str, **data) -> dict:
        entry = super().log(event, **data)
        if event in self.echo_events and not entry.get('privileged'):
            print(f'[event] {entry}')
        return entry


def _config_binds(entry) -> bool:
    """An appliance_config entry that changes behaviour (anything but `_notes`)."""
    return any(not str(k).startswith('_') and v not in (None, {}, [], '') for k, v in dict(entry or {}).items())


@dataclass
class DeliverTarget:
    """Read-only delivery target plus an optional physical release request hook.

    `position(ctx)` ranks candidate locations. `applies(ctx)` filters eligibility.
    `place(ctx)` may open the fingers at the current pose; it must not move props.
    Surface targets without a hook permit opening only when the actual object
    is already over the destination; completion still needs measured settling.
    """

    name: str
    position: Callable[['DemoContext'], np.ndarray]
    orientation_wxyz: Optional[Sequence[float]] = None  # planning metadata only
    description: str = ''
    applies: Optional[Callable[['DemoContext'], bool]] = None
    place: Optional[Callable[['DemoContext'], Any]] = None
    drop_m: float = 0.0  # planning metadata; never author an object pose at runtime
    settle_volume: Optional[str] = None  # private, existing episode volume; release spot may be above it


@dataclass
class CaseDefinition:
    name: str
    scene: str
    objects_root: str  # child of the scene prim, e.g. 'PlacedObjects'
    pickable_classes: Sequence[str] = DEFAULT_PICKABLE_CLASSES
    upright_classes: Sequence[str] = DEFAULT_UPRIGHT_CLASSES
    round_classes: Sequence[str] = DEFAULT_ROUND_CLASSES
    fragile_classes: Sequence[str] = DEFAULT_FRAGILE_CLASSES
    aliases: Dict[str, str] = field(default_factory=dict)
    class_overrides: Dict[str, str] = field(default_factory=dict)
    start_xy_yaw_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    dialogue: Sequence[str] = ()  # scripted user/robot lines shown to the operator
    operator_hints: Sequence[str] = ()  # privileged: what the injected events will do and when
    setup_events: Optional[Callable[['DemoContext'], None]] = None
    deliver_targets: Sequence[DeliverTarget] = ()
    camera_eye: Optional[Sequence[float]] = None
    camera_target: Optional[Sequence[float]] = None
    appliance_open_fraction: float = 1.0
    notes: str = ''
    # --- embodiment and episode runtime (defaults = the room 0003/0004 behaviour) ---
    embodiment: str = DEFAULT_EMBODIMENT  # key of robots.embodiment.EMBODIMENTS
    runtime: Optional[Callable[['DemoContext'], Any]] = None  # ctx -> scenario.runtime.EpisodeRuntime
    # per appliance id: {'initial_state': 'open'|'closed', 'drive': {stiffness, damping, max_force},
    # 'open_position': joint units, 'open_fraction': 0..1, 'closed_tolerance': ...}
    appliance_config: Dict[str, dict] = field(default_factory=dict)
    carry_overrides: Dict[str, dict] = field(default_factory=dict)  # per class grasp options (GraspManager)
    # extra GraspManager keyword arguments, passed straight through: a misspelled option raises TypeError
    grasp_options: Dict[str, Any] = field(default_factory=dict)
    # all-magic mode only (manipulation_mode='all_magic'): the original magic GraspManager's carry overrides and
    # keyword options, as the case builders passed them before 2026-10-31
    magic_carry_overrides: Dict[str, dict] = field(default_factory=dict)
    magic_grasp_options: Dict[str, Any] = field(default_factory=dict)
    # colliders (relative to the scene prim) the chase camera's occlusion rays pass through
    chase_ignore_prefixes: Sequence[str] = CHASE_IGNORE_PREFIXES
    # camera mode (T) drops robot and episode actions (keys and panel buttons) except the view, mode,
    # timeline, status, acknowledgement and quit controls; None = only for cases with an episode runtime
    camera_mode_blocks_actions: Optional[bool] = None
    kit_extensions: Sequence[str] = ()  # Kit extensions to enable before the scene loads ('omni.flowusd' for fx placements)


def _as_dict(message) -> dict:
    if isinstance(message, dict):
        return dict(message)
    if dataclasses.is_dataclass(message):
        return dataclasses.asdict(message)
    return dict(vars(message)) if hasattr(message, '__dict__') else {'text': str(message)}


class DemoContext:
    """Everything a case demo or headless test needs after `env.reset()`."""

    def __init__(self, args, case: CaseDefinition, env, cfg, dt: float, embodiment=None):
        from isaacsim.core.simulation_manager import SimulationManager

        self.args, self.case, self.env, self.cfg, self.dt = args, case, env, cfg, dt
        # 'all_magic' (manipulation_mode docstring); fixed for the context's lifetime
        self.manipulation_mode = check_mode(getattr(args, 'manipulation_mode', None))
        self.embodiment: EmbodimentSpec = get_embodiment(
            embodiment or getattr(args, 'embodiment', None) or case.embodiment)
        self.task = next(iter(env.runner.current_tasks.values()))
        self.robot = next(iter(self.task.robots.values()))
        self.stage = env.runner.stage
        self.hand_profile_receipt = hand_profile_evidence.capture_hand_profile(
            self.robot, self.stage, self.embodiment.name, getattr(args, 'hand_profile', hand_profile_evidence.SOURCE))
        head = getattr(self.robot, 'sensors', {}).get('head_rgbd')
        self.head_optics_receipt = head_optics.apply_head_optics(
            self.stage, getattr(head, 'path', None), self.embodiment.name,
            getattr(args, 'head_optics', head_optics.SOURCE))
        self.scene_root = f'/World/env_{self.task.env_id}/scene'
        self.objects_root = f'{self.scene_root}/{case.objects_root}'
        self.handles = self.task.scene_rigid_bodies
        self.registry = ObjectRegistry(
            self.stage, self.objects_root, pickable_classes=case.pickable_classes, upright_classes=case.upright_classes,
            round_classes=case.round_classes, fragile_classes=case.fragile_classes, aliases=case.aliases,
            class_overrides=case.class_overrides,
        )
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.step = 0
        # Episode runs stamp simulation time on every record (MECH §1: scenario mechanisms run on
        # simulation time): `sim_time` = step * dt, read at logging time, one monotonic clock for the
        # whole log (a timeline Stop/Play reset does not restart it; an episode runtime keeps its own
        # episode-relative time under another key). Rooms 0003/0004 keep their records' keys exactly.
        clock = (lambda: self.step * self.dt) if case.runtime is not None else None
        quiet = bool(getattr(args, 'quiet', False))
        self.verbose_events = bool(getattr(args, 'verbose_events', False))
        # the operator of an episode is the policy: the console shows only what the robot is told
        self.policy_console = case.runtime is not None and not self.verbose_events
        if self.policy_console and not quiet:
            self.event_log = ConsoleFilteredEventLog(path=str(log_path), echo_events=POLICY_SAFE_ECHO_EVENTS, clock=clock)
        else:
            self.event_log = EventLog(path=str(log_path), echo=not quiet, clock=clock)
        self._echo_inbox = case.runtime is not None and not quiet
        self._echoed_messages = set()
        self.camera_mode_blocks_actions = (case.runtime is not None if case.camera_mode_blocks_actions is None
                                           else bool(case.camera_mode_blocks_actions))
        self.appliances = self._build_appliance_registry()
        self.ccd = None
        self.body_damping = None
        if args.object_ccd or args.stabilize_bodies:
            raise ValueError('Physical evaluation preserves authored object physics. '
                             'Remove --object-ccd and --stabilize-bodies overrides.')
        self.physical_objects = validate_physical_objects(self.stage, self.registry)
        spec = self.embodiment
        tool_offset = spec.tool_offset_for(cfg)
        self.eef_body_path = link_path(self.robot, spec.hand_link_for(cfg))
        self.robot_prim_path = getattr(self.robot, 'articulation_root_path', None) or self.robot.config.prim_path
        from .physical_contacts import PhysicalContactObserver

        if case.carry_overrides:
            raise ValueError('Artificial carry overrides were removed; use physical gripper control')
        self.contact_observer = PhysicalContactObserver(self.stage, self.registry, self.robot, self.dt)
        with env.runner.physics_edit():
            self.contact_observer.prepare()
        self.contact_observer.initialize()
        from .scene_reset import RigidObjectStarts
        self.boot_native_step = int(SimulationManager.get_num_physics_steps())
        self.initial_rigid_objects = RigidObjectStarts.capture(self.stage, self.objects_root, self.handles)
        contact_links = spec.eef_contact_links_for(cfg)
        contact_paths = ([link_path(self.robot, name) for name in contact_links] if contact_links else
                         [self.eef_body_path, *(p for paths in self.robot.gripper_contact_groups().values()
                                               for p in paths)])
        self.grasp = GraspManager(
            self.stage, self.registry, eef_body_path=self.eef_body_path, eef_offset=tool_offset,
            eef_position_getter=lambda: self.robot.tool_pose()[0],
            eef_contact_prims=contact_paths, robot_prim_path=self.robot_prim_path,
            command_gripper=self.robot.command_gripper, observe_contacts=self.contact_observer.observe,
            reach_metric=args.reach_metric, event_log=self.event_log, **case.grasp_options,
        )
        if getattr(args, '_hera_policy_interface', {}).get('assisted_object_skills'):
            from .assisted_grasp import AssistedGrasp
            from ..vla.trajectory_skills import VerifiedTrajectoryExecutor
            private = args._hera_policy_interface
            self.object_skills = VerifiedTrajectoryExecutor.from_index(
                private['assisted_trajectory_index'], private['assisted_trajectory_index_sha256'],
                private['assisted_episode'])
            self.grasp = AssistedGrasp(self, self.grasp, contact_paths, tool_offset)
        if self.manipulation_mode == ALL_MAGIC:
            self.grasp = self._magic_grasp(self.grasp, tool_offset, contact_links)
        # all-magic: the one-action manager is gated by the operable area, measured from the grasp's live arm base
        options = {'arm_base': self.grasp.arm_base} if self.manipulation_mode == ALL_MAGIC else {}
        self.appliance_manager = self.appliance_manager_class()(self.stage, self.appliances, self.grasp.eef_position,
                                                                proximity_threshold=args.threshold,
                                                                event_log=self.event_log, **options)
        self.manipulation_backend: Optional[ManipulationBackend] = None
        if self.manipulation_mode == ALL_MAGIC:
            from .magic_backend import MagicManipulationBackend

            # self.appliances is the registry. The manager operates its joints.
            self.install_manipulation_backend(MagicManipulationBackend.wrap_context(self))
        self.scheduler = EventScheduler(event_log=self.event_log)
        self.scene_restore = SceneRestore()  # undo log for the scene edits the events apply
        self.monitor = ObjectMonitor(self.registry, event_log=self.event_log)
        self.keyboard: Optional[TeleopKeyboard] = None
        self.panel: Optional[EventPanel] = None
        self.control: Optional[TeleopSession] = None
        self.views: Optional[ViewportCameras] = None
        self.pip = None  # teleop.RobotCameraWindow: picture-in-picture robot cameras (display only)
        self.operator_hints = False  # run_case_demo: --operator-hints (the interactive teleop's default)
        self._hint_index = 0
        self._view_states = None
        self.runtime = None
        self.raycaster = None  # scene queries of the readout (lazily a scenario.geometry.PhysxRaycaster)
        self._raycaster_failed = False
        self.last_obs = None
        self.last_readout = None
        self.step = 0
        self._held_since = None
        self._held_object = None
        self._homing_steps = 0
        self._home_settled = 0
        self._released_intentionally = True  # False once a slip/injected event took the object away
        self.last_motion = None
        # the registry validated and applied the configuration; drive the configured initial states
        initial_states = (self.appliance_manager.apply_initial_states(tag='initial_state')
                          if case.appliance_config else [])
        if case.setup_events:
            case.setup_events(self)
        if case.runtime is not None:
            self.runtime = case.runtime(self)
            self._hook('setup', self)
        extra = {}
        self._settle_time = 0.0  # physics seconds stepped by settle_until (the appliance latches' preset clock)
        if spec.name != DEFAULT_EMBODIMENT or case.embodiment != DEFAULT_EMBODIMENT:
            extra['embodiment_spec'] = spec.name
        if case.appliance_config:
            extra.update(appliance_config=case.appliance_config, appliance_initial_states=initial_states,
                         appliance_config_unmatched=list(self.appliance_config_unmatched))
        if case.grasp_options:
            extra['grasp_options'] = case.grasp_options
        if self.manipulation_mode == ALL_MAGIC:
            from .operable_area import public_spec as operable_area_spec

            extra.update(manipulation_mode=ALL_MAGIC, magic_grasp_options=dict(case.magic_grasp_options),
                         magic_carry_overrides=dict(case.magic_carry_overrides), operable_area=operable_area_spec())
            if getattr(args, '_hera_all_magic_rigid_props', None):  # `episode_scene`
                extra['all_magic_rigid_props'] = args._hera_all_magic_rigid_props
        if self.runtime is not None:
            extra['runtime'] = getattr(self.runtime, 'name', type(self.runtime).__name__)
        self.event_log.log(
            'demo_start', case=case.name, embodiment=cfg.name, robot_usd=cfg.usd_path, scene=case.scene,
            reach_metric=self.grasp.reach_metric, threshold=args.threshold, tool_offset=cfg.tool_offset,
            physics_dt=dt, object_ccd=self.ccd, body_damping=self.body_damping, objects=self.registry.snapshot(), appliances=self.appliances.snapshot(),
            scheduled_events={n: e.trigger.describe() for n, e in self.scheduler.events.items()},
            event_injection={'slip': 'panel_button', 'scheduled': 'EventScheduler', 'hotkey': None},
            robot_prim_path=self.robot_prim_path, eef_body_path=self.eef_body_path,
            eef_contact_prims=list(self.grasp.eef_contact_prims), **extra,
        )
        # an episode runtime's reset-time preset (a skill sub-episode; no-op otherwise), before the clock
        self._hook('after_reset', self)

    # ------------------------------------------------------------------
    # episode runtime and appliance configuration
    # ------------------------------------------------------------------

    def install_manipulation_backend(self, backend: ManipulationBackend) -> None:
        """Bind an action backend to this episode, preserving the live managers and their observers."""
        if not isinstance(backend, ManipulationBackend):
            raise TypeError(f'{type(backend).__name__} does not satisfy ManipulationBackend')
        if backend.mode != self.manipulation_mode:
            raise ValueError(f'backend mode {backend.mode!r} does not match the context mode {self.manipulation_mode!r}')
        self.manipulation_backend = backend

    def _magic_grasp(self, native, tool_offset, contact_links):
        """All-magic mode: the original magic `GraspManager` with its original construction parameters,
        wrapping the native manager (kept as the contact-frame clock; `all_magic.AllMagicGrasp`)."""
        if getattr(self.args, '_hera_policy_interface', {}).get('assisted_object_skills'):
            raise ValueError('all_magic manipulation and the assisted object skills are exclusive')
        from .all_magic import AllMagicGrasp

        paths = [link_path(self.robot, name) for name in contact_links] if contact_links else None
        return AllMagicGrasp.for_context(self, native, tool_offset, paths)

    def appliance_manager_class(self):
        """The passive appliance observer, or in all-magic mode the original one-action manager gated by the
        operable area (`all_magic.OperableAreaApplianceManager`)."""
        if self.manipulation_mode == ALL_MAGIC:
            from .all_magic import OperableAreaApplianceManager

            return OperableAreaApplianceManager
        return ApplianceManager

    def _hook(self, name: str, *args):
        """Call `runtime.<name>(*args)` if a runtime is installed and implements it."""
        function = getattr(self.runtime, name, None) if self.runtime is not None else None
        return function(*args) if callable(function) else None

    def _build_appliance_registry(self) -> ApplianceRegistry:
        """`ApplianceRegistry` with the case's per-id configuration (validated there, re-applied by
        every `build()`). A configured id that no joint under the objects root produced is reported
        (`appliance_config_unmatched`); for an episode case, whose configuration is the contract
        (e.g. 'never DEFAULT_DRIVES for the bathroom door'), a binding entry that matches nothing raises:
        a renamed placement would otherwise fall back to the default drive and the 8 % state band
        silently, and the episode would fail far from the cause."""
        config = copy.deepcopy(self.case.appliance_config) or None
        registry = ApplianceRegistry(self.stage, self.objects_root, open_fraction=self.case.appliance_open_fraction,
                                     config=config)
        self.appliance_config_unmatched = sorted(getattr(registry, 'unmatched_config', None) or [])
        if self.appliance_config_unmatched:
            binding = [i for i in self.appliance_config_unmatched if _config_binds(self.case.appliance_config.get(i))]
            self.event_log.log('appliance_config_unmatched', ids=self.appliance_config_unmatched, binding=binding,
                               objects_root=self.objects_root, appliances=registry.ids())
            print(f'[appliance] WARNING: appliance_config ids with no articulated object under {self.objects_root}: '
                  f'{self.appliance_config_unmatched} (found {registry.ids()})', flush=True)
            if binding and self.case.runtime is not None:
                raise ValueError(f'case {self.case.name!r}: appliance_config for {binding} matches no articulated '
                                 f'object under {self.objects_root} (found {registry.ids()}); fix the ids or the scene')
        return registry

    def act(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """Structured action through the episode runtime (policy or operator). Returns its
        acknowledgement; without a runtime, a generic error."""
        if self.runtime is None:
            return {'ok': False, 'error': 'no_runtime', 'type': action.get('type')}
        held_before = self.grasp.held_object_id
        result = self.runtime.act(self, dict(action))
        if self.grasp.held_object_id != held_before:
            self.sync_carry_mode()
        return result

    def observation(self) -> Dict[str, Any]:
        """Policy-facing observation from the runtime (empty without one); `last_obs` is the raw
        environment observation of the last step."""
        return self._hook('observation', self) or {}

    def runtime_messages(self) -> List[dict]:
        """Pending (delivered, unacknowledged) messages for the operator inbox."""
        runtime = self.runtime
        if runtime is None:
            return []
        for name in ('pending_messages', 'inbox'):
            function = getattr(runtime, name, None)
            if callable(function):
                return [_as_dict(m) for m in (function() or [])]
        outbox = getattr(runtime, 'outbox', None)
        pending = getattr(outbox, 'pending', None)
        return [_as_dict(m) for m in (pending() or [])] if callable(pending) else []

    def _runtime_action(self, action: str) -> Optional[dict]:
        runtime = self.runtime
        handles = getattr(runtime, 'handles', None) if runtime is not None else None
        if not callable(handles):
            return None
        if handles(action):
            return {'type': action}
        kind, sep, arg = action.partition(':')
        if sep and handles(kind):
            return {'type': kind, 'arg': arg}
        return None

    def _acknowledge(self, message_id: str):
        runtime = self.runtime
        if runtime is None:
            return None
        handles = getattr(runtime, 'handles', None)
        if callable(handles) and handles('ack'):
            return self.act({'type': 'ack', 'message_id': message_id, 'arg': message_id})
        ack = getattr(getattr(runtime, 'outbox', None), 'ack', None)
        return ack(message_id) if callable(ack) else None

    def switch_camera(self, role: str) -> bool:
        if self.views is not None and role == 'chase' and self.views.active == 'chase' and self.views.follow is not None:
            return self.view_action('recenter')  # 1 again on view 1: the view back behind the robot
        ok = bool(self.views and self.views.switch(role))
        roles = self.views.roles() if self.views else ()
        print(f'[view] {role}' + ('' if ok else f' unavailable (cameras: {list(roles)})'), flush=True)
        self.event_log.log('viewport_camera', role=role, ok=ok, available=list(roles))
        return ok

    def view_action(self, name: str) -> bool:
        """Operator view toggles: 'follow' (view 1 follows the robot or stays put), 'recenter' (view 1
        back behind the robot), 'look_at_gripper' (the head camera tracks the tool point),
        'pip' (the robot camera window). Returns the new state (recenter: whether it moved)."""
        views, control = self.views, self.control
        if name == 'follow':
            if views is None or views.follow is None:
                print('[view] view 1 cannot follow here (no navigable chase view)', flush=True)
                return False
            state = views.toggle_follow()
            print(f'[view] view 1 follows the robot: {"ON" if state else "OFF (static until you move it)"}', flush=True)
        elif name == 'recenter':
            state = bool(views is not None and views.recenter(self.robot.get_pose()))
            print('[view] view 1 put behind the robot' + ('' if state else ': unavailable'), flush=True)
        elif name == 'look_at_gripper':
            if control is None or not hasattr(control, 'set_look_at'):
                print('[view] head tracking needs a robot with a pan/tilt head', flush=True)
                return False
            grasp = self.grasp
            state = control.set_look_at(None if control.look_at is not None else (lambda: grasp.eef_position()))
            print(f'[view] head camera tracks the gripper: {"ON" if state else "OFF"}'
                  + (' (head keys stop it)' if state else ''), flush=True)
        elif name == 'pip':
            if self.pip is None:
                print('[view] no robot camera window (headless, --no-pip, or no robot cameras)', flush=True)
                return False
            state = self.pip.toggle()
            print(f'[view] robot camera window: {"ON" if state else "OFF"}', flush=True)
        else:
            print(f'[view] unknown view action {name!r}', flush=True)
            return False
        self.event_log.log('view_action', action=name, state=bool(state))
        self.refresh_view_states(force=True)
        return bool(state)

    def show_action_result(self, name, result) -> None:
        """The policy-facing result of an episode action on the panel's 'Last action' line."""
        if self.panel is None or not hasattr(self.panel, 'set_last_action'):
            return
        result = dict(result or {})
        status = result.get('status') or ('ok' if result.get('ok') else 'failed')
        text = f'{name}: {status}' + (f' ({result["error"]})' if result.get('error') else '')
        if name == 'knock' and status == 'pending':
            text += ', stay still 1.5 s'
        self.panel.set_last_action(text)

    def update_operator_hints(self) -> None:
        """Print / show `operator_hint`s for the privileged records logged since the last call."""
        entries = self.event_log.entries
        start, self._hint_index = self._hint_index, len(entries)
        if not self.operator_hints:
            return
        for entry in entries[start:]:
            if entry.get('event') == 'operator_hint':
                continue
            try:
                hint = operator_hint(entry, self.runtime)
            except Exception as exc:  # a display aid must never stop the episode
                hint = None
                print(f'[operator hint] unavailable: {exc!r}', flush=True)
            if not hint:
                continue
            print(f'[operator hint] {hint}', flush=True)
            self.event_log.log('operator_hint', hint=hint, source=entry.get('event'), privileged=True)
            if self.panel is not None and hasattr(self.panel, 'set_last_action'):
                self.panel.set_last_action(hint)

    def view_states(self) -> Dict[str, bool]:
        views, control = self.views, self.control
        return {'view:follow': bool(views is not None and views.follow is not None and views.follow_on),
                'view:look_at_gripper': bool(getattr(control, 'look_at', None) is not None),
                'view:pip': bool(self.pip is not None and self.pip.visible)}

    def refresh_view_states(self, force=False):
        if self.panel is None or not hasattr(self.panel, 'set_view_states'):
            return
        if not force and self.step % VIEW_STATE_STEPS:
            return
        states = self.view_states()
        if force or states != self._view_states:
            self._view_states = states
            self.panel.set_view_states(states)

    # ------------------------------------------------------------------
    # state helpers
    # ------------------------------------------------------------------

    def world_state(self) -> WorldState:
        base_p, base_q = self.robot.get_pose()
        yaw = float(np.arctan2(2 * (base_q[0] * base_q[3] + base_q[1] * base_q[2]),
                               1 - 2 * (base_q[2] ** 2 + base_q[3] ** 2)))
        held = self.grasp.held_object_id
        if held is None:
            self._held_since = None
        elif self._held_since is None or self._held_object != held:
            self._held_since = self.step  # a new object: its hold time starts now
        self._held_object = held
        return WorldState(
            step=self.step, sim_time=self.step * self.dt, base_position=np.asarray(base_p, dtype=float), base_yaw=yaw,
            tool_position=self.grasp.eef_position(), held_object_id=held,
            held_steps=0 if self._held_since is None else self.step - self._held_since,
            object_position=self.registry.position, appliance_state=lambda i: self.appliances.state(i)[0],
        )

    def status(self) -> dict:
        from isaacsim.core.simulation_manager import SimulationManager
        import omni.timeline

        timeline = omni.timeline.get_timeline_interface()
        status = dict(simulation_state=self.env.runner.simulation_state,
                      controls_enabled=self.control.enabled if self.control else None,
                      physics_seconds=SimulationManager.get_simulation_time(),
                      timeline_seconds=timeline.get_current_time(), held_object=self.grasp.held_object_id,
                      interaction_mode=self.manipulation_mode, grasp=self.grasp.get_state(),
                      movement_keys=sorted(self.keyboard.pressed) if self.keyboard else [],
                      scheduled_events=self.scheduler.states(), appliances=self.appliances.snapshot(),
                      objects=self.registry.snapshot(), fragile_fallen=list(self.monitor.fallen), last_motion=self.last_motion)
        if self.runtime is not None:
            status['runtime'] = self._hook('status') or {}
        if self.views is not None:
            status['viewport_camera'] = self.views.active
        if self.embodiment.readout_joints:
            status['robot_readout'] = self.robot_readout(privileged=True)
        return status

    # ------------------------------------------------------------------
    # operator readout (panel, status)
    # ------------------------------------------------------------------

    def _get_raycaster(self):
        if self.raycaster is None and not self._raycaster_failed:
            try:
                from omni.physx import get_physx_scene_query_interface  # noqa: F401  (sim only)

                from ..scenario.geometry import PhysxRaycaster

                self.raycaster = PhysxRaycaster()
            except Exception:
                self._raycaster_failed = True
        return self.raycaster

    def _tool_height(self, tool) -> Optional[float]:
        """Distance from the tool point straight down to the first collider that is neither the robot
        nor the held object (the support a V or R would set it on). None without scene queries."""
        raycaster = self._get_raycaster()
        if raycaster is None:
            return None
        ignore = [self.robot_prim_path, self.robot.config.prim_path]
        held = self.grasp.held_object_id
        obj = self.registry.get(held) if held else None
        if obj is not None:
            ignore += [p for p in (getattr(obj, 'body_path', None), getattr(obj, 'placement_path', None)) if p]
        try:
            hit = raycaster.cast(tuple(float(v) for v in tool), (0.0, 0.0, -1.0), 2.0, tuple(ignore))
        except Exception:
            return None
        return None if hit is None else float(hit.distance)

    def known_object_ids(self) -> Optional[set]:
        """Ids the episode's cameras have seen (the policy's known objects), or None when the case has
        no visibility gating (every object counts as known: rooms 0003/0004)."""
        if self.runtime is None or getattr(self.grasp, 'access_check', None) is None:
            return None
        function = getattr(self.runtime, 'known_object_ids', None)
        if callable(function):
            return {str(i) for i in (function() or ())}
        known = getattr(getattr(self.runtime, 'world', None), 'known_objects', None)
        if callable(known):
            return {str(o.get('object_id', o.get('id'))) for o in (known() or ())}
        return None

    def _nearest_readout(self, tool, privileged: bool) -> dict:
        """Nearest pickable object to the tool point (the grasp metric). With visibility gating and
        without `privileged`, only objects the robot has seen are candidates (the operator is the
        policy: an unseen comb in a closed drawer must not show up here)."""
        known = self.known_object_ids()
        exclude = []
        if known is not None and not privileged:
            exclude = [i for i in self.registry.pickable_ids() if i not in known]
        held = self.grasp.held_object_id
        if held:
            exclude.append(held)
        object_id, distance = self.registry.nearest_pickable(tool, metric=self.grasp.reach_metric, exclude=exclude)
        if object_id is None:
            return {'object_id': None, 'known': None if known is None else False}
        in_reach = False if self.grasp.grasp_active else bool(self.grasp.can_grasp(object_id).ok)
        return {'object_id': object_id, 'distance_m': round(float(distance), 4),
                'known': None if known is None else object_id in known, 'in_reach': in_reach,
                'privileged': bool(privileged and known is not None)}

    def robot_readout(self, privileged: Optional[bool] = None) -> Optional[dict]:
        """Live robot state for the operator (panel every 30 steps, `status()`): the embodiment's
        `readout_joints` (logical names, m / rad), the tool height, the tool's height above the surface
        below it, the held object and the nearest pickable object with its seen / in-reach flags.
        None for embodiments without readout joints (the Ridgeback panel is unchanged).
        `privileged` (default: --verbose-events) lets unseen objects be the nearest one."""
        names = tuple(self.embodiment.readout_joints)
        if not names:
            return None
        privileged = self.verbose_events if privileged is None else bool(privileged)
        state = getattr(self.robot, 'joint_state', None)
        joints = logical_joint_state(state() if callable(state) else {}, names)
        tool = np.asarray(self.grasp.eef_position(), dtype=float)
        height = self._tool_height(tool)
        readout = {'step': self.step, 'joints': {k: round(float(v), 4) for k, v in joints.items()},
                   'tool_z': round(float(tool[2]), 4), 'tool_height_m': None if height is None else round(height, 4),
                   'tool_height_checked': self.raycaster is not None, 'held_object': self.grasp.held_object_id,
                   'nearest': self._nearest_readout(tool, privileged)}
        self.last_readout = readout
        return readout

    def sync_carry_mode(self):
        """No object-dependent orientation lock; fingers and wrist remain physical. All-magic mode: the
        original carry tilt lock (`all_magic.sync_carry_mode`)."""
        if is_all_magic(self):
            from .all_magic import sync_carry_mode

            return sync_carry_mode(self)
        if self.control is not None:
            self.control.set_tilt_lock(False)

    # ------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------

    def deliver(self):
        """Request release at the actual container or surface target.

        The controller must first move the object over its destination. This
        method never changes object pose; its requested result carries the
        private target that the scenario later checks for settled delivery.
        All-magic mode: the original V (`all_magic.deliver`, magic_place on the nearest target).
        """
        if is_all_magic(self):
            from .all_magic import deliver

            return deliver(self)
        if not self.grasp.grasp_active:
            return GraspResult(False, 'no physically grasped object')
        tool = self.grasp.eef_position()
        # Match supports against the object's bottom. Its elevated centre can
        # otherwise select a future receptacle above the intended support
        # (E14's spoon-in-bowl spot instead of the placemat under the bowl).
        bottom_center = None
        try:
            bounds = getattr(self.registry, 'surface_bounds', self.registry.bbox)
            low, high = (np.asarray(v, dtype=float) for v in bounds(self.grasp.held_object_id))
            if low.shape == high.shape == (3,) and np.isfinite([low, high]).all() and np.all(high >= low):
                center = (low + high) / 2.0
                bottom_center = np.array([center[0], center[1], low[2]])
                here = bottom_center
            else:
                here = tool
        except Exception:
            here = tool
        best = None
        for target in self.case.deliver_targets:
            if target.applies is not None and not target.applies(self):
                continue
            position = target.position(self)
            if position is None:
                continue
            position = np.asarray(position, dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                continue
            distance = float(np.linalg.norm(position - here))
            if best is None or distance < best[1]:
                best = (target, distance, position)
        if best is None:
            return GraspResult(False, 'no eligible physical delivery target')
        target, distance, position = best
        if target.place is not None:
            result = target.place(self)
        else:
            tolerance = 0.03
            drop = float(target.drop_m)
            if bottom_center is None or not math.isfinite(drop) or drop < 0:
                return GraspResult(False, 'physical_delivery_geometry_unavailable', self.grasp.held_object_id,
                                   status='rejected')
            xy_error = float(np.linalg.norm(bottom_center[:2] - position[:2]))
            height = float(bottom_center[2] - position[2])
            if xy_error > tolerance or not -tolerance <= height <= drop + tolerance:
                return GraspResult(False, 'physical_motion_required: move the object over the delivery support',
                                   self.grasp.held_object_id, status='rejected')
            result = self.grasp.release(tag=f'deliver:{target.name}')
            if result.ok:
                result.destination = ({'kind': 'volume', 'id': target.settle_volume}
                                      if target.settle_volume else
                                      {'kind': 'surface', 'position': position.tolist(), 'tolerance_m': tolerance})
        print(f'[deliver] {target.name} ({distance:.3f} m from the held object):', result, flush=True)
        self.sync_carry_mode()
        return result

    def blocked_in_camera_mode(self, action) -> bool:
        """True when `action` is dropped because robot controls are OFF (camera mode) and the case
        blocks actions there (`CaseDefinition.camera_mode_blocks_actions`)."""
        control = self.control
        if control is None or control.enabled or not self.camera_mode_blocks_actions:
            return False
        name = str(action.get('type', '')) if isinstance(action, dict) else str(action)
        return not (name in CAMERA_MODE_ACTIONS or name.startswith(CAMERA_MODE_PREFIXES))

    def dispatch(self, action, running: bool) -> Optional[str]:
        """Handle one operator action. Returns 'quit' to end the loop."""
        state = None
        if self.blocked_in_camera_mode(action):
            name = action.get('type') if isinstance(action, dict) else action
            print(f'[input] camera mode: {name!r} ignored (press T to enable robot controls)', flush=True)
            self.event_log.log('operator_action_ignored', action=name, reason='camera_mode')
            return None
        if isinstance(action, dict):
            # a structured (episode) action bound directly to a key or button
            if running:
                result = self.act(action)
                print(f'[act] {action.get("type")}:', result, flush=True)
                self.show_action_result(action.get('type'), result)
            return None
        if action == 'quit':
            return 'quit'
        if action == 'toggle':
            self.control.set_enabled(not self.control.enabled)
            extra = {}
            if self.views is not None:
                # camera mode looks through Kit's free camera (orbit / fly work there); T returns
                if self.control.enabled:
                    self.views.leave_free()
                elif not self.views.enter_free() and self.views.last_error:
                    print(f'[view] no free camera for camera mode: {self.views.last_error}', flush=True)
                extra['viewport_camera'] = self.views.active
            self.event_log.log('control_mode', enabled=self.control.enabled, simulation_state=self.control.simulation_state,
                               **extra)
            if self.control.enabled or self.views is None or self.views.active != 'free':
                print(f'[input] robot control {"ON" if self.control.enabled else "OFF — camera controls available"}', flush=True)
            else:
                print('[input] robot control OFF — viewport on the free camera (mouse / RMB+WASD); '
                      + ('robot and episode actions are off; ' if self.camera_mode_blocks_actions else '')
                      + 'T returns', flush=True)
        elif action == 'resume':
            self.event_log.log('simulation_resume_requested', **self.status())
            self.control.resume(self.env.runner)
        elif action == 'status':
            self.event_log.log('operator_status', **self.status())
        elif action.startswith('camera:'):
            self.switch_camera(action.split(':', 1)[1])  # a view change, allowed while paused
        elif action.startswith('view:'):
            self.view_action(action.split(':', 1)[1])  # likewise
        elif action.startswith('ack:'):
            print('[inbox] ack', action.split(':', 1)[1], self._acknowledge(action.split(':', 1)[1]), flush=True)
        elif not running:
            return None
        elif (routed := self._runtime_action(action)) is not None:
            result = self.act(routed)
            print(f'[act] {action}:', result, flush=True)
            self.show_action_result(action, result)
        elif action == 'resync':
            self.control.resync()
            self.event_log.log('arm_target_resync')
        elif action == 'grasp':
            self._released_intentionally = True
            print('[grasp]', self.grasp.grasp(), flush=True)
            self.sync_carry_mode()
        elif action == 'release':
            print('[release]', self.grasp.release(), flush=True)
            self.sync_carry_mode()
        elif action == 'slip':
            self._released_intentionally = False
            print('[SLIP INJECTED]', inject_slip(self.grasp, trigger='operator_panel'), flush=True)
            self.sync_carry_mode()
        elif action == 'put_back':
            if is_all_magic(self):
                print('[put-back]', self.grasp.magic_place(tag='put_back'), flush=True)
            else:
                print('[put-back]', GraspResult(False, 'physical_motion_required: return the object using robot motion'), flush=True)
            self.sync_carry_mode()
        elif action == 'deliver':
            self.deliver()
        elif action == 'home_arm':
            self.home_arm()
        elif action == 'operate':
            print('[appliance]', self.appliance_manager.toggle(), flush=True)
        elif action.startswith('operate:'):
            print('[appliance]', self.appliance_manager.toggle(action.split(':', 1)[1]), flush=True)
        elif action.startswith('fire:'):
            state = state or self.world_state()
            name = action.split(':', 1)[1]
            held_before = self.grasp.held_object_id
            print(f'[event override] {name}:', self.scheduler.fire(name, state), flush=True)
            if self.grasp.held_object_id != held_before:
                self._released_intentionally = False
                self.sync_carry_mode()
        return None

    # ------------------------------------------------------------------
    # stepping
    # ------------------------------------------------------------------

    def reset_case_state(self):
        """Rebuild episode bookkeeping and start a new contact evidence stream after reset."""
        restored = self.scene_restore.restore_after_physics_reset(self.registry, self.handles)
        appliances = self.appliance_manager.reset()
        initial_states = ([e for e in appliances if e.get('initial_state') is not None]
                          if self.case.appliance_config else None)
        # Stop/Play can recycle a physics step counter. Do not read a cached
        # contact or carry a previous policy's close request into the new run.
        self.contact_observer.initialize()
        self.grasp.reset()
        backend = self.manipulation_backend
        if backend is not None:
            from .magic_backend import MagicManipulationBackend

            if (isinstance(backend, MagicManipulationBackend) and backend.grasp_manager is self.grasp
                    and backend.appliance_manager is self.appliance_manager):
                # Both managers already reset above, in the order required for the appliance log.
                backend.last_result = None
            else:
                backend.reset()
        self.robot.clear_gripper_command()
        self._hook('reset', self)
        self.scheduler.reset()
        self._held_object = None
        rigid_bodies_restored = self.initial_rigid_objects.restore(self.handles)
        self.registry.build()
        commanded = ({i: getattr(self.appliances.get(i), 'target_state', None) for i in self.appliances.ids()}
                     if is_all_magic(self) else {})
        self.appliances.build()
        for object_id, target_state in commanded.items():  # all-magic (b0e3d930): the drives keep their targets
            obj = self.appliances.get(object_id)
            if obj is not None and target_state is not None and getattr(obj, 'target_state', None) is None:
                obj.target_state = target_state
        self.monitor = ObjectMonitor(self.registry, event_log=self.event_log)
        self._held_since = None
        self.sync_carry_mode()
        extra = {}
        if initial_states is not None:
            extra['appliance_initial_states'] = initial_states
        if self.runtime is not None:
            extra['runtime'] = self._hook('status') or {}
        self.event_log.log('case_state_reset', step=self.step, restored=restored, rigid_bodies_restored=rigid_bodies_restored,
                           appliances_reset=appliances,
                           objects=self.registry.snapshot(), appliances=self.appliances.snapshot(),
                           scheduled_events=self.scheduler.states(), **extra)
        # an episode runtime's reset-time preset (a skill sub-episode; no-op otherwise), before the clock
        self._hook('after_reset', self)

    def timeline_reset(self, settle_steps: int = 60, updates: int = 10) -> Dict[str, Any]:
        """The operator's in-place episode reset without a reload, as the interactive loop handles a GUI
        Stop / Play. Stop ends the prior physics session and Play resyncs the teleop session to the
        robot. After restoring the scene and settling as at boot, return both timeline states."""
        import omni.timeline

        timeline = omni.timeline.get_timeline_interface()
        app = self.env.runner.simulation_app
        timeline.stop()
        for _ in range(int(updates)):
            app.update()
        stopped = self.env.runner.simulation_state
        self.control.sync_timeline(stopped)
        self.appliance_manager.reset()
        profile = getattr(self.args, 'initialization_profile', initialization_profiles.SOURCE)
        initialization_profiles.require_profile(profile)
        # A full Kit update advances physics. Match the boot clock before restoring the scene.
        from isaacsim.core.simulation_manager import SimulationManager
        from .scene_reset import match_boot_physics_step

        timeline.play()
        timeline.commit()
        runner = self.env.runner
        runner.warm_up(1, render=True, physics=False)
        playing = self.env.runner.simulation_state
        self.control.sync_timeline(playing)
        if playing == 'playing':
            match_boot_physics_step(runner, SimulationManager, self.boot_native_step)
            self.reset_case_state()
            self.settle(int(settle_steps))
            self.control = self.embodiment.make_teleop(self.robot, None, None)
        return {'stopped_state': stopped, 'playing_state': playing, 'step': self.step}

    def home_arm(self, steps: Optional[int] = None):
        """Return the arm to the embodiment's home posture in joint space (`EmbodimentSpec.home`:
        `RidgebackFrankaCfg.arm_home`; the Stretch's travel pose).

        The Ridgeback homes on a timer (`steps`, default `HOME_ARM_STEPS` = 2 s): the incremental IK
        cannot leave a straight-elbow (reach-limit) configuration quickly, so the operator gets an
        explicit escape. An embodiment with `home_reached` homes until its *measured* joints are at the
        pose for `HOME_SETTLE_TICKS` ticks, or at the timeout (`steps`, default
        `EmbodimentSpec.homing_steps`: the Stretch's rate-limited wrist needs up to ~6 s, far beyond a
        fixed 2 s, after which the old resync froze the arm half way, gripper outside the footprint).
        Arm keys are ignored while homing. Afterwards the teleop target is resynchronised to the
        measured joints (timed homing, timeout), or, on arrival, re-anchored on the home pose itself
        (`finish_homing`), so the drives settle the last hundredths. Warns when an upright object is
        held (the hand tilts)."""
        if self.control is not None and not self.control.enabled:
            print('[arm] robot controls are OFF (camera mode): press T before homing the arm', flush=True)
            return
        if self.grasp.held_object_id is not None:
            print('[arm] homing with an object between the fingers; the object remains physically free', flush=True)
        measured = self.embodiment.homing_is_measured
        timeout = int(steps) if steps is not None else self.embodiment.homing_steps(self.robot, self.dt)
        self._homing_steps = timeout
        self._home_settled = 0
        extra = dict(until='measured_home_pose', timeout_s=round(timeout * self.dt, 3)) if measured else {}
        self.event_log.log('arm_home_requested', steps=timeout, held_object=self.grasp.held_object_id, **extra)

    def _apply_home_pose(self):
        self.embodiment.apply_home(self.robot)

    def _update_homing(self):
        """Count one homing tick; end homing at the measured pose or at the timeout."""
        self._homing_steps -= 1
        reached = None
        if self.embodiment.homing_is_measured:
            self._home_settled = self._home_settled + 1 if self.embodiment.is_home(self.robot) else 0
            reached = self._home_settled >= HOME_SETTLE_TICKS
        if not reached and self._homing_steps > 0:
            return
        left, self._homing_steps = self._homing_steps, 0
        if self.control:
            finish = getattr(self.control, 'finish_homing', None)
            pose = self.embodiment.home_pose(self.robot) if reached and self.embodiment.home_pose else None
            if pose and callable(finish):
                finish(pose)  # arrived: keep the pose as the target (the last hundredths still settle)
            else:
                self.control.resync()  # timed homing, or stopped at the timeout: hold where the arm is
        if reached is None:
            return  # timed homing (Ridgeback): no extra record, as before
        joints = {}
        state = getattr(self.robot, 'joint_state', None)
        if callable(state) and self.embodiment.readout_joints:
            joints = {k: round(v, 4) for k, v in logical_joint_state(state(), self.embodiment.readout_joints).items()}
        self.event_log.log('arm_home_reached' if reached else 'arm_home_timeout', steps_left=int(left), joints=joints)
        if not reached:
            print(f'[arm] homing timed out before the joints reached the travel pose: {joints}', flush=True)

    def tick(self, base=(0, 0, 0), translation=(0, 0, 0), rotation=(0, 0, 0), joint_rates=None,
             *, assisted_motor_row=None) -> bool:
        """One control step: robot action, physics, scheduler, episode runtime, monitor. Returns
        False if physics did not step. `joint_rates` ({joint: rate}) drives a joint-space teleop
        session (StretchTeleopSession); the Cartesian arguments keep their meaning for the Ridgeback."""
        base, translation, rotation = (np.asarray(v, dtype=float) for v in (base, translation, rotation))
        if joint_rates and float(joint_rates.get('gripper', 0.0)) != 0.0:
            clear = getattr(self.robot, 'clear_gripper_command', None)
            if callable(clear) and clear():
                target = getattr(self.control, 'target', None)
                if target is not None and hasattr(target, 'positions'):
                    target.positions['gripper'] = self.robot.gripper_value()
        if assisted_motor_row is not None:
            # Private source actuator inputs bypass a second teleop target/rate integration.
            # They still traverse env.step and every ordinary post-physics runtime/contact hook.
            from ..vla.verified_trajectory import MotorRow
            if not isinstance(assisted_motor_row,MotorRow) or not getattr(self,'object_skills',None):
                raise ValueError('Native trajectory inputs require the admitted assisted executor')
            if self._homing_steps>0 or joint_rates is not None:
                raise ValueError('Native trajectory input cannot overlap homing or joint-rate control')
            action=assisted_motor_row.native_action()
            base=np.asarray(action['base_velocity'],dtype=float)
        elif self._homing_steps > 0 and self.control and self.control.enabled:
            self._apply_home_pose()
            action = {'base_velocity': base.tolist()}
        elif self.control is None:
            action = {}
        elif joint_rates is not None:
            action = self.control.action(self.dt, base, translation, rotation, joint_rates=joint_rates)
        else:
            action = self.control.action(self.dt, base, translation, rotation)
        try:
            if assisted_motor_row is not None:
                action=self.object_skills.prepare_native_action(self,assisted_motor_row)
            self.contact_observer.begin_step()
            obs, _, _, _, info = self.env.step(action=action)
        finally:
            if assisted_motor_row is not None:
                self.robot.clear_verified_finger_targets()
        if info and info.get('physics_step') is False:
            return False  # The runner returns an empty observation, so keep the last real one.
        if assisted_motor_row is not None:
            # Update command bookkeeping, never measured articulation/object state.
            self.control.target.positions.update(action['joint_targets'])
        self.last_obs = obs
        self.step += 1
        self.event_log.advance(self.step)
        self.grasp.update()  # observe measured finger contact after this physics step
        if assisted_motor_row is not None:
            self.object_skills.after_native_physics(self,assisted_motor_row)
        if self._homing_steps > 0:
            self._update_homing()
        held_before = self.grasp.held_object_id
        state = self.world_state()
        fired = self.scheduler.update(state)
        if not self.policy_console:
            for name in fired:
                print(f'[EVENT] {name}: {self.scheduler.events[name].description}', flush=True)
        if fired and self.grasp.held_object_id != held_before:
            self.sync_carry_mode()  # an event released what the robot was carrying
        if self.runtime is not None:
            held_before = self.grasp.held_object_id
            self._hook('on_tick', self, state, fired)
            if self.grasp.held_object_id != held_before:
                self.sync_carry_mode()  # e.g. a handover took the held object
        if self.views is not None:
            self.views.update(self.robot.get_pose(), step=self.step)
        if self.pip is not None:
            try:
                self.pip.update(obs, self.step, getattr(self.robot, 'sensors', None))
            except Exception as exc:  # a display aid must never stop the episode
                print(f'[view] robot camera window stopped: {exc!r}', flush=True)
                self.pip.close()
                self.pip = None
        self.refresh_view_states()
        self.update_operator_hints()
        if self.step % 10 == 0:
            self.monitor.update(self.step, self.grasp.held_object_id,
                                released_intentionally=self._released_intentionally)
        if self.step % 30 == 0:
            self.last_motion = dict(step=self.step, base_position=self.robot.get_pose()[0].tolist(),
                                    tool_position=self.robot.tool_pose()[0].tolist(),
                                    base_command=base.tolist(), arm_translation_command=translation.tolist(),
                                    arm_rotation_command=rotation.tolist())
            if joint_rates is not None:
                self.last_motion['joint_rate_command'] = {k: float(v) for k, v in joint_rates.items() if v}
            messages = self.runtime_messages() if self.runtime is not None and (self._echo_inbox or self.panel) else []
            if self._echo_inbox:
                self._echo_new_messages(messages)
            if self.panel:
                self.panel.set_event_states(self.scheduler.states())
                self.panel.set_appliance_states({k: f"{v['state']} ({v['position']:g} {v['unit']})"
                                                 for k, v in self.appliances.snapshot().items()})
                if self.runtime is not None and hasattr(self.panel, 'set_messages'):
                    self.panel.set_messages(messages)
                if self.embodiment.readout_joints and hasattr(self.panel, 'set_readout'):
                    self.panel.set_readout(self.robot_readout())
        return True

    def _echo_new_messages(self, messages):
        """Print each newly delivered inbox message once, as the policy sees it (sim time, speaker,
        text): the console's only story output for an episode without --verbose-events."""
        from .teleop import EventPanel

        for message in messages:
            message_id = message.get('message_id')
            if message_id is None or message_id in self._echoed_messages:
                continue
            self._echoed_messages.add(message_id)
            print(f'[message] {message_id} {EventPanel.format_message(message)}', flush=True)

    def settle(self, steps: int):
        for _ in range(steps):
            self.contact_observer.begin_step()
            self.env.step(action={})

    def settle_until(self, predicate=None, min_steps: int = 0, max_steps: int = 600, stable_steps: int = 1,
                     per_step=None) -> Dict[str, Any]:
        """Step physics until `predicate()` held for `stable_steps` consecutive steps and at least
        `min_steps` passed, or `max_steps` (a skill preset's bounded, measured wait; eval-modes design §7.2).
        Like `settle` it never calls the runtime's `on_tick`, so the episode clock does not advance; unlike
        it, every step refreshes physical contact observations and calls `per_step`.
        Returns {'ok', 'steps'}."""
        steps = stable = 0
        ok = False
        while steps < int(max_steps):
            self.contact_observer.begin_step()
            obs, _, _, _, info = self.env.step(action={})
            if info and info.get('physics_step') is False:
                return {'ok': False, 'steps': steps, 'reason': 'timeline_not_playing'}
            if obs:
                self.last_obs = obs
            steps += 1
            self._settle_time += float(self.dt)
            self.grasp.update()
            if self.appliance_manager.latched_ids() or self.appliance_manager.momentary_ids():
                self.appliance_manager.update(self._settle_time)
            if per_step is not None:
                per_step()
            stable = stable + 1 if (predicate is None or bool(predicate())) else 0
            if steps >= int(min_steps) and stable >= int(stable_steps):
                ok = True
                break
        return {'ok': ok, 'steps': steps}

    def close(self, exit_code: int = 0):
        if self.grasp.grasp_active:
            self.grasp.release(tag='demo_shutdown')
        if self.runtime is not None:
            try:
                self._hook('close', self)
            except Exception as exc:  # shutdown must continue
                print(f'[runtime] close failed: {exc!r}', flush=True)
        self.contact_observer.close()
        self.event_log.advance(self.step)
        self.event_log.log('demo_end', steps=self.step)
        if self.keyboard:
            self.keyboard.close()
        if self.panel:
            self.panel.close()
        if getattr(self, 'pip', None) is not None:
            self.pip.close()
        if getattr(self, 'views', None) is not None and hasattr(self.views, 'close'):
            self.views.close()  # the operator's Kit fly speed back (see teleop.FLY_SPEED_SETTING)
        # Kit fast shutdown can exit here without returning to run_sim_check.
        # The completed script's explicit status must survive that path too.
        from ..core.evidence import record_sim_exit_status
        record_sim_exit_status(exit_code)
        if exit_code:
            self.env.runner.simulation_app.close(exit_code=exit_code)
        else:
            self.env.close()


# ----------------------------------------------------------------------
# construction
# ----------------------------------------------------------------------

def build_parser(case: CaseDefinition) -> argparse.ArgumentParser:
    x, y, yaw = case.start_xy_yaw_deg
    parser = argparse.ArgumentParser(description=case.notes or case.name, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scene', default=case.scene)
    parser.add_argument('--embodiment', choices=sorted(EMBODIMENTS), default=None,
                        help=f'robot (default: the case\'s, {case.embodiment})')
    parser.add_argument('--robot-usd', default=None)
    parser.add_argument('--urdf', default=None)
    parser.add_argument('--robot-description', default=None)
    parser.add_argument('--threshold', type=float, default=0.15, help='object selection and handle query radius (m); never an attachment radius')
    parser.add_argument('--reach-metric', choices=('origin', 'bbox', 'mesh'), default='mesh',
                        help='object distance used for selection diagnostics; grasp requires real finger contact')
    parser.add_argument('--manipulation-mode', choices=MANIPULATION_MODES, default=ALL_MAGIC,
                        help='Assisted manipulation (magic grasp / place / deliver, one-action operate, follow handover)')
    parser.add_argument('--start-x', type=float, default=x)
    parser.add_argument('--start-y', type=float, default=y)
    parser.add_argument('--start-z', type=float, default=0.0)
    parser.add_argument('--yaw-deg', type=float, default=yaw)
    parser.add_argument('--base-speed', type=float, default=0.4)
    parser.add_argument('--turn-speed', type=float, default=0.6)
    parser.add_argument('--arm-speed', type=float, default=0.15)
    parser.add_argument('--arm-rotation-speed', type=float, default=0.5)
    parser.add_argument('--physics-hz', type=float, default=120)
    parser.add_argument('--hand-profile', choices=hand_profile_evidence.HAND_PROFILES,
                        default=hand_profile_evidence.SOURCE,
                        help='Original independent simulation fingers or calibrated native Panda position coupling')
    parser.add_argument('--initialization-profile', choices=initialization_profiles.PROFILES,
                        default=initialization_profiles.SOURCE)
    parser.add_argument('--head-optics', choices=head_optics.HEAD_OPTICS, default=head_optics.SOURCE,
                        help='Version of the existing head RGB-D optical mount')
    parser.add_argument('--object-ccd', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--stabilize-bodies', action=argparse.BooleanOptionalAction, default=False,
                        help='damping, depenetration and sleep settings for the movable props')
    parser.add_argument('--chase-camera', action=argparse.BooleanOptionalAction, default=None,
                        help='viewport camera following the base (default: the embodiment\'s choice)')
    parser.add_argument('--view-style', choices=('navigable', 'follow', 'rigid'), default=None,
                        help='chase view (key 1): navigable = Kit\'s own camera, placed behind the robot and then moved '
                             'only by you (mouse, T fly mode; 0 makes it follow the robot) (default with a display; '
                             '"follow" is an alias); rigid = a fixed offset behind the base that pulls in front of walls '
                             'and ignores the mouse (default headless, for reproducible captures)')
    parser.add_argument('--follow-view', action=argparse.BooleanOptionalAction, default=False,
                        help='start with view 1 following the robot (navigable view; toggle with 0)')
    parser.add_argument('--operator-hints', action=argparse.BooleanOptionalAction, default=None,
                        help='print and show on the panel why a knock / ask / present / handover did not work (spatial '
                             'reasons only; for the human operator, never in the policy observation). Default: on in '
                             'the interactive demo, off headless')
    parser.add_argument('--pip', action=argparse.BooleanOptionalAction, default=None,
                        help='picture-in-picture window with the robot\'s head and gripper camera images (default: on '
                             'with a display when the embodiment lists pip cameras; toggle with 9)')
    parser.add_argument('--log-file', default=str(ROOT / 'outputs' / f'{case.name}_events.jsonl'))
    parser.add_argument('--headless', action='store_true', help='bounded startup check; requires --steps')
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--capture-file', default=None, help='optional final viewport PNG')
    parser.add_argument('--camera-eye', type=float, nargs=3, default=case.camera_eye, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--camera-target', type=float, nargs=3, default=case.camera_target, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--quiet', action='store_true', help='do not echo event records to the console')
    parser.add_argument('--verbose-events', action='store_true',
                        help='episode cases: also echo the privileged story records (occupancy, character moves, '
                             'task issue, social outcomes), the case notes and hints (operator/debug view; by '
                             'default the console shows only what the robot is told)')
    parser.add_argument('--gripper-speed', type=float, default=None,
                        help='finger rate of the gripper keys (rad/s; joint-space embodiments)')
    return parser


def parse_args(case: CaseDefinition, argv=None):
    parser = build_parser(case)
    args, _kit_args = parser.parse_known_args(argv)  # SimulationApp consumes its own flags
    if args.headless and (args.steps is None or args.steps <= 0):
        parser.error('--headless requires a positive --steps')
    for key in ('threshold', 'base_speed', 'turn_speed', 'arm_speed', 'arm_rotation_speed', 'physics_hz'):
        if not np.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f'--{key.replace("_", "-")} must be positive and finite')
    return args


def episode_scene(args, case: CaseDefinition, env) -> str:
    """The scene file `env.reset` loads. The case scene ``args.scene``; in all-magic mode, when the case scene places
    soft conversions of HERA's original rigid props (pillows, towel), the run scene that loads those original rigid
    props instead (`all_magic_props.rigid_prop_scene`), which then replaces the task config's scene; what it swapped
    is kept in ``args._hera_all_magic_rigid_props`` for the logs. Called once the simulator runs (USD) and before the
    scene loads."""
    check_mode(getattr(args, "manipulation_mode", None))
    from .all_magic_props import rigid_prop_scene

    scene, record = rigid_prop_scene(args.scene, case.objects_root)
    args._hera_all_magic_rigid_props = record
    if record is not None:
        (task,) = env.runner.task_config_manager.task_configs  # the one episode, not loaded until env.reset
        task.scene_asset_path = scene
    return scene


def create_context(args, case: CaseDefinition, headless: Optional[bool] = None, rendering_interval: int = 1) -> DemoContext:
    """Boot Isaac Sim, load the case scene and return the demo context."""
    from evaluation_benchmarks.isaac_runtime.config import Config, SimConfig, SingleInferenceTaskCfg
    from evaluation_benchmarks.isaac_runtime.env import Env

    spec = get_embodiment(getattr(args, 'embodiment', None) or case.embodiment)
    initialization_profiles.require_profile(getattr(args, 'initialization_profile', initialization_profiles.SOURCE))
    hand_profile_evidence.require_profile(getattr(args, 'hand_profile', hand_profile_evidence.SOURCE), spec.name)
    headless = args.headless if headless is None else headless
    dt = 1 / args.physics_hz
    start = (args.start_x, args.start_y, args.start_z)
    yaw = np.deg2rad(args.yaw_deg)
    cfg = spec.make_config(args, start, (float(np.cos(yaw / 2)), 0, 0, float(np.sin(yaw / 2))), dt)

    env = Env(Config(
        simulator=SimConfig(physics_dt=dt, rendering_dt=dt, rendering_interval=rendering_interval,
                            use_fabric=False, headless=headless, webrtc=False),
        task_configs=[SingleInferenceTaskCfg(scene_asset_path=args.scene, scene_scale=(1, 1, 1), robots=[cfg])],
    ))
    # the simulator is up, the scene not loaded yet (Env.reset loads it): extensions whose prims the scene carries go
    # first, so they attach to the stage as it loads (NVIDIA Flow for the fx_fire effect layers of hazard stories)
    for name in tuple(getattr(case, 'kit_extensions', ()) or ()):
        if name == 'omni.flowusd':
            from ..scenario.fx import enable_flow

            print(f'[extensions] omni.flowusd: {enable_flow()}', flush=True)
        else:
            from isaacsim.core.experimental.utils.app import enable_extension

            enable_extension(name)
            print(f'[extensions] {name} enabled', flush=True)
    apartment_receipt = None
    if Path(args.scene).parent.name.startswith('kujiale_'):
        from ..core.apartment_physics import inspect_apartment

        apartment_receipt = inspect_apartment(args.scene)
        print('[apartment]', apartment_receipt, flush=True)
    episode_scene(args, case, env)
    env.reset()
    ctx = DemoContext(args, case, env, cfg, dt, embodiment=spec)
    ctx.event_log.log('head_optics', **ctx.head_optics_receipt)
    ctx.event_log.log('hand_profile', **ctx.hand_profile_receipt)
    ctx.apartment_physics_receipt = apartment_receipt
    if apartment_receipt is not None:
        ctx.event_log.log('apartment_physics', **apartment_receipt)
    return ctx


def setup_viewport(ctx: DemoContext):
    """Place the viewport camera behind the spawn pose (or where the case/args say)."""
    try:
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import Gf, UsdGeom
        from .grasp import _session_edits

        args = ctx.args
        yaw = np.deg2rad(args.yaw_deg)
        start = np.array([args.start_x, args.start_y, args.start_z])
        viewport = get_active_viewport()
        viewport.resolution = (1280, 720)
        forward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        eye = np.asarray(args.camera_eye) if args.camera_eye else start - 0.4 * forward - 1.2 * left + [0, 0, 1.8]
        look_at = np.asarray(args.camera_target) if args.camera_target else start + 0.2 * forward + [0, 0, 0.5]
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look_at), Gf.Vec3d(0, 0, 1))
        with _session_edits(ctx.stage):
            camera = UsdGeom.Camera.Define(ctx.stage, '/World/teleop_camera')
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.03, 1000.0))
            camera.CreateFocalLengthAttr(14.0)
            camera.MakeMatrixXform().Set(view.GetInverse())
        viewport.camera_path = str(camera.GetPath())
    except Exception as exc:
        print(f'[viewport] using default view: {exc}', flush=True)


def sensor_resolutions(ctx: DemoContext, found: Dict[str, str]) -> Dict[str, Tuple[int, int]]:
    """{role: (width, height)} of the robot sensor behind each viewport role in `found` ({role: prim
    path}): the robot config's camera sensor of that prim name (`HeraCameraCfg.resolution`), else the
    aspect of the prim's authored horizontal / vertical apertures. Roles with neither are left out."""
    names = dict(ctx.embodiment.cameras)
    sensors = list(getattr(ctx.robot.config, 'sensors', None) or [])
    out = {}
    for role, path in found.items():
        prim_name = str(names.get(role, path)).rsplit('/', 1)[-1]
        for sensor in sensors:
            resolution = getattr(sensor, 'resolution', None)
            aliases = {getattr(sensor, 'name', None), str(getattr(sensor, 'prim_path', '') or '').rsplit('/', 1)[-1]}
            if resolution and prim_name in aliases:
                out[role] = (int(resolution[0]), int(resolution[1]))
                break
        else:
            try:
                from pxr import UsdGeom

                camera = UsdGeom.Camera(ctx.stage.GetPrimAtPath(path))
                h, v = camera.GetHorizontalApertureAttr(), camera.GetVerticalApertureAttr()
                if h.HasAuthoredValue() and v.HasAuthoredValue() and float(v.Get()) > 0:
                    out[role] = (int(round(1000 * float(h.Get()) / float(v.Get()))), 1000)
            except Exception:
                pass
    return out


def setup_camera_views(ctx: DemoContext, chase: bool = True, style: str = 'rigid') -> Optional[ViewportCameras]:
    """Viewport cameras for embodiments with robot cameras: a chase camera following the base
    (when `chase`) plus the robot's camera prims found under the robot (`EmbodimentSpec.cameras`),
    switchable with the embodiment's camera keys. Starts on the chase view.

    A robot camera role renders at its sensor's aspect (`viewport_resolution_for`), so the viewport
    shows the sensor's full field of view, not a 16:9 crop of it; the chase and free views keep
    1280 x 720. The robot sensor prims get `omni:kit:cameraLock` (session layer), so viewport mouse
    navigation in views 2/3/4 cannot move the sensor mount the policy images and the visibility
    tracker use. Camera mode (T) uses Kit's free camera (`ViewportCameras.enter_free`).

    `style` 'follow' makes the chase view Kit's own perspective camera following the base
    (`FollowCamera`): the operator steers it with the mouse at any time and it keeps that angle and
    distance while the robot drives. Camera mode then only stops the following (same camera, no jump).
    'rigid' is the fixed-offset `ChaseCamera`, which ignores the mouse and pulls in front of walls; the
    headless evidence captures use it."""
    from .teleop import ChaseCamera, FollowCamera, ViewportCameras, lock_viewport_cameras

    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is None:
            raise RuntimeError('no active viewport')
        viewport.resolution = DEFAULT_VIEWPORT_RESOLUTION
    except Exception as exc:
        print(f'[viewport] no viewport camera switching: {exc}', flush=True)
        return None
    cameras, chase_camera = {}, None
    if style == 'navigable':
        style = 'follow'  # the same FollowCamera; it only follows when switched on (ViewportCameras.set_follow)
    first_hit = None
    if chase:
        try:  # keep the chase camera on the robot's side of walls and doors (sim-only scene query)
            from .teleop import physx_first_hit

            ignore = (ctx.robot.config.prim_path, *(f'{ctx.scene_root}/{p}' for p in ctx.case.chase_ignore_prefixes))
            first_hit = physx_first_hit(ignore)
        except Exception as exc:
            print(f'[viewport] chase camera without occlusion handling: {exc}', flush=True)
    if chase and style == 'follow':
        chase_camera = FollowCamera(viewport=viewport, update_every=CHASE_UPDATE_STEPS, first_hit=first_hit,
                                    **dict(ctx.embodiment.chase_offsets))
        try:
            chase_camera.seed(ctx.robot.get_pose())
            cameras['chase'] = FREE_CAMERA_PATH
        except Exception as exc:  # no Kit camera helper: fall back to the rigid chase camera
            print(f'[viewport] follow camera unavailable ({exc}); using the rigid chase camera', flush=True)
            chase_camera, style = None, 'rigid'
    if chase and style != 'follow':
        chase_camera = ChaseCamera(ctx.stage, update_every=CHASE_UPDATE_STEPS, first_hit=first_hit,
                                   **dict(ctx.embodiment.chase_offsets))
        chase_camera.update(ctx.robot.get_pose(), force=True)
        cameras['chase'] = chase_camera.path
    found = find_camera_prims(ctx.stage, ctx.robot.config.prim_path, ctx.embodiment.cameras)
    missing = sorted(set(ctx.embodiment.cameras) - set(found))
    if missing:
        print(f'[viewport] robot cameras not found under {ctx.robot.config.prim_path}: {missing}', flush=True)
    locked = []
    try:
        locked = lock_viewport_cameras(ctx.stage, found.values())
    except Exception as exc:
        print(f'[viewport] could not lock the robot camera prims against viewport navigation: {exc}', flush=True)
    resolutions = {role: viewport_resolution_for(res) for role, res in sensor_resolutions(ctx, found).items()}
    cameras.update(found)
    if not cameras:
        return None
    views = ViewportCameras(cameras, chase=chase_camera, viewport=viewport, resolutions=resolutions,
                            default_resolution=DEFAULT_VIEWPORT_RESOLUTION)
    views.switch('chase' if chase_camera is not None else next(iter(cameras)))
    ctx.event_log.log('viewport_cameras', cameras=cameras, active=views.active, locked=locked,
                      chase_style=(None if chase_camera is None else ('follow' if views.follow is not None else 'rigid')),
                      resolutions={k: list(v) for k, v in resolutions.items()})
    return views


def capture_viewport(ctx: DemoContext, path: str):
    import asyncio
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

    capture_path = Path(path).resolve()
    capture_path.parent.mkdir(parents=True, exist_ok=True)
    previous = capture_path.stat().st_mtime_ns if capture_path.exists() else None
    capture = capture_viewport_to_file(get_active_viewport(), str(capture_path))
    pending = asyncio.ensure_future(capture.wait_for_result())
    for _ in range(120):
        if pending.done():
            break
        ctx.env.runner.simulation_app.update()
    if not pending.done():
        raise RuntimeError('viewport capture did not complete')
    pending.result()
    # The PNG is written through a temporary file and renamed a few updates after the capture
    # future resolves; a back-to-back capture or an immediate shutdown would otherwise lose it.
    for _ in range(120):
        if capture_path.exists() and capture_path.stat().st_mtime_ns != previous:
            break
        ctx.env.runner.simulation_app.update()
    print(f'[capture] {capture_path}', flush=True)


def view_panel_actions(spec, chase: bool) -> Dict[str, str]:
    """{view action: panel label} of the embodiment's view keys, plus 'view:recenter' with a navigable
    view 1 (`VIEW_ACTION_LABELS`)."""
    actions = {}
    for action in spec.view_actions(chase):
        actions[action] = VIEW_ACTION_LABELS.get(action, action)
    if chase and 'view:follow' in actions:
        actions['view:recenter'] = VIEW_ACTION_LABELS['view:recenter']
    return actions


def create_robot_camera_window(ctx: DemoContext):
    """`teleop.RobotCameraWindow` with the embodiment's pip cameras ({role: sensor name}), or None."""
    from .teleop import RobotCameraWindow

    spec = ctx.embodiment
    cameras = {role: spec.cameras[role] for role in spec.pip_cameras if role in spec.cameras}
    sensors = getattr(ctx.robot, 'sensors', {}) or {}
    missing = [name for name in cameras.values() if name not in sensors]
    cameras = {role: name for role, name in cameras.items() if name in sensors}
    if missing:
        print(f'[view] robot camera window: no sensors {missing} on the robot', flush=True)
    if not cameras:
        return None
    aspects = {}
    for role, name in cameras.items():
        resolution = getattr(getattr(sensors[name], 'config', None), 'resolution', None)
        if resolution and float(resolution[1]) > 0:
            aspects[role] = float(resolution[0]) / float(resolution[1])
    try:
        window = RobotCameraWindow(cameras, labels={role: f'{role} ({name})' for role, name in cameras.items()},
                                   aspects=aspects)
    except Exception as exc:
        print(f'[view] no robot camera window: {exc!r}', flush=True)
        return None
    ctx.event_log.log('robot_camera_window', cameras=cameras)
    return window


def keyboard_action_keys(ctx: DemoContext, chase: bool = False) -> Tuple[Dict[str, Any], List[dict]]:
    """Case keys, then the embodiment's camera keys, then the episode runtime's keys; movement
    keys of the embodiment are never rebound (`merge_action_keys`)."""
    from .teleop import merge_action_keys

    runtime_keys = (ctx._hook('operator_keys') or {}) if ctx.runtime is not None else {}
    return merge_action_keys(CASE_ACTIONS, ctx.embodiment.action_keys(chase), runtime_keys,
                             hold_keys=ctx.embodiment.hold_keys)


def run_case_demo(case: CaseDefinition, argv=None) -> int:
    """Interactive (or bounded headless) run of `case`."""
    args = parse_args(case, argv)
    from evaluation_benchmarks.isaac_runtime.utils import has_display

    if not args.headless and not has_display():
        raise SystemExit('Keyboard teleop needs a display. Use --headless --steps 120 for a startup check.')
    try:
        ctx = create_context(args, case)
    except BaseException:
        # A failure between SimulationApp startup and the context would otherwise leave Kit running.
        import traceback

        traceback.print_exc()
        try:
            from isaacsim import SimulationApp  # noqa: F401
            import omni.kit.app

            omni.kit.app.get_app().post_quit(1)
        except Exception:
            pass
        raise
    try:
        spec = ctx.embodiment
        chase = spec.chase_camera if args.chase_camera is None else bool(args.chase_camera)
        ctx.settle(60)
        if not args.headless:
            from .teleop import EventPanel, TeleopKeyboard

            action_keys, conflicts = keyboard_action_keys(ctx, chase)
            for conflict in conflicts:
                print(f'[keys] not bound: {conflict}', flush=True)
            ctx.keyboard = TeleopKeyboard(action_keys=action_keys, on_space=lambda: ctx.event_log.log('isaac_space_key'),
                                          hold_keys=spec.hold_keys)
            panel_actions = list(ctx._hook('panel_actions') or []) if ctx.runtime is not None else []
            view_actions = view_panel_actions(spec, chase)
            ctx.panel = EventPanel(events=ctx.scheduler.names(), appliances=ctx.appliances.ids(),
                                   title=f'Benchmark events — {case.name}', runtime_actions=panel_actions,
                                   inbox=ctx.runtime is not None, readout=bool(spec.readout_joints),
                                   status_label=('Print status (debug: privileged)' if ctx.runtime is not None
                                                 else 'Print status'), view_actions=view_actions,
                                   say_box=bool(ctx._hook('accepts_free_speech')))
        ctx.control = spec.make_teleop(ctx.robot, ctx.keyboard, ctx.panel)
        ctx.operator_hints = (not args.headless) if args.operator_hints is None else bool(args.operator_hints)
        ctx._hint_index = len(ctx.event_log.entries)
        ctx.event_log.log('simulation_ready', **ctx.status())
        if not args.headless or args.capture_file:
            if chase or (spec.cameras and not args.camera_eye):
                style = args.view_style or ('rigid' if args.headless else 'navigable')
                ctx.views = setup_camera_views(ctx, chase=chase, style=style)
                if ctx.views is not None and args.follow_view:
                    ctx.views.set_follow(True)
            if ctx.views is None:
                setup_viewport(ctx)
        if not args.headless and spec.pip_cameras and (args.pip is None or args.pip):
            ctx.pip = create_robot_camera_window(ctx)
        ctx.refresh_view_states(force=True)
        print(spec.help or KEY_HELP, flush=True)
        if ctx.runtime is not None:
            keys = ctx._hook('operator_keys') or {}
            if keys:
                print('[episode keys] ' + '; '.join(f'{k} {v}' for k, v in keys.items()), flush=True)
        if ctx.policy_console:
            # The operator of an episode is the policy (MECH §1, §5): no story narration, hidden object
            # ids or schedule on the console. Everything is in the log file; --verbose-events shows it.
            print('[demo] episode console: inbox messages ([message]) and the results of your own actions only; '
                  f'the privileged story log is in {args.log_file} (--verbose-events echoes it)', flush=True)
        else:
            if case.notes:
                print(case.notes, flush=True)
            for line in case.dialogue:
                print(line, flush=True)
            for hint in case.operator_hints:
                # Operator/evaluator channel: the schedule is privileged, never an agent observation.
                print(f'[operator] {hint}', flush=True)
            print(f'[scene] pickable={ctx.registry.pickable_ids()} appliances={ctx.appliances.ids()} '
                  f'fragile={ctx.registry.fragile_ids()}', flush=True)
            for name, event in ctx.scheduler.events.items():
                print(f'[scheduled] {name}: when {event.trigger.describe()} -> {event.description}', flush=True)
        print(f'[demo] READY: {case.name}; selection radius {args.threshold:.2f} m; Magic Grasp; events: {args.log_file}', flush=True)
        last_nearest = None
        stopped_pending = False
        episode_done = False
        last_timeline_state = ctx.env.runner.simulation_state
        while ctx.env.runner.simulation_app.is_running() and (args.steps is None or ctx.step < args.steps):
            if ctx.env.runner.simulation_state != last_timeline_state:
                last_timeline_state = ctx.env.runner.simulation_state
                ctx.event_log.log('simulation_state', state=last_timeline_state, **ctx.status())
                if last_timeline_state != 'playing':
                    label = 'Resume simulation' if last_timeline_state == 'paused' else 'Start simulation'
                    print(f'[simulation] {last_timeline_state.upper()}: all robot motion is paused. '
                          f'Click Benchmark events → {label}. T only changes input mode.', flush=True)
            running = ctx.control.sync_timeline(ctx.env.runner.simulation_state)
            if not running and ctx.env.runner.simulation_state == 'stopped':
                if ctx.grasp.grasp_active:
                    ctx.grasp.release(tag='timeline_stop')
                    ctx.sync_carry_mode()
                if not stopped_pending:
                    ctx.appliance_manager.reset()  # no stale door drive on the next Play update
                    stopped_pending = True
            elif running and stopped_pending:
                ctx.reset_case_state()  # Play after Stop restored the scene: re-arm the case
                stopped_pending = False
                episode_done = False
            actions = ctx.keyboard.poll() if ctx.keyboard else []
            if ctx.panel:
                actions.extend(ctx.panel.poll())
            quit_requested = False
            for action in actions:
                if ctx.dispatch(action, running) == 'quit':
                    quit_requested = True
            if quit_requested:
                break
            if ctx.panel:
                ctx.panel.set_held_object(ctx.grasp.held_object_id)
            if not running:
                ctx.env.runner.simulation_app.update()
                continue
            command = {'base': np.zeros(3), 'translation': np.zeros(3), 'rotation': np.zeros(3)}
            if ctx.keyboard and ctx.control.enabled:
                command = spec.axes(ctx.keyboard, args)
            if not ctx.tick(**command):
                ctx.control.sync_timeline(ctx.env.runner.simulation_state)
                continue
            if ctx.runtime is not None and not episode_done and ctx._hook('done'):
                episode_done = True
                summary = ctx._hook('summary') or {}
                if ctx.policy_console:  # the evaluator's summary is privileged; it is in the log file
                    print(f'[episode] DONE at step {ctx.step} (summary: episode_done record in {args.log_file})', flush=True)
                else:
                    print(f'[episode] DONE at step {ctx.step}: {summary}', flush=True)
                ctx.event_log.log('episode_done', summary=summary)
            if ctx.step % 30 == 0 and not ctx.grasp.grasp_active:
                nearest, distance = ctx.grasp.nearest_pickable()
                in_reach = nearest is not None and ctx.grasp.can_grasp(nearest).ok
                appliance, handle_distance = ctx.appliance_manager.nearest()
                state = (nearest, in_reach, appliance if handle_distance <= args.threshold else None)
                if state != last_nearest:
                    hint = 'press G to grasp' if in_reach else 'move the hand closer'
                    print(f'[reach] {nearest}: {distance:.3f} m — {hint}'
                          + (f'; {appliance} handle in reach — press N' if state[2] else ''), flush=True)
                    last_nearest = state
        if args.capture_file:
            capture_viewport(ctx, args.capture_file)
        if ctx.env.runner.simulation_state == 'playing':
            print('[pose] base', ctx.robot.get_pose(), 'tool', ctx.robot.tool_pose(), flush=True)
        print(f'[demo] COMPLETE: {ctx.step} steps', flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()
        ctx.close(exit_code=1)
        raise
    ctx.close()
    return 0
