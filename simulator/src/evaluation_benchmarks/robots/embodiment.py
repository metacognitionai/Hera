"""Embodiment registry: everything the shared case runtime assumes about a robot, in one place.

`manipulation.demo` (DemoContext, create_context, run_case_demo) used to be written against the
Ridgeback + Franka: it imported `make_ridgeback_config`, built a Cartesian `TeleopSession`, mapped
the keys to a holonomic base plus a 6-DoF tool target, homed the arm through the robot's private
`_arm_indices` and let `GraspManager` guess the robot root and finger links from a flat link
hierarchy. An `EmbodimentSpec` names each of those decisions, so a case chooses its robot with
`CaseDefinition.embodiment` (or `--embodiment`) and the runtime stays embodiment-agnostic:

* ``make_config(args, position, orientation_wxyz, dt) -> RobotCfg`` - the robot config;
* ``hand_link`` / ``tool_offset`` - the end-effector reference link and the grasp
  point in that link's frame (the robot config's own ``hand_link`` / ``tool_offset`` win when it
  defines them, so ``--robot-usd`` variants keep their values);
* ``eef_contact_links`` - legacy end-effector geometry metadata; never contact filters (None uses
  embodiment-defined contact link list);
* ``holonomic`` - False for a differential-drive base (the strafe command is dropped);
* ``make_teleop(robot, keyboard, panel)`` - the teleop session (TeleopSession API);
* ``hold_keys`` / ``key_axes(keyboard, args) -> dict`` - held movement keys and how they become the
  keyword arguments of ``DemoContext.tick`` (``base``/``translation``/``rotation`` for a Cartesian
  arm, ``base``/``joint_rates`` for a joint-space one);
* ``home(robot)`` - one control step of the joint-space home posture (``H`` key);
  ``home_steps(robot, dt) -> int`` - how many control steps homing may take (None: the fixed
  `DEFAULT_HOME_STEPS`, 2 s at 120 Hz), and ``home_reached(robot) -> bool`` - whether the *measured*
  joints are at the home posture (None: homing is purely timed). With both, H ends as soon as the
  joints arrive, or at the timeout;
  ``home_pose(robot) -> dict`` - the homing target, which a teleop session with `finish_homing` keeps
  as its target on arrival (instead of freezing the last hundredths short of it);
* ``cameras`` / ``camera_keys`` / ``chase_camera`` - robot camera prims (by prim name, searched
  under the robot prim, so nesting does not matter) the viewport can switch to, and whether the
  demo viewport follows the base;
* ``readout_joints`` - logical joints shown live in the operator panel (empty: no readout, the rooms
  0003/0004 panel); ``footprint_radius_m`` - the base's swept radius about its origin, for scenario
  code that needs the robot's size (None: unknown);
* ``gesture_probe_points`` / ``gripper_value`` / ``gripper_closed_below`` / ``arm_axis_xy`` - the embodied
  social actions (`scenario.gestures`), and ``place_base(robot, xy, yaw)`` / ``set_arm_pose(robot, pose)``
  - the reset-time skill presets (`scenario.skills`): all optional, None = unsupported.

Nothing here imports pxr/omni at module level: the registry is usable before SimulationApp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from evaluation_benchmarks.manipulation.teleop import (
    TeleopKeyboard, TeleopSession, rfranka_joint_session as rfranka_teleop,
)

DEFAULT_EMBODIMENT = 'ridgeback_franka'
DEFAULT_CAMERA_KEYS = {'1': 'chase', '2': 'head', '3': 'gripper', '4': 'nav'}
DEFAULT_HOME_STEPS = 240  # 2 s at 120 Hz: the Ridgeback's joint-space return to its tucked home posture


@dataclass(frozen=True)
class EmbodimentSpec:
    name: str
    make_config: Callable[[Any, Sequence[float], Sequence[float], float], Any]
    hand_link: str
    tool_offset: Optional[Tuple[float, float, float]] = None  # None: the robot config's tool_offset
    eef_contact_links: Optional[Tuple[str, ...]] = None  # None: embodiment-defined contact links
    holonomic: bool = True
    make_teleop: Callable[..., Any] = TeleopSession
    hold_keys: Tuple[str, ...] = TeleopKeyboard.HOLD_KEYS
    key_axes: Optional[Callable[[Any, Any], Dict[str, Any]]] = None
    home: Optional[Callable[[Any], None]] = None
    home_steps: Optional[Callable[[Any, float], int]] = None  # (robot, dt) -> homing timeout in steps
    home_reached: Optional[Callable[[Any], bool]] = None  # robot -> measured joints at the home posture
    home_pose: Optional[Callable[[Any], Dict[str, float]]] = None  # robot -> the homing target (logical joints)
    cameras: Mapping[str, str] = field(default_factory=dict)  # role -> camera prim name (or relative path)
    camera_keys: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_CAMERA_KEYS))
    chase_camera: bool = False
    chase_offsets: Mapping[str, float] = field(default_factory=dict)  # ChaseCamera keyword overrides
    # operator view toggles {key: 'view:<action>'} (demo.DemoContext.view_action: 'view:follow', 'view:pip',
    # 'view:look_at_gripper'); empty: none, the room 0003/0004 Ridgeback demos
    view_keys: Mapping[str, str] = field(default_factory=dict)
    pip_cameras: Tuple[str, ...] = ()  # roles of `cameras` shown in the demo's robot camera window
    readout_joints: Tuple[str, ...] = ()  # logical joints of the panel's live readout (empty: none)
    footprint_radius_m: Optional[float] = None  # swept base radius about the base origin
    help: Optional[str] = None  # operator key help printed at demo start (None: the demo module doc)
    description: str = ''
    # --- embodied social actions (scenario.gestures; all optional: None = unsupported) ---------------
    gesture_probe_points: Optional[Callable[[Any], Any]] = None  # robot -> (N, 3) end-effector collider points
    gripper_value: Optional[Callable[[Any], Optional[float]]] = None  # robot -> measured gripper opening (own unit)
    gripper_closed_below: Optional[float] = None  # gripper_value at or below this reads 'closed'
    arm_axis_xy: Optional[Tuple[float, float]] = None  # base-frame direction the arm reaches (a side arm)
    # robot -> [{'link', 'center', 'half', 'rotation'}]: every link collider as a world oriented box (the skill
    # presets' penetration check, eval-modes review R8 / EM-05)
    collider_boxes: Optional[Callable[[Any], Any]] = None
    # --- skill presets (scenario.skills; optional: None = unsupported) -----------------------------
    place_base: Optional[Callable[[Any, Tuple[float, float], float], Any]] = None  # (robot, world xy, yaw) teleport
    set_arm_pose: Optional[Callable[[Any, Dict[str, float]], Any]] = None  # (robot, {group: value}) immediate

    # -- values that the robot config may override ----------------------------------------------

    def hand_link_for(self, cfg) -> str:
        return getattr(cfg, 'hand_link', None) or self.hand_link

    def tool_offset_for(self, cfg) -> Tuple[float, float, float]:
        offset = getattr(cfg, 'tool_offset', None)
        if offset is None:
            offset = self.tool_offset
        if offset is None:
            raise ValueError(f'embodiment {self.name!r}: no tool_offset in the spec or the robot config')
        return tuple(float(v) for v in offset)

    def eef_contact_links_for(self, cfg) -> Optional[Tuple[str, ...]]:
        links = getattr(cfg, 'eef_contact_links', None)
        if links is None:
            links = self.eef_contact_links
        return None if links is None else tuple(links)

    # -- operator bindings ----------------------------------------------------------------------

    def camera_roles(self, chase: Optional[bool] = None) -> Tuple[str, ...]:
        chase = self.chase_camera if chase is None else bool(chase)
        return (('chase',) if chase else ()) + tuple(self.cameras)

    def action_keys(self, chase: Optional[bool] = None) -> Dict[str, str]:
        """Viewport camera keys ('1' -> 'camera:chase', ...) for the roles this embodiment has, plus its
        view toggle keys (`view_actions`)."""
        roles = self.camera_roles(chase)
        keys = {}
        if len(roles) >= 2:  # else nothing to switch between
            keys = {key: f'camera:{role}' for key, role in self.camera_keys.items() if role in roles}
        wanted = set(self.view_actions(chase))
        keys.update({key: action for key, action in self.view_keys.items() if action in wanted})
        return keys

    def view_actions(self, chase: Optional[bool] = None) -> Tuple[str, ...]:
        """The view toggles of `view_keys` that apply: 'view:follow' needs the chase view, 'view:pip' pip
        cameras."""
        chase = self.chase_camera if chase is None else bool(chase)
        out = []
        for action in self.view_keys.values():
            if action == 'view:follow' and not chase:
                continue
            if action == 'view:pip' and not any(role in self.cameras for role in self.pip_cameras):
                continue
            out.append(action)
        return tuple(out)

    def axes(self, keyboard, args) -> Dict[str, Any]:
        return (self.key_axes or ridgeback_key_axes)(keyboard, args)

    def apply_home(self, robot) -> None:
        (self.home or ridgeback_home)(robot)

    def travel_pose(self, robot) -> Dict[str, float]:
        """The pose a skill preset's ``arm: travel`` means: the spec's homing target (`home_pose`), else the
        robot's own travel / home pose (`robot_travel_pose`). Robot-agnostic callers use this, never a
        robot-specific helper (eval-modes invariant I7, review EM-13)."""
        if self.home_pose is not None:
            return dict(self.home_pose(robot) or {})
        return robot_travel_pose(robot)

    def homing_steps(self, robot, dt: float) -> int:
        """Timeout (control steps) for one H press from the robot's current joints."""
        if self.home_steps is None:
            return DEFAULT_HOME_STEPS
        return max(1, int(self.home_steps(robot, float(dt))))

    @property
    def homing_is_measured(self) -> bool:
        return self.home_reached is not None

    def is_home(self, robot) -> Optional[bool]:
        """Measured joints at the home posture (None: this embodiment homes on a timer only)."""
        return None if self.home_reached is None else bool(self.home_reached(robot))


def link_path(robot, name: str) -> str:
    """Absolute prim path of link `name`: `robot.link_path` resolves nested hierarchies;
    robots without it (Ridgeback: every link is a direct child) use `robot.path`."""
    resolver = getattr(robot, 'link_path', None)
    return resolver(name) if callable(resolver) else robot.path(name)


# ----------------------------------------------------------------------
# Ridgeback + Franka (rooms 0003 / 0004): the pre-registry code path, verbatim
# ----------------------------------------------------------------------

def ridgeback_config(args, position, orientation, dt):
    from evaluation_benchmarks.robots.ridgeback_franka import make_ridgeback_config

    extra = {'usd_path': args.robot_usd} if getattr(args, 'robot_usd', None) else {}
    return make_ridgeback_config(
        position=position, orientation=orientation,
        control_dt=dt, max_base_speed=args.base_speed, max_base_yaw_speed=args.turn_speed,
        urdf_path=getattr(args, 'urdf', None), description_path=getattr(args, 'robot_description', None), **extra,
    )


def ridgeback_key_axes(keyboard, args) -> Dict[str, Any]:
    """Holonomic base (W/S forward, Q/E strafe, A/D yaw) and a Cartesian tool target in the arm-base
    frame (I/K, J/L, U/O translate; Z/C, UP/DOWN, LEFT/RIGHT roll/pitch/yaw)."""
    base = keyboard.axes((('W', 'S'), ('Q', 'E'), ('A', 'D'))) * [args.base_speed, args.base_speed, args.turn_speed]
    translation = keyboard.axes((('I', 'K'), ('J', 'L'), ('U', 'O'))) * args.arm_speed
    rotation = keyboard.axes((('Z', 'C'), ('UP', 'DOWN'), ('LEFT', 'RIGHT'))) * args.arm_rotation_speed
    return {'base': base, 'translation': translation, 'rotation': rotation}


def ridgeback_home(robot) -> None:
    """Joint-position targets of `RidgebackFrankaCfg.arm_home` on the 7 arm joints."""
    from evaluation_benchmarks.isaac_runtime.articulation import ArticulationAction

    robot.articulation.apply_action(ArticulationAction(
        joint_positions=np.asarray(robot.config.arm_home, dtype=float), joint_indices=robot._arm_indices))


RIDGEBACK_FRANKA = EmbodimentSpec(
    name='ridgeback_franka', make_config=ridgeback_config, hand_link='panda_hand', tool_offset=(0.0, 0.0, 0.10335),
    eef_contact_links=None, holonomic=True, make_teleop=TeleopSession, hold_keys=TeleopKeyboard.HOLD_KEYS,
    key_axes=ridgeback_key_axes, home=ridgeback_home, cameras={}, chase_camera=False,
    description='Clearpath Ridgeback + Franka Panda (virtual planar base, PINK Cartesian IK)',
)


# ----------------------------------------------------------------------
# Rfranka (from 2026-10-19): the Ridgeback + Franka with the chassis shrunk, a pan / tilt head on a mast and the
# HERA sensor suite (robots/rfranka/config/rfranka.yaml; evaluation_benchmarks.robots.rfranka, imported lazily)
# ----------------------------------------------------------------------

def rfranka_config(args, position, orientation, dt):
    from evaluation_benchmarks.robots.rfranka import make_rfranka_config

    kwargs = dict(position=position, orientation=orientation, control_dt=dt)
    for field_name, arg in (('max_base_speed', 'base_speed'), ('max_base_yaw_speed', 'turn_speed')):
        value = getattr(args, arg, None)
        if value is not None:
            kwargs[field_name] = value
    if getattr(args, 'robot_usd', None):
        kwargs['usd_path'] = args.robot_usd
    kwargs['hand_profile']=getattr(args,'hand_profile','source_independent_v1')
    return make_rfranka_config(**kwargs)


def rfranka_home(robot) -> None:
    """The arm's home posture (as the Ridgeback) and the head's home pan / tilt."""
    from evaluation_benchmarks.isaac_runtime.articulation import ArticulationAction

    ridgeback_home(robot)
    head = getattr(robot.config, 'head_home', None)
    indices = getattr(robot, '_head_indices', None)
    if head and indices:
        robot.articulation.apply_action(ArticulationAction(joint_positions=np.asarray(head, dtype=float),
                                                           joint_indices=indices))


def rfranka_gripper_value(robot) -> Optional[float]:
    """The finger gap the operate gesture reads (m): the smaller of the measured and the commanded gap - fingers
    closed on a handle stop at its thickness (a 2.5 cm fridge bar), yet the hand has closed on it (the pure-VLA door
    check, 2026-10-26)."""
    opening = getattr(robot, 'gripper_opening', None)
    if not callable(opening):
        return None
    command = getattr(robot, 'gripper_command', None)
    commanded = command() if callable(command) else None
    measured = float(opening())
    return measured if commanded is None else min(measured, float(commanded))


RFRANKA = EmbodimentSpec(
    name='rfranka', make_config=rfranka_config, hand_link='panda_hand', tool_offset=(0.0, 0.0, 0.10335),
    eef_contact_links=('panda_hand', 'panda_leftfinger', 'panda_rightfinger'), holonomic=True,
    make_teleop=rfranka_teleop, hold_keys=TeleopKeyboard.HOLD_KEYS, key_axes=ridgeback_key_axes, home=rfranka_home,
    cameras={'head': 'head_rgbd', 'gripper': 'gripper_rgbd'}, chase_camera=True, pip_cameras=('head', 'gripper'),
    view_keys={'0': 'view:follow', '9': 'view:pip'},
    # chassis 0.42 x 0.36 m about base_link (Robots/rfranka/build_report.json footprint_radius_about_base_origin_m)
    footprint_radius_m=0.28,
    description=('Rfranka: Ridgeback (chassis shrunk to 0.42 x 0.36 m, virtual omnidirectional base) + Franka Panda; '
                 'pan / tilt D435if head on a mast, D405 hand camera, front + rear UST-10LX 270 deg scans, base IMU'),
    gripper_value=rfranka_gripper_value, gripper_closed_below=0.01,
)


def robot_travel_pose(robot) -> Dict[str, float]:
    """A robot's doorway-safe carrying pose, duck-typed: `robot.travel_pose` (callable or dict), else
    `config.travel`, else `config.home` (logical joint groups; {} when the robot defines none). The generic
    fallback of `EmbodimentSpec.travel_pose`."""
    pose = getattr(robot, 'travel_pose', None)
    pose = pose() if callable(pose) else pose
    config = getattr(robot, 'config', None)
    for candidate in (pose, getattr(config, 'travel', None), getattr(config, 'home', None)):
        if candidate:
            return {str(k): float(v) for k, v in dict(candidate).items()}
    return {}


EMBODIMENTS: Dict[str, EmbodimentSpec] = {RIDGEBACK_FRANKA.name: RIDGEBACK_FRANKA, RFRANKA.name: RFRANKA}


def get_embodiment(name: Optional[str] = None) -> EmbodimentSpec:
    """Spec by name (None -> the default Ridgeback + Franka)."""
    if isinstance(name, EmbodimentSpec):
        return name
    key = name or DEFAULT_EMBODIMENT
    try:
        return EMBODIMENTS[key]
    except KeyError:
        raise KeyError(f'unknown embodiment {key!r}; registered: {sorted(EMBODIMENTS)}') from None


def register_embodiment(spec: EmbodimentSpec, replace: bool = False) -> EmbodimentSpec:
    if spec.name in EMBODIMENTS and not replace:
        raise ValueError(f'embodiment {spec.name!r} is already registered')
    EMBODIMENTS[spec.name] = spec
    return spec
