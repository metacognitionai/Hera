"""`HeraEnv`: a HERA episode as a gymnasium environment for VLA / learned-policy evaluation.

A policy drives the robot of any HERA `CaseDefinition` with an episode runtime. The environment wraps
the verified in-process API: `manipulation.demo.create_context` boots Isaac Sim and the case (the robot
is spawned by the episode), `DemoContext.tick` is one physics step (120 Hz by default) and
`DemoContext.act` executes a discrete / social action through the episode runtime; the policy-facing
observation is the runtime's (`ScenarioManager.observation`, MECH section 1). Everything embodiment
specific is an `vla.adapters.ActionAdapter`.

Timing. One `env.step(action)` is one policy step of ``round(physics_hz / control_hz)`` physics substeps
(12 at 120 / 10 Hz); the action is held over the substeps (base velocity) or turned into persistent joint
goals that the teleop session and the robot adapter rate-limit (the path a keyboard operator and
`manipulation.scripted.ScriptedDriver` use). An action CHUNK (a list of actions, a 2-D array, or
``{'actions': chunk}``) executes its actions back to back at `control_hz` and returns the observation
after the last one. With `stop_chunk_on_done`, termination is checked before each physics substep;
remaining substeps and chunk actions are skipped, and partial rows report their actual physics count.

Cameras. Physics substeps do not render (`IsaacBackend` sets the runner's render interval out of reach);
every `step` synchronises the cameras once after its physics (`camera_sync`) and re-reads them; `reset`
repeats that until every selected camera is valid (the first frames after a (re)start are empty).
``obs['camera_valid'][cam]`` marks each image. Camera buffers refresh only on rendered frames.
Rendering alone does not guarantee an up-to-date image because the annotator readback
returns the latest *completed* frame, never the one just issued, and completion takes wall time
(tests/sim_hera_env_render_latency_probe.py: one `RenderingManager.render()` per step shows the previous
step's state, and 2 or 3 back-to-back renders still do). ``camera_sync``:

* ``'orchestrator'`` (default): ``rep.orchestrator.step(rt_subframes, delta_time=0)``, which waits for the
  frame of the current state (no physics step); current on every probed step, ~0.12 s per step;
* ``'distinct'``: plain renders until each camera delivered two new frames since the physics (the second one
  was rendered after the state change), at most 8; current in the probe, ~0.08 s, but timing-based;
* ``'render'``: `renders_per_step` plain renders, fastest (~0.025 s each) but typically one step stale.

Observation (per step; arrays are numpy):

* ``images`` {camera: uint8 H x W x 3 RGB}; ``depth`` {camera: float32 H x W metres, 0 = no data}
  (cameras with depth, `include_depth`); ``camera_valid`` {camera: bool}. Per camera (a value or a
  {camera: value} map): `image_rotate` turns the native frame counter-clockwise by 0 / 90 / 180 / 270
  degrees, then `image_size` (H, W) resizes it, letterboxed (``image_resize='pad'``, default, OpenPI's
  ``resize_with_pad``) or ``'stretch'``; depth is resized nearest-neighbour; ``spec()`` gives the
  matching intrinsics;
* ``proprio`` float32 vector + ``proprio_names``: the adapter's joints, the tool point in the robot base
  frame, the base velocity measured over the last policy step (forward, yaw rate) and whether an object
  is held (no world pose, no odometry);
* ``lidar`` ranges (m; 0 = blocked closer than the minimum range, max_range = no return) and ``imu``
  (the sensor's outputs concatenated) when enabled;
* ``instruction``: the delivered, not yet acknowledged messages of the `instruction_kinds` (requests) in
  delivery order, one ``"<speaker>: <text>"`` line each. Acknowledging (``ack`` / ``ack_all``) is
  optional, never scored, and only removes a message from ``instruction``;
* ``transcript``: every message delivered this episode (all kinds: requests and replies such as "Please
  knock first."), same format, delivery order; it never shrinks, so a memoryless policy keeps the open
  requests and the replies in its prompt (the default OpenPI mapping sends it as ``prompt``);
* ``messages``: the envelopes delivered since the last step; ``action_results``: acknowledgements since
  the last step; ``known_objects`` (ids and classes the cameras recognised); ``held_object``;
  ``sim_time`` (the episode clock, s).

Action: see `vla.adapters` (dict form, flat vector per `action_mode`, `command_id` enum). With
`gripper_grasp`, the gripper value doubles as the grasp trigger: crossing below the threshold (closing)
while nothing is held -> ``grasp``; crossing above it (opening) while holding -> ``release``. The edge is
taken from the measured opening at reset, and a trigger runs after an explicit command of the same row
unless that command already decides the hold (grasp, release, place, deliver, handover). A closing at a
door handle (the operate gesture's grip, `GestureRuntime.operate_candidate`) sends no ``grasp``: the hand
closed on the door, not on whatever object lies within the grasp radius.

Reward ``'none'`` (default) or ``'task_progress'``: +1 per newly completed task. It is derived from the
evaluator's task book, i.e. privileged: a scoring signal, not something the robot could observe.
``terminated`` = the episode runtime ended the episode for a task reason (all tasks done: ``success``);
``truncated`` = a time limit: the runtime's own horizon (reasons in `time_limit_reasons`) or
`max_episode_s` of simulation time. ``info['end_reason']`` names it on the last step; a further `step`
raises `EpisodeOverError` until `reset`. ``info`` never carries privileged state unless
``privileged_info=True`` (then ``info['privileged']`` = the runtime status, the robot's world pose; at the
end ``info['privileged']['summary']`` = the evaluator summary); `evaluator_summary()` is the scoring API.

Reset. The first `reset()` boots Isaac Sim and the episode (minutes on a cold cache); later calls reset
in place exactly like the verified operator reset (`DemoContext.timeline_reset`: timeline Stop / Play,
which restores the physical state, `DemoContext.reset_case_state()`, which re-arms the case and the
episode runtime, the boot's settle, a fresh teleop session), then warm up the cameras
(`reset_settle_syncs` extra syncs let the renderer's temporal history settle on the start view). The
episode is deterministic by construction (scripted arrivals, no sampled parameters): the ``seed`` is
accepted for the gymnasium API and recorded in ``info``, but nothing is drawn from it. Isaac Sim cannot
be booted twice in one process: `close()` ends the simulator (and, with Kit's fast shutdown, the process).
"""
from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import math
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .adapters import ACTION_MODES, COMMANDS, GRIPPER_COMMAND_TYPES, ActionAdapter, make_adapter
from .imaging import (
    check_rotation, pinhole_intrinsics, resize_image, resize_intrinsics, rotate_image, rotate_intrinsics, rotated_hw,
)
from .spaces import JsonSpace, box, describe_space, jsonable, text_space
from .policy_camera_capture import PROFILE as REGISTERED_POLICY_CAMERAS, RENDERS_PER_BATCH
from .camera_capture_alignment import CAMERA_SYNC
from ..manipulation.manipulation_mode import (ALL_MAGIC, COMMAND_DESCRIPTIONS,
                                              STRUCTURED_COMMANDS, check_mode, contract as all_magic_contract,
                                              demo_args as manipulation_demo_args)

from ..core import initialization_profiles
from ..core.assets import REPO_ROOT as ROOT

SPEC_VERSION = 2  # 2: episode_mode (social modes, gestures, auto-ack, the active skill's instruction), reset options
REWARDS = ('none', 'task_progress')
RESIZE_MODES = ('pad', 'stretch')
# non-action keys an OpenPI response carries next to 'actions' (ignored when it is forwarded as an action)
RESPONSE_META_KEYS = ('server_timing', 'policy_timing')
GENERIC_PROPRIO = (('tool_x', 'm'), ('tool_y', 'm'), ('tool_z', 'm'), ('base_v_forward', 'm/s'),
                   ('base_yaw_rate', 'rad/s'), ('holding', '1'))
IMU_COMPONENTS = {'linear_acceleration': (('ax', 'ay', 'az'), 'm/s^2'), 'angular_velocity': (('wx', 'wy', 'wz'), 'rad/s'),
                  'orientation': (('qw', 'qx', 'qy', 'qz'), '1')}
OPTION_KEYS = ('action_mode', 'skill', 'social_mode', 'auto_ack')
EVAL_OPTION_KEYS = ('skill', 'social_mode', 'auto_ack')  # switched through the runtime's reconfigure (no reboot)
#: Explicit settings override the defaults for `HeraEnvConfig.agent_profile`.
AGENT_PROFILES: Dict[str, Dict[str, Any]] = {
    'pure_vla': {'social_mode': {'mode': 'gesture', 'operate': 'gesture'}, 'gripper_grasp': True, 'auto_ack': True,
                 'instruction_kinds': ('instruction', 'reply')},
    'hierarchical': {'social_mode': 'either', 'gripper_grasp': False, 'auto_ack': False,
                     'instruction_kinds': ('instruction',)},
    'scripted': {'social_mode': 'command', 'gripper_grasp': False, 'auto_ack': False,
                 'instruction_kinds': ('instruction',)},
}


# ======================================================================================================
# configuration
# ======================================================================================================

@dataclass
class HeraEnvConfig:
    """How `HeraEnv` builds and runs an episode (module docstring for the semantics)."""

    episode: Optional[str] = 'E08_thick_book@kujiale_0075'   # registered episode (scenario.episode_registry.EPISODES), unless case_factory
    case_factory: Optional[Callable[..., Any]] = None  # (**case_kwargs) -> CaseDefinition; wins over `episode`
    case_kwargs: Dict[str, Any] = field(default_factory=dict)  # extra build_case / case_factory arguments
    profile: Optional[str] = None                 # episode arrival profile (None: the episode's default)
    run_name: Optional[str] = None                # names the runtime's outbox / summary files
    headless: bool = True
    physics_hz: float = 120.0
    initialization_profile: str = initialization_profiles.SOURCE
    head_optics: str = 'source'                  # original or versioned RFranka optical-only offset
    hand_profile: str = 'source_independent_v1'       # versioned physical hand; no changes to policy action layout
    solver_profile: str = 'default'               # retained for serialized VLA configurations
    control_hz: float = 10.0
    action_mode: str = 'joint'                    # 'joint' | 'joint_delta' | 'ee_delta'
    cameras: Tuple[str, ...] = ('head_rgbd', 'gripper_rgbd')
    # per-camera image options: one value for every camera, or {camera: value} (cameras left out: default)
    image_size: Any = None                        # (H, W) after the rotation; None = native
    image_resize: Any = 'pad'                     # 'pad' (letterbox, keeps the aspect; OpenPI) | 'stretch'
    image_rotate: Any = 0                         # counter-clockwise degrees: 0 | 90 | 180 | 270
    include_depth: bool = True
    include_lidar: bool = False
    include_imu: bool = False
    include_proprio: bool = True
    lidar_sensor: Any = None                      # a lidar name or a tuple of names (ranges concatenated in that
                                                  # order); None = the embodiment's (Stretch 'lidar', Rfranka front + rear)
    imu_sensor: str = 'imu'
    max_episode_s: Optional[float] = None         # truncation (simulation seconds since reset)
    reward: str = 'none'                          # 'none' | 'task_progress' (evaluator-derived)
    privileged_info: bool = False
    navigation_evaluation: Optional[Dict[str, str]] = None  # evaluator-side episode/map/output paths
    instruction_kinds: Tuple[str, ...] = ('instruction',)
    assisted_object_skills: bool = False             # explicit assisted comparator, private per-case native trajectory
    assisted_trajectory_index: Optional[str] = None
    assisted_trajectory_index_sha256: Optional[str] = None
    assisted_diagnostic_prefix: bool = False       # private probe only; never a scored/planner tool
    manipulation_mode: str = ALL_MAGIC
    gripper_grasp: bool = False                   # gripper crossing the threshold closing / opening -> grasp / release
    gripper_grasp_threshold: float = 0.5
    time_limit_reasons: Tuple[str, ...] = ('horizon',)  # runtime end reasons reported as truncated
    delta_reference: str = 'goal'                 # joint_delta / ee_delta relative to the goal or the measured state
    ee_forward: str = 'base'                      # ee_delta along-track residual: driven by the base or reported
    delta_goal_lead_steps: float = 5.0
    embodiment: Optional[str] = None              # override the case's embodiment
    demo_args: Tuple[str, ...] = ()               # extra manipulation.demo CLI arguments (e.g. '--threshold', '0.15')
    log_file: Optional[str] = None                # privileged event log (default outputs/vla/<run>_events.jsonl)
    settle_steps: int = 60                        # physics steps after boot / reset before the first observation
    warmup_renders: int = 8                       # camera syncs allowed for the cameras to become valid at reset
    reset_settle_syncs: int = 4                   # extra camera syncs after they are valid (renderer history)
    camera_sync: str = 'orchestrator'             # 'orchestrator' | 'distinct' | 'render' (module docstring)
    renders_per_step: int = 1                     # plain renders per sync with camera_sync='render'
    rt_subframes: int = 1                         # path-tracing subframes per orchestrator step
    stop_chunk_on_done: bool = True
    # Select a skill or leave it unset to run the full episode. Social actions accept
    # 'command', 'gesture', 'either' or a per-action mapping. Auto-acknowledgement accepts
    # False (off), True (reply after 10 s), seconds or a dict. Both default to the episode JSON.
    skill: Optional[str] = None
    social_mode: Any = None
    auto_ack: Any = None
    agent_profile: Optional[str] = None           # 'pure_vla' | 'hierarchical' | 'scripted': defaults of the above

    def __post_init__(self):
        self.manipulation_mode = check_mode(self.manipulation_mode)
        if self.manipulation_mode == ALL_MAGIC and self.assisted_object_skills:
            raise ValueError('all_magic manipulation and the assisted object skills are exclusive')
        if self.assisted_diagnostic_prefix and (not self.assisted_object_skills
                or self.max_episode_s is None or not 0<float(self.max_episode_s)<=120):
            raise ValueError('Private trajectory prefix is diagnostic-only and requires an assisted episode limit of at most120seconds')
        if self.assisted_object_skills:
            from .verified_trajectory import load_case
            if (self.agent_profile is not None or self.gripper_grasp or self.privileged_info
                    or self.physics_hz != 120.0 or self.control_hz != 15.0
                    or not self.assisted_trajectory_index or not self.assisted_trajectory_index_sha256):
                raise ValueError('Assisted skills require a pinned private 18-case trajectory index, public 15/120 Hz control and explicit grasp')
            load_case(self.assisted_trajectory_index, self.assisted_trajectory_index_sha256, self.episode)
        elif self.assisted_trajectory_index is not None or self.assisted_trajectory_index_sha256 is not None:
            raise ValueError('Private trajectories are only available in the explicit assisted comparator')
        if self.agent_profile is not None:
            if self.agent_profile not in AGENT_PROFILES:
                raise ValueError(f'agent_profile must be one of {sorted(AGENT_PROFILES)}, got {self.agent_profile!r}')
            defaults = {f.name: f.default for f in dataclasses.fields(self)}
            for key, value in AGENT_PROFILES[self.agent_profile].items():
                if getattr(self, key) == defaults[key]:  # a field left at its default takes the profile's value
                    setattr(self, key, copy.deepcopy(value))
        self.cameras = tuple(self.cameras or ())
        self.instruction_kinds = tuple(self.instruction_kinds or ())
        self.time_limit_reasons = tuple(self.time_limit_reasons or ())
        self.demo_args = tuple(str(a) for a in (self.demo_args or ()))
        size = self.image_size
        if isinstance(size, Mapping):
            self.image_size = {str(k): (None if v is None else tuple(int(x) for x in v)) for k, v in size.items()}
        elif size is not None:
            self.image_size = tuple(int(v) for v in size)
        if isinstance(self.image_resize, Mapping):
            self.image_resize = {str(k): str(v) for k, v in self.image_resize.items()}
        if isinstance(self.image_rotate, Mapping):
            self.image_rotate = {str(k): int(v) for k, v in self.image_rotate.items()}
        elif self.image_rotate is None:
            self.image_rotate = 0

    # per-camera image options ------------------------------------------------------------------------
    @staticmethod
    def _per_camera(value, camera: str, default):
        if isinstance(value, Mapping):
            return value.get(camera, default)
        return default if value is None else value

    def camera_image_size(self, camera: str) -> Optional[Tuple[int, int]]:
        size = self._per_camera(self.image_size, camera, None)
        return None if size is None else tuple(int(v) for v in size)

    def camera_resize(self, camera: str) -> str:
        return str(self._per_camera(self.image_resize, camera, 'pad'))

    def camera_rotation(self, camera: str) -> int:
        return check_rotation(self._per_camera(self.image_rotate, camera, 0))

    @classmethod
    def with_profile(cls, name: str, **explicit) -> 'HeraEnvConfig':
        """A config with agent profile `name`'s defaults (`AGENT_PROFILES`); every explicit keyword wins,
        also one equal to the dataclass default."""
        if name not in AGENT_PROFILES:
            raise ValueError(f'agent_profile must be one of {sorted(AGENT_PROFILES)}, got {name!r}')
        values = copy.deepcopy(AGENT_PROFILES[name])
        values.update(explicit)
        values.pop('agent_profile', None)
        config = cls(**values)  # without the profile marker: __post_init__ must not refill explicit defaults
        config.agent_profile = name
        return config

    def validate(self) -> 'HeraEnvConfig':
        if self.navigation_evaluation is not None:
            required = {"episode_file", "map_file", "output_dir"}
            if (not isinstance(self.navigation_evaluation, dict)
                    or set(self.navigation_evaluation) != required
                    or any(not isinstance(v, str) or not v for v in self.navigation_evaluation.values())):
                raise ValueError("navigation_evaluation requires episode_file, map_file and output_dir paths")
        from ..manipulation.hand_profile_evidence import require_profile
        require_profile(self.hand_profile, self.embodiment)
        initialization_profiles.require_profile(self.initialization_profile)
        if self.solver_profile != 'default':
            raise ValueError('Only the default scene solver is supported')
        from ..robots.head_optics import HEAD_OPTICS,UP35
        if self.head_optics not in HEAD_OPTICS or (self.head_optics==UP35 and self.embodiment not in (None,'rfranka')):
            raise ValueError(f'unknown or incompatible head_optics: {self.head_optics!r}')
        if self.case_factory is None and not self.episode:
            raise ValueError('HeraEnvConfig needs an episode name or a case_factory')
        from ..scenario.modes import mode_overrides

        mode_overrides(self.social_mode, self.auto_ack)  # raises ValueError for an unknown mode / auto-ack value
        if self.skill is not None and not isinstance(self.skill, str):
            raise ValueError(f'skill must be a skill name or None, got {self.skill!r}')
        for key in ('physics_hz', 'control_hz'):
            value = float(getattr(self, key))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be positive and finite, got {value}')
        if self.control_hz > self.physics_hz:
            raise ValueError(f'control_hz ({self.control_hz}) cannot exceed physics_hz ({self.physics_hz})')
        if self.action_mode not in ACTION_MODES:
            raise ValueError(f'action_mode must be one of {ACTION_MODES}, got {self.action_mode!r}')
        if self.reward not in REWARDS:
            raise ValueError(f'reward must be one of {REWARDS}, got {self.reward!r}')
        if self.camera_sync not in CAMERA_SYNC:
            raise ValueError(f'camera_sync must be one of {CAMERA_SYNC}, got {self.camera_sync!r}')
        if self.camera_sync == REGISTERED_POLICY_CAMERAS:
            if self.embodiment not in (None,'rfranka') or len(self.cameras)!=2 or set(self.cameras)!={'head_rgbd','gripper_rgbd'}:
                raise ValueError('Registered physical policy capture requires both RFranka head and wrist images')
        if int(self.renders_per_step) < 1 or int(self.rt_subframes) < 1:
            raise ValueError('renders_per_step and rt_subframes must be >= 1')
        for key in ('image_size', 'image_resize', 'image_rotate'):
            value = getattr(self, key)
            unknown = sorted(set(value) - set(self.cameras)) if isinstance(value, Mapping) else []
            if unknown:
                raise ValueError(f'{key} names cameras {unknown} that are not in cameras {list(self.cameras)}')
        for cam in self.cameras or ('*',):
            if self.camera_resize(cam) not in RESIZE_MODES:
                raise ValueError(f'image_resize must be one of {RESIZE_MODES}, got {self.camera_resize(cam)!r} ({cam})')
            size = self._per_camera(self.image_size, cam, None)
            if size is not None and (len(size) != 2 or min(size) <= 0):
                raise ValueError(f'image_size must be (H, W) with positive values, got {size} ({cam})')
            self.camera_rotation(cam)
        if int(self.reset_settle_syncs) < 0:
            raise ValueError('reset_settle_syncs must be >= 0')
        if self.max_episode_s is not None and not float(self.max_episode_s) > 0:
            raise ValueError('max_episode_s must be positive (or None)')
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError(f'duplicate cameras in {self.cameras}')
        return self

    @property
    def substeps(self) -> int:
        return max(1, int(round(float(self.physics_hz) / float(self.control_hz))))

    def to_dict(self) -> Dict[str, Any]:
        """JSON-able copy (a case_factory is recorded by its qualified name)."""
        out = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if f.name == 'case_factory':
                value = None if value is None else f'{getattr(value, "__module__", "?")}.{getattr(value, "__qualname__", repr(value))}'
            out[f.name] = jsonable(value)
        return out

    @classmethod
    def field_names(cls) -> List[str]:
        return [f.name for f in dataclasses.fields(cls)]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'HeraEnvConfig':
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f'unknown HeraEnvConfig keys {unknown}; expected {sorted(names)}')
        return cls(**dict(data))


# ======================================================================================================
# simulator backend (Isaac Sim through manipulation.demo)
# ======================================================================================================

def timeline_reset(ctx, settle_steps: int = 60, updates: int = 10) -> Dict[str, Any]:
    """The operator's in-place reset: `DemoContext.timeline_reset` (timeline Stop / Play,
    `reset_case_state`, the boot's settle, a fresh teleop session), as tests/test_kujiale0228_acceptance.py
    verifies it. Raises when the timeline does not return to playing."""
    out = ctx.timeline_reset(settle_steps=int(settle_steps), updates=int(updates))
    if out.get('playing_state') != 'playing':
        raise RuntimeError(f"timeline did not return to playing after the reset (state {out.get('playing_state')!r})")
    return out


class IsaacBackend:
    """Boot / reset / render / close of a `DemoContext` in Isaac Sim (the only simulator-bound code)."""

    NO_RENDER_INTERVAL = 10 ** 9  # Keep the runner's render trigger out of reach on physics steps.

    def boot(self, config: HeraEnvConfig, case, log_file: str):
        from ..manipulation.demo import create_context, parse_args

        argv = ['--headless', '--steps', '1', '--quiet', '--log-file', str(log_file),
                '--physics-hz', repr(float(config.physics_hz))]
        if config.embodiment:
            argv += ['--embodiment', config.embodiment]
        argv += list(config.demo_args)
        argv += manipulation_demo_args(config.manipulation_mode)
        argv += ['--initialization-profile', config.initialization_profile,
                 '--head-optics', config.head_optics, '--hand-profile', config.hand_profile]
        if config.assisted_object_skills:
            # Bind exact authored episode bytes, independently of historical transport normalization.
            from .verified_trajectory import load_case, digest, need
            trajectory=load_case(config.assisted_trajectory_index,config.assisted_trajectory_index_sha256,config.episode)
            episode_path=getattr(getattr(case,'runtime',None),'episode_json',None)
            need(episode_path is not None and digest(Path(episode_path).read_bytes())==trajectory.source_episode_sha256,
                 'episode_binding','Bound native episode bytes differ from the pinned source trajectory')
        args = parse_args(case, argv)
        args._hera_policy_interface = {'kind': 'vla', 'action_mode': config.action_mode,
            'physics_hz': float(config.physics_hz), 'control_hz_requested': float(config.control_hz),
            'substeps': config.substeps, 'control_period_s': config.substeps / float(config.physics_hz),
            'delta_reference': config.delta_reference, 'ee_forward': config.ee_forward,
            'delta_goal_lead_steps': config.delta_goal_lead_steps,
            'initialization_profile': config.initialization_profile, 'solver_profile': config.solver_profile,
            'head_optics': config.head_optics, 'hand_profile': config.hand_profile,
            'gripper_grasp': config.gripper_grasp, 'gripper_grasp_threshold': config.gripper_grasp_threshold,
            'assisted_object_skills': config.assisted_object_skills}
        args._hera_policy_interface['manipulation_mode'] = config.manipulation_mode
        if config.assisted_object_skills:
            args._hera_policy_interface.update(assisted_episode=config.episode,
                assisted_trajectory_index=config.assisted_trajectory_index,
                assisted_trajectory_index_sha256=config.assisted_trajectory_index_sha256)
        try:
            ctx = create_context(args, case, headless=bool(config.headless), rendering_interval=1)
        except BaseException:
            traceback.print_exc()
            try:  # a failure between SimulationApp startup and the context would leave Kit running
                import omni.kit.app

                omni.kit.app.get_app().post_quit(1)
            except Exception:
                pass
            raise
        ctx.env.runner.render_interval = self.NO_RENDER_INTERVAL
        ctx.settle(int(config.settle_steps))
        ctx.control = ctx.embodiment.make_teleop(ctx.robot, None, None)
        return ctx

    def reset(self, ctx, config: HeraEnvConfig) -> Dict[str, Any]:
        out = timeline_reset(ctx, config.settle_steps)
        from ..robots.head_optics import verify_head_optics
        verify_head_optics(ctx.stage,ctx.head_optics_receipt)
        from ..manipulation.hand_profile_evidence import capture_hand_profile
        ctx.hand_profile_receipt=capture_hand_profile(ctx.robot,ctx.stage,ctx.embodiment.name,config.hand_profile)
        ctx.env.runner.render_interval = self.NO_RENDER_INTERVAL
        return out

    DISTINCT_MAX_RENDERS = 8

    @staticmethod
    def native_physics_clock(ctx) -> int:
        from isaacsim.core.simulation_manager import SimulationManager
        return int(SimulationManager.get_num_physics_steps())

    def synchronize_render_state(self, ctx):
        """Publish post-physics native pose writes before a capture-only render."""
        from .render_state import synchronize_render_state
        return synchronize_render_state(ctx)

    def verify_render_state(self, ctx, receipt):
        """Read-only proof that rendering did not consume a state-changing edit."""
        from .render_state import verify_render_state
        return verify_render_state(ctx, receipt)

    def render(self, ctx, config: Optional[HeraEnvConfig] = None, cameras: Sequence[str] = ()) -> int:
        """Bring the camera buffers up to the current state without a physics step (`camera_sync`, module
        docstring); returns the number of renders issued. Without a config: one plain render."""
        mode = getattr(config, 'camera_sync', 'render') if config is not None else 'render'
        if mode == 'orchestrator':
            import omni.replicator.core as rep

            rep.orchestrator.step(rt_subframes=int(config.rt_subframes), delta_time=0.0, pause_timeline=False)
            return 1
        if mode == 'distinct':
            seen = self._checksums(ctx, cameras)
            new = [0] * len(seen)
            used = 0
            while min(new, default=2) < 2 and used < self.DISTINCT_MAX_RENDERS:
                self._plain_render(ctx)
                used += 1
                now = self._checksums(ctx, cameras)
                new = [n + int(a is not None and a != b) for n, a, b in zip(new, now, seen)]
                seen = now
            return used
        count = (RENDERS_PER_BATCH if mode == REGISTERED_POLICY_CAMERAS
                 else int(getattr(config, 'renders_per_step', 1)) if config is not None else 1)
        for _ in range(count):
            self._plain_render(ctx)
        return count

    @staticmethod
    def _plain_render(ctx) -> None:
        """One rendered frame without a physics step (`RenderingManager.render()`)."""
        ctx.env.runner.warm_up(1, render=True, physics=False)

    @staticmethod
    def _checksums(ctx, cameras: Sequence[str]) -> List[Optional[int]]:
        """Sampled checksums of the cameras' current RGBA buffers (read without touching the sensors'
        own freshness bookkeeping)."""
        out = []
        sensors = getattr(ctx.robot, 'sensors', {}) or {}
        for cam in cameras:
            icamera = getattr(sensors.get(cam), '_camera', None)
            rgba = icamera.get_rgba() if icamera is not None else None
            arr = None if rgba is None else np.asarray(rgba)
            out.append(int(arr[::17, ::13].astype(np.int64).sum()) if arr is not None and arr.ndim == 3 and arr.size else None)
        return out

    def observe(self, ctx):
        """Read all robot sensors now via `Env.get_observations()`."""
        return ctx.env.get_observations()

    def close(self, ctx, hooks: Sequence[Callable[[], None]] = (), exit_code: int = 0) -> None:
        """`DemoContext.close()` (grasp release, the runtime's close hook, the `demo_end` record), with
        `hooks` run right before SimulationApp.close (which ends the process under Kit's fast shutdown).
        A nonzero `exit_code` (a failed run) closes the app directly with that status (`DemoContext.close`
        does not go through `Env.close` then), so the hooks run first."""
        def run_hooks():
            for hook in hooks:
                try:
                    hook()
                except Exception:
                    traceback.print_exc()

        if exit_code:
            run_hooks()
            ctx.close(exit_code=int(exit_code))
            return
        env = ctx.env
        app_close = env.close

        def close_app():
            run_hooks()
            app_close()

        env.close = close_app
        ctx.close()


# ======================================================================================================
# observation helpers (pure numpy)
# ======================================================================================================

def instruction_text(messages: Sequence[Mapping[str, Any]], kinds: Sequence[str] = ('instruction',)) -> str:
    """One ``"<speaker>: <text>"`` line per message of `kinds` (empty: every kind), in delivery (seq) order."""
    rows = [m for m in messages if not kinds or m.get('kind') in kinds]
    rows.sort(key=lambda m: (m.get('seq', 0), m.get('sim_time', 0.0)))
    return '\n'.join(f"{m.get('speaker_id', '?')}: {m.get('text', '')}" for m in rows)


def transcript_text(messages: Sequence[Mapping[str, Any]]) -> str:
    """Every message (all kinds) as ``"<speaker>: <text>"`` lines in delivery order."""
    return instruction_text(messages, ())


def camera_rgb(data: Mapping[str, Any], shape_hw: Tuple[int, int]) -> np.ndarray:
    """uint8 H x W x 3 from a HERA camera reading ('rgba' or monochrome 'mono'); zeros when missing."""
    image = data.get('rgba') if isinstance(data, Mapping) else None
    if image is None and isinstance(data, Mapping) and data.get('mono') is not None:
        mono = np.asarray(data['mono'])
        image = np.repeat(mono[..., None], 3, axis=2) if mono.ndim == 2 else None
    arr = None if image is None else np.asarray(image)
    if arr is None or arr.ndim != 3 or arr.shape[2] < 3:
        return np.zeros(tuple(shape_hw) + (3,), dtype=np.uint8)
    return np.ascontiguousarray(arr[..., :3]).astype(np.uint8, copy=False)


def camera_depth(data: Mapping[str, Any], shape_hw: Tuple[int, int]) -> np.ndarray:
    depth = data.get('depth') if isinstance(data, Mapping) else None
    arr = None if depth is None else np.asarray(depth, dtype=np.float32)
    if arr is None or arr.ndim < 2:
        return np.zeros(tuple(shape_hw), dtype=np.float32)
    arr = arr.reshape(arr.shape[:2])
    return np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)


def lidar_ranges(data: Mapping[str, Any], num_rays: int, max_range: float) -> np.ndarray:
    """Finite ranges: NaN (blocked closer than the minimum range) -> 0, inf (no return) -> max_range."""
    ranges = data.get('ranges') if isinstance(data, Mapping) else None
    if ranges is None:
        return np.full(num_rays, max_range, dtype=np.float32)
    arr = np.asarray(ranges, dtype=np.float32).reshape(-1)
    arr = np.where(np.isnan(arr), 0.0, arr)
    return np.where(np.isinf(arr), max_range, arr).astype(np.float32)


def imu_vector(data: Mapping[str, Any], outputs: Sequence[str]) -> np.ndarray:
    parts = []
    for name in outputs:
        size = len(IMU_COMPONENTS[name][0])
        value = data.get(name) if isinstance(data, Mapping) else None
        arr = np.zeros(size) if value is None else np.asarray(value, dtype=float).reshape(-1)[:size]
        parts.append(arr)
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)


def yaw_of_wxyz(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _is_number(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _accepted_kwargs(fn) -> Optional[set]:
    """Names `fn` accepts as keywords (None: it takes **kwargs, or the signature is unknown)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return None
    return {name for name, p in params.items() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}


def runtime_end_reason(runtime) -> Optional[str]:
    """Why an episode runtime ended its episode ('success', 'horizon', ...; None when unknown):
    ``runtime.termination_reason()``, else ``runtime.evaluator.termination['reason']`` (ScenarioManager),
    else ``runtime.status()['termination']['reason']``."""
    fn = getattr(runtime, 'termination_reason', None)
    if callable(fn):
        return fn()
    termination = getattr(getattr(runtime, 'evaluator', None), 'termination', None)
    if isinstance(termination, Mapping):
        return termination.get('reason')
    status = getattr(runtime, 'status', None)
    if callable(status):
        termination = (status() or {}).get('termination')
        if isinstance(termination, Mapping):
            return termination.get('reason')
    return None


def _numeric_rows(value) -> bool:
    try:
        arr = np.asarray(value)
    except Exception:  # noqa: BLE001 - ragged / mixed content
        return False
    return arr.ndim in (1, 2) and arr.size > 0 and np.issubdtype(arr.dtype, np.number)


def split_chunk(action, ignored: Optional[List[str]] = None) -> List[Any]:
    """A single action or an action chunk -> the list of per-step actions (module docstring).

    ``{'actions': chunk, ...}`` (e.g. a raw OpenPI response): a numeric chunk may come with a
    ``command_id`` (per row or scalar = first row) or ``command`` (first row); every other key
    (``server_timing``, ``policy_timing``, ...) is ignored and, when `ignored` is a list, appended to it."""
    if isinstance(action, Mapping):
        if 'actions' in action:
            extra = sorted(set(action) - {'actions', 'command_id', 'command'})
            if ignored is not None:
                ignored.extend(extra)
            chunk = action['actions']
            has_command = action.get('command_id') is not None or action.get('command') is not None
            if has_command:
                if not _numeric_rows(chunk):
                    raise ValueError("command_id / command next to 'actions' needs a numeric (T, D) chunk; put "
                                     "the command into the dict actions instead")
                rows = np.asarray(chunk, dtype=float)
                return split_chunk({'vector': rows if rows.ndim == 2 else rows[None], 'command_id': action.get('command_id'),
                                    'command': action.get('command')})
            return split_chunk(chunk)
        vector = action.get('vector')
        if vector is not None and np.ndim(vector) == 2:
            rows = np.asarray(vector, dtype=float)
            ids = action.get('command_id')
            if ids is None or np.ndim(ids) == 0:
                ids = [ids] + [None] * (len(rows) - 1)  # a scalar command fires once, with the first action
            if len(ids) != len(rows):
                raise ValueError(f'command_id has {len(ids)} entries for a chunk of {len(rows)} actions')
            out = []
            for i, (row, cid) in enumerate(zip(rows, ids)):
                item = {'vector': row, 'command_id': cid}
                if i == 0 and action.get('command') is not None:
                    item['command'] = action['command']
                out.append(item)
            return out
        return [action]
    if isinstance(action, np.ndarray):
        if action.ndim == 1:
            return [action]
        if action.ndim == 2:
            if action.shape[0] == 0:
                raise ValueError('empty action chunk')
            return [row for row in action]
        raise ValueError(f'an action array must be 1-D (one action) or 2-D (a chunk), got shape {action.shape}')
    if isinstance(action, (list, tuple)):
        if not action:
            raise ValueError('empty action')
        if all(_is_number(v) for v in action):
            return [np.asarray(action, dtype=float)]
        return list(action)
    raise ValueError(f'unsupported action type {type(action).__name__}')


# ======================================================================================================
# the environment
# ======================================================================================================

class EpisodeOverError(RuntimeError):
    """`step` after the episode terminated or was truncated: call `reset` first."""


class HeraEnv(gym.Env):
    """HERA episode as a gymnasium environment (module docstring)."""

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(self, config: Optional[HeraEnvConfig] = None, backend=None, render_mode: Optional[str] = None,
                 **overrides):
        config = config or HeraEnvConfig()
        if overrides:
            config = dataclasses.replace(config, **overrides)
        self.config = config.validate()
        self.backend = backend if backend is not None else IsaacBackend()
        self.render_mode = render_mode
        self.metadata = dict(self.metadata, render_fps=float(config.control_hz))
        self.case = self._build_case()
        self.embodiment_name = config.embodiment or getattr(self.case, 'embodiment', None)
        self.substeps = config.substeps
        self.physics_dt = 1.0 / float(config.physics_hz)
        self.control_period_s = self.substeps * self.physics_dt
        self.adapter: ActionAdapter = make_adapter(
            self.embodiment_name, self.control_period_s, self.physics_dt, delta_reference=config.delta_reference,
            ee_forward=config.ee_forward, delta_goal_lead_steps=config.delta_goal_lead_steps)
        self.adapter.check_mode(config.action_mode)
        self.action_mode = config.action_mode
        self._camera_specs = self._check_sensors()
        self.log_file = str(config.log_file or ROOT / 'outputs' / 'vla' / f'{self.run_name}_events.jsonl')
        self.close_hooks: List[Callable[[], None]] = []
        self.ctx = None
        self.closed = False
        self._reset_count = 0
        self._last_obs: Optional[dict] = None
        self._navigation_evaluation = None
        self._spec_revision = 0
        self._space_signature: Optional[str] = None
        self._build_spaces()
        self._clear_episode_state()

    # ------------------------------------------------------------------ construction
    @property
    def run_name(self) -> str:
        cfg = self.config
        if cfg.run_name:
            return cfg.run_name
        from ..scenario.skills import run_suffix

        name = cfg.episode if cfg.case_factory is None else getattr(self.case, 'name', 'case')
        return f'vla_{name}_{cfg.profile or "default"}{run_suffix(cfg.skill, cfg.social_mode)}'

    def _eval_kwargs(self, builder) -> Dict[str, Any]:
        """skill / social_mode / auto_ack for the episode builder (only the ones set; a builder that takes
        none of them cannot run evaluation modes)."""
        cfg = self.config
        wanted = {k: getattr(cfg, k) for k in EVAL_OPTION_KEYS if getattr(cfg, k) is not None}
        accepts = _accepted_kwargs(builder)
        if wanted and accepts is not None:
            missing = sorted(set(wanted) - accepts)
            if missing:
                raise ValueError(f'the episode builder takes no {missing}: it has no evaluation modes')
        return wanted

    def _build_case(self):
        cfg = self.config
        kwargs = dict(cfg.case_kwargs)
        if cfg.case_factory is not None:
            kwargs.update(self._eval_kwargs(cfg.case_factory))
            return cfg.case_factory(**kwargs)
        import importlib

        from ..scenario.episode_registry import EPISODES, build_episode_case

        if cfg.episode not in EPISODES:
            raise KeyError(f'unknown episode {cfg.episode!r}; registered: {sorted(EPISODES)} '
                           '(scenario.episode_registry.EPISODES; a plugin module can add one)')
        builder = getattr(importlib.import_module(EPISODES[cfg.episode]), 'build_case')
        accepts = _accepted_kwargs(builder)
        if cfg.profile is not None:
            if accepts is not None and 'profile' not in accepts:
                raise ValueError(f'episode {cfg.episode!r} has no arrival profiles (its build_case takes no profile)')
            kwargs.setdefault('profile', cfg.profile)
        if accepts is None or 'run_name' in accepts:
            kwargs.setdefault('run_name', self.run_name)
        kwargs.update(self._eval_kwargs(builder))
        return build_episode_case(cfg.episode, **kwargs)

    def _check_sensors(self) -> Dict[str, dict]:
        cfg = self.config
        available = self.adapter.camera_specs()
        missing = [c for c in cfg.cameras if c not in available]
        if missing:
            raise ValueError(f'embodiment {self.embodiment_name!r} has no cameras {missing}; available: {sorted(available)}')
        missing_lidar = [n for n in self.lidar_names() if n not in self.adapter.lidar_specs()]
        if cfg.include_lidar and missing_lidar:
            raise ValueError(f'embodiment {self.embodiment_name!r} has no lidar {missing_lidar} '
                             f'(available: {sorted(self.adapter.lidar_specs())})')
        if cfg.include_imu and cfg.imu_sensor not in self.adapter.imu_specs():
            raise ValueError(f'embodiment {self.embodiment_name!r} has no IMU {cfg.imu_sensor!r} '
                             f'(available: {sorted(self.adapter.imu_specs())})')
        return {c: available[c] for c in cfg.cameras}

    def native_shape(self, camera: str) -> Tuple[int, int]:
        """(H, W) of `camera`'s rendered frame."""
        width, height = self._camera_specs[camera]['resolution']
        return (int(height), int(width))

    def camera_shape(self, camera: str) -> Tuple[int, int]:
        """(H, W) of `camera`'s images in the observation (after `image_rotate`, then `image_size`)."""
        size = self.config.camera_image_size(camera)
        if size is not None:
            return tuple(size)
        return rotated_hw(self.native_shape(camera), self.config.camera_rotation(camera))

    def _camera_image(self, camera: str, image: np.ndarray, depth: bool = False) -> np.ndarray:
        """A native frame -> the observation's image (rotation, then resize; depth nearest-neighbour)."""
        cfg = self.config
        image = rotate_image(image, cfg.camera_rotation(camera))
        return resize_image(image, cfg.camera_image_size(camera), cfg.camera_resize(camera), nearest=depth)

    def lidar_names(self) -> Tuple[str, ...]:
        """The lidars read into ``lidar`` (`HeraEnvConfig.lidar_sensor`, default the embodiment's)."""
        name = self.config.lidar_sensor
        if name is None:
            return tuple(self.adapter.default_lidar)
        return (name,) if isinstance(name, str) else tuple(name)

    def proprio_names(self) -> Tuple[str, ...]:
        return tuple(self.adapter.proprio_joint_names()) + tuple(n for n, _ in self._generic_proprio())

    def proprio_units(self) -> Tuple[str, ...]:
        return tuple(self.adapter.proprio_joint_units()) + tuple(u for _, u in self._generic_proprio())

    def _generic_proprio(self):
        """GENERIC_PROPRIO, with the measured leftward velocity after the forward one for a holonomic base."""
        if not getattr(self.adapter, 'holonomic', False):
            return GENERIC_PROPRIO
        out = list(GENERIC_PROPRIO)
        out.insert(out.index(('base_v_forward', 'm/s')) + 1, ('base_v_left', 'm/s'))
        return tuple(out)

    def _imu_outputs(self) -> List[str]:
        return list(self.adapter.imu_specs()[self.config.imu_sensor]['outputs'])

    def _build_spaces(self):
        cfg = self.config
        images, depth, valid = {}, {}, {}
        for cam in cfg.cameras:
            h, w = self.camera_shape(cam)
            images[cam] = spaces.Box(0, 255, shape=(h, w, 3), dtype=np.uint8)
            valid[cam] = spaces.Discrete(2)
            if cfg.include_depth and self._camera_specs[cam]['depth']:
                depth[cam] = box(0.0, np.inf, shape=(h, w))
        obs: Dict[str, spaces.Space] = {'images': spaces.Dict(images)}
        if cfg.include_depth:
            obs['depth'] = spaces.Dict(depth)
        obs['camera_valid'] = spaces.Dict(valid)
        obs['observation_kind'] = text_space()
        obs['physics_receipt'] = JsonSpace('optional_dict', 'versioned native physics receipt; no camera freshness claim')
        if self.config.camera_sync == REGISTERED_POLICY_CAMERAS:
            obs['camera_capture'] = JsonSpace('optional_dict', 'native physics clock, capture mode and returned image digests')
        if cfg.include_proprio:
            obs['proprio'] = box(-np.inf, np.inf, shape=(len(self.proprio_names()),))
            obs['proprio_names'] = JsonSpace('str_list', 'names of the proprio vector elements')
        if cfg.include_lidar:
            specs = [self.adapter.lidar_specs()[n] for n in self.lidar_names()]
            obs['lidar'] = box(0.0, max(sp['max_range'] for sp in specs), shape=(sum(sp['num_rays'] for sp in specs),))
        if cfg.include_imu:
            n = sum(len(IMU_COMPONENTS[o][0]) for o in self._imu_outputs())
            obs['imu'] = box(-np.inf, np.inf, shape=(n,))
        obs['instruction'] = text_space()
        obs['messages'] = JsonSpace('list', 'message envelopes delivered since the last step')
        obs['action_results'] = JsonSpace('list', 'action acknowledgements since the last step')
        obs['known_objects'] = JsonSpace('list', 'objects the cameras recognised: object_id, class, first/last seen')
        if cfg.assisted_object_skills:
            obs['object_skill_targets'] = JsonSpace('list', 'currently recognized local placement supports')
        obs['held_object'] = JsonSpace('optional_str', 'id of the held object or None')
        obs['gripper_contact'] = JsonSpace('optional_dict', 'validity and frame of measured gripper contact')
        if cfg.manipulation_mode == ALL_MAGIC:
            obs['observed_people'] = JsonSpace('list', 'camera-recognised person IDs, visibility and first/last seen times')
            obs['observed_mechanisms'] = JsonSpace('list', 'camera-recognised mechanism IDs and controls; no poses or hidden states')
            obs['placement_targets'] = JsonSpace('list', 'camera-discovered explicit placement affordances')
            obs['placement'] = JsonSpace('optional_dict', 'latest bounded placement geometry/motion receipt, or null')
        obs['appliance_states'] = JsonSpace('list', 'authored symbolic appliance telemetry; not physical heat or evaluator flags')
        obs['ambient'] = JsonSpace('str_list', 'what the robot hears this step wherever it is, e.g. "smoke alarm sounding"')
        obs['sim_time'] = JsonSpace('number', 'episode clock (s), a float')
        obs['transcript'] = text_space()
        self.observation_space = spaces.Dict(obs)
        self._build_action_spaces()

    def _build_action_spaces(self):
        """Action spaces of the current mode from the adapter's current limits; bumps `spec_revision` when
        the published description changed (e.g. after `bind` read the robot's own limits)."""
        self.action_space = self.adapter.dict_space(self.action_mode)
        self.flat_action_space = self.adapter.flat_space(self.action_mode)
        signature = json.dumps([self.action_mode, describe_space(self.action_space), describe_space(self.observation_space),
                                self.adapter.describe(self.action_mode)], sort_keys=True, default=repr)
        if signature != self._space_signature:
            self._space_signature = signature
            self._spec_revision += 1

    @property
    def spec_revision(self) -> int:
        """Increases whenever `spec()` changes (action mode, the robot's limits read at the first reset)."""
        return self._spec_revision

    def set_action_mode(self, mode: str) -> None:
        """Switch the action mode (between episodes, or mid-episode: goals and the base command carry over)."""
        self.adapter.check_mode(mode)
        self.action_mode = mode
        self._build_action_spaces()

    def add_close_hook(self, fn: Callable[[], None]) -> None:
        """`fn()` runs in `close()` after the episode runtime shut down, right before the simulator closes."""
        self.close_hooks.append(fn)

    def _clear_episode_state(self):
        self._episode_start_step = 0
        self._policy_steps = 0
        self._progress = 0
        self._base_velocity = self._zero_base_velocity()
        self._last_gripper = None
        self._ended: Optional[str] = None
        self._transcript: List[Dict[str, Any]] = []
        self._navigation = None
        self._navigation_stepping = False

    # ------------------------------------------------------------------ gymnasium API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if self._navigation_evaluation is not None:
            self._navigation_evaluation.finish("reset_without_stop")
            self._navigation_evaluation = None
        if self.closed:
            raise RuntimeError('HeraEnv is closed (Isaac Sim cannot be restarted in this process)')
        options = dict(options or {})
        unknown = sorted(set(options) - set(OPTION_KEYS))
        if unknown:
            raise ValueError(f'unknown reset options {unknown}; supported: {list(OPTION_KEYS)} '
                             '(a different episode / profile needs a new process: Isaac Sim boots once)')
        if 'action_mode' in options:
            self.adapter.check_mode(options['action_mode'])
            self.action_mode = options['action_mode']
        self._apply_eval_options({k: options[k] for k in EVAL_OPTION_KEYS if k in options})
        wall = time.time()
        self._runtime_timing = {}
        if self.ctx is None:
            Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
            self.ctx = self.backend.boot(self.config, self.case, self.log_file)
            kind = 'boot'
            if self.config.skill is not None:
                # review EM-10: a skill run always starts from the reset path (timeline Stop/Play, the case
                # reset, then the preset), never from the boot state, whose settle history differs; so the first
                # run's start state is the one every later reset reproduces. The full episode is unchanged.
                self.backend.reset(self.ctx, self.config)
        else:
            self.backend.reset(self.ctx, self.config)
            kind = 'in_place'
        ctx = self.ctx
        self._reset_count += 1
        self.adapter.reset(ctx)
        self._build_action_spaces()  # bind read the robot's own limits / rates / base caps
        self._clear_episode_state()
        self._last_gripper = self.adapter.measured_gripper_opening(ctx)  # the grasp trigger's first edge
        self._episode_start_step = int(ctx.step)
        native_clock = getattr(self.backend, 'native_physics_clock', None)
        self._physics_reset_origin = (int(ctx.step), int(native_clock(ctx)) if callable(native_clock) else None)
        self._progress = self._completed_tasks()
        ctx.last_obs = self.backend.observe(ctx)
        self._runtime_timing['boot_reset_ms'] = (time.time()-wall)*1000
        obs, renders, fresh = self._observe(warmup=True)
        info = {'reset': kind, 'reset_count': self._reset_count, 'wall_s': round(time.time() - wall, 3),
                'camera_warmup_renders': renders, 'camera_fresh': fresh, 'elapsed_s': 0.0,
                'embodiment': self.embodiment_name, 'action_mode': self.action_mode,
                'control_period_s': self.control_period_s, 'substeps': self.substeps,
                'seed': seed, 'seed_used': False, 'spec_revision': self._spec_revision,
                'runtime_timing_ms': {k: round(v, 3) for k,v in self._runtime_timing.items()}}
        mode = self.episode_mode()
        if mode is not None:
            info['episode_mode'] = mode
        skill = self._skill_reset_info()
        if skill is not None:
            info['skill'] = skill
        if self.config.privileged_info:
            info['privileged'] = self._privileged(final=False)
        if self.config.navigation_evaluation is not None:
            from ..navigation_benchmark.episodes import read_json, prepare
            from ..navigation_benchmark.grid import OccupancyGrid
            setup = self.config.navigation_evaluation
            grid = OccupancyGrid.from_dict(read_json(setup["map_file"]))
            episode = prepare(read_json(setup["episode_file"]), grid)
            self.enable_navigation_evaluation(
                episode, grid, Path(setup["output_dir"]) / f"reset-{self._reset_count:04d}")
        return obs, info

    # ------------------------------------------------------------------ evaluation modes (design §9)
    def _apply_eval_options(self, changes: Dict[str, Any]) -> None:
        """``reset(options={'skill' | 'social_mode' | 'auto_ack': ...})``: before the first boot the case is
        rebuilt; afterwards the runtime reconfigures in place (`ScenarioManager.reconfigure`: a new manager
        on the same world) before the reset, whose preset then applies the new skill. No reboot."""
        cfg = self.config
        changes = {k: v for k, v in changes.items() if getattr(cfg, k) != v}
        if not changes:
            return
        # agent_profile=None: an explicit None (back to the JSON's mode) must not be refilled by the profile
        new_config = dataclasses.replace(cfg, agent_profile=None, **changes).validate()
        new_config.agent_profile = cfg.agent_profile
        if self.ctx is None:
            old = self.config
            self.config = new_config
            try:
                self.case = self._build_case()
            except Exception:
                self.config = old
                raise
            return
        runtime = getattr(self.ctx, 'runtime', None)
        reconfigure = getattr(runtime, 'reconfigure', None)
        if not callable(reconfigure):
            raise ValueError(f'the episode runtime cannot switch {sorted(changes)} without a new process')
        current = {k: getattr(cfg, k) for k in EVAL_OPTION_KEYS}
        current.update(changes)
        new_runtime = reconfigure(self.ctx, **current)
        if new_runtime is not None and new_runtime is not runtime:
            self.ctx.runtime = new_runtime
        self.config = new_config

    def episode_mode(self) -> Optional[Dict[str, Any]]:
        """The policy-facing ``episode_mode`` (`ScenarioManager.episode_mode_public`: the social modes, what
        counts as each gesture in body terms, auto-ack, disabled commands, the active skill's instruction and
        horizon; never a skill name or description, review R4b). Before the boot: from the case's runtime
        factory without booting (`EpisodeRuntimeFactory.public_info`). None for a runtime without modes."""
        runtime = getattr(self.ctx, 'runtime', None) if self.ctx is not None else None
        fn = getattr(runtime, 'episode_mode_public', None)
        if callable(fn):
            return jsonable(fn())
        info = getattr(getattr(self.case, 'runtime', None), 'public_info', None)
        if self.ctx is None and callable(info):
            try:
                return jsonable(info()['episode_mode'])
            except Exception:  # noqa: BLE001 - a description only
                return None
        return None

    def _skill_reset_info(self) -> Optional[Dict[str, Any]]:
        """info['skill'] at reset: whether the preset applied and its settle steps (the harness chose the
        skill; its name stays out of the policy-facing info, review R4b)."""
        runtime = getattr(self.ctx, 'runtime', None)
        fn = getattr(runtime, 'skill_info', None)
        out = fn() if callable(fn) else None
        return None if out is None else jsonable(dict(out))

    def step(self, action, *, capture='full'):
        if capture not in ('full', 'state'):
            raise ValueError("capture must be 'full' or 'state'")
        timing_started = time.perf_counter()
        self._runtime_timing = {}
        if self.ctx is None:
            raise RuntimeError('call reset() before step()')
        if self._ended is not None:
            raise EpisodeOverError(f'the episode ended ({self._ended}): call reset() before stepping again')
        ctx = self.ctx
        ignored: List[str] = []
        actions = split_chunk(action, ignored)
        # validate the whole chunk first: a malformed row must not leave the chunk half executed
        parsed_chunk = [self.adapter.parse(item, self.action_mode) for item in actions]
        if not self._navigation_stepping:
            from .navigation import interrupt
            interrupt(self, 'superseded_by_direct_action')
        acks, feedback = [], []
        executed = physics = 0
        terminated = truncated = False
        reason = None
        physics_started = time.perf_counter()
        for parsed in parsed_chunk:
            command = parsed.command
            kind = command.get('type') if command is not None else None
            pose0 = self._base_pose()
            control_physics = self.substeps
            if kind == 'diagnostic_trajectory_prefix':
                if (not self.config.assisted_object_skills or not self.config.assisted_diagnostic_prefix
                        or len(actions)!=1 or not isinstance(actions[0],dict) or set(actions[0])!={'command'}
                        or command!={'type':'diagnostic_trajectory_prefix'}):
                    raise ValueError('Private trajectory prefix is unavailable outside an exclusive diagnostic probe')
                ack,motion=ctx.object_skills.diagnostic_prefix_step(ctx,self.adapter,self.substeps,
                    starting_at_reset=self._policy_steps==0,should_stop=lambda:any(self._termination()[:2]))
                acks.append(ack);feedback.append(motion)
                control_physics=ctx.object_skills.last_physics_steps
                physics+=control_physics
            elif kind == 'object_skill':
                if not self.config.assisted_object_skills:
                    raise ValueError('Object skill unavailable')
                if len(actions) != 1 or not isinstance(actions[0], dict) or set(actions[0]) != {'command'}:
                    raise ValueError('An object skill requires one exclusive control tick')
                ack, motion = ctx.object_skills.step(ctx, self.adapter, command, self.substeps,
                    should_stop=lambda: any(self._termination()[:2]))
                control_physics = ctx.object_skills.last_physics_steps
                acks.append(ack)
                feedback.append(motion)
                physics += control_physics
            else:
                if self.config.assisted_object_skills:
                    ctx.object_skills.disable_diagnostic_prefix()
                    from .trajectory_skills import BLOCKED_RAW
                    if kind in BLOCKED_RAW:
                        raise ValueError('Use the explicit object skill for this interaction')
                    if ctx.object_skills.key is not None:
                        ctx.object_skills.cancel(ctx, self.adapter)
                        self.adapter.reset(ctx)
                if command is not None:
                    acks.append(jsonable(dict(ctx.act(dict(command)) or {})))
                if parsed.gripper is not None:
                    explicit = command is not None and command.get('type') in GRIPPER_COMMAND_TYPES
                    trigger = self._gripper_trigger(parsed.gripper)
                    if trigger is not None and not explicit:
                        ack = jsonable(dict(ctx.act(dict(trigger)) or {}))
                        acks.append(ack)
                        if ack.get('ok') and ack.get('status') == 'pending':
                            # The edge already submitted a finger actuator target. Passing the same
                            # numeric input on to begin() would immediately cancel that target.
                            parsed.gripper = None
                feedback.append(jsonable(self.adapter.begin(ctx, parsed, self.action_mode, self.control_period_s) or {}))
                control_physics = 0
                for _ in range(self.substeps):
                    # Native events can seal the episode within a control row.
                    # Do not advance another tick after that immutable cutoff.
                    if self.config.stop_chunk_on_done and any(self._termination()[:2]):
                        break
                    if not ctx.tick(**self.adapter.tick_kwargs(ctx)):
                        raise RuntimeError('physics did not step: the timeline is not playing (stopped or paused in the GUI?)')
                    physics += 1
                    control_physics += 1
            if getattr(self.config,'assisted_diagnostic_prefix',False):
                feedback[-1]['assisted_diagnostic']=ctx.object_skills.diagnostic_receipt()
            executed += 1
            self._policy_steps += 1
            if control_physics:
                self._measure_base_velocity(pose0, control_physics * self.physics_dt)
            if kind not in ('object_skill','diagnostic_trajectory_prefix'):
                feedback[-1].update(jsonable(self.adapter.finish(ctx) or {}))
            if self._navigation_evaluation is not None:
                self._navigation_evaluation.observe(self._base_pose(), self.elapsed_s)
            terminated, truncated, reason = self._termination()
            if (terminated or truncated) and self.config.stop_chunk_on_done:
                break
        self._runtime_timing['control_physics_events_ms'] = (time.perf_counter()-physics_started)*1000
        # Native termination is already sealed by the runtime. Never render after it,
        # including compatibility/debug full mode; return an explicit public-state receipt.
        effective_capture = 'state' if terminated or truncated else capture
        obs, renders, fresh = self._observe(warmup=False, capture_images=effective_capture == 'full')
        reward = self._reward()
        info = {'policy_steps': executed, 'chunk_length': len(actions), 'physics_steps': physics,
                'elapsed_s': round(self.elapsed_s, 9), 'control_period_s': self.control_period_s,
                'renders': renders, 'camera_fresh': fresh, 'command_acks': acks, 'action_feedback': feedback,
                'capture_mode': effective_capture, 'requested_capture_mode': capture,
                'terminal_capture_suppressed': bool(terminated or truncated)}
        if ignored:
            info['ignored_action_keys'] = sorted(set(ignored))
        if terminated or truncated:
            self._ended = reason
            info['end_reason'] = reason
            if self._navigation_evaluation is not None:
                self._navigation_evaluation.finish(str(reason))
        if self.config.privileged_info:
            info['privileged'] = self._privileged(final=terminated or truncated)
        self._runtime_timing['total_ms'] = (time.perf_counter()-timing_started)*1000
        info['runtime_timing_ms'] = {k: round(v, 3) for k,v in self._runtime_timing.items()}
        return obs, reward, terminated, truncated, info

    def enable_navigation_evaluation(self, episode, grid, directory):
        """Attach an evaluator-only navigation sidecar after reset.

        Records the initial pose and every executed control row, including
        direct actions and segmented navigate calls. No reference/map is put
        into the policy observation, spec, reward, or HERA task score.
        """
        if self.ctx is None or self.closed or self._ended is not None:
            raise RuntimeError("enable navigation evaluation on an active reset environment")
        if self._navigation_evaluation is not None:
            raise RuntimeError("navigation evaluation already enabled for this episode")
        from ..navigation_benchmark.recording import NavigationRecorder
        from ..navigation_benchmark.grid import xy
        if math.dist(xy(episode["start_position"]), xy(self._base_pose())) > 1e-5:
            raise ValueError("navigation episode start must match the measured reset pose")
        recorder = NavigationRecorder(episode, grid, directory)
        recorder.observe(self._base_pose(), self.elapsed_s)
        self._navigation_evaluation = recorder
        return recorder

    def navigate(self, x=None, y=None, theta=None, *, navigation_id=None, max_steps=8, _on_step=None):
        """Run a bounded worker-local segment toward one fixed start-frame target."""
        from .navigation import segment
        return segment(self, x, y, theta, navigation_id=navigation_id, max_steps=max_steps, on_step=_on_step)

    def cancel_navigation(self, navigation_id):
        """Clear the navigation target/base command without advancing physics."""
        from .navigation import cancel
        return cancel(self, navigation_id)

    def observe(self):
        """Capture cameras without physics or consuming message/result deltas again."""
        if self.ctx is None or self.closed or self._last_obs is None:
            raise RuntimeError('call reset() before observe()')
        if self._ended is not None:
            raise EpisodeOverError(f'the episode ended ({self._ended}): no further camera capture')
        before = self._physics_receipt(self._last_obs['sim_time'])
        self._runtime_timing = {}
        started = time.perf_counter()
        obs, renders, fresh = self._observe(warmup=False, runtime_obs=self._runtime_observation_cache)
        after = self._physics_receipt(obs['sim_time'])
        if before != after:
            raise RuntimeError('physics changed during capture-only observation')
        self._runtime_timing['total_ms'] = (time.perf_counter()-started)*1000
        return obs, {'physics_steps': 0, 'policy_steps': 0, 'renders': renders,
                     'camera_fresh': fresh, 'capture_mode': 'full',
                     'runtime_timing_ms': {k: round(v, 3) for k,v in self._runtime_timing.items()}}

    def _physics_receipt(self, sim_time):
        native_clock = getattr(self.backend, 'native_physics_clock', None)
        native = int(native_clock(self.ctx)) if callable(native_clock) else None
        origin = getattr(self, '_physics_reset_origin', None)
        if origin is None:
            raise RuntimeError('no physics reset origin')
        step = int(self.ctx.step)
        registered = native is not None and origin[1] is not None
        if registered and step-origin[0] != native-origin[1]:
            raise RuntimeError('physics receipt clocks disagree since reset')
        return {'version': 'hera.physics-receipt/v1', 'episode_step': step,
                'native_physics_step': native, 'reset_start_episode_step': origin[0],
                'reset_start_native_physics_step': origin[1], 'reset_index': self._reset_count,
                'native_physics_hz': float(self.config.physics_hz), 'sim_time_s': float(sim_time),
                'episode_physics_time_s': (step-origin[0])/float(self.config.physics_hz),
                'registered': registered}

    def render(self):
        """rgb_array: the first camera's last image (None before the first observation / without cameras)."""
        if self._last_obs is None or not self.config.cameras:
            return None
        return self._last_obs['images'].get(self.config.cameras[0])

    def finish_episode(self, reason: str = 'agent_stop') -> Dict[str, Any]:
        """Seal an agent's final trajectory at the current native clock; no new observation."""
        if reason != 'agent_stop':
            raise ValueError('only agent_stop may be requested by the evaluation transport')
        if self.ctx is None or self.closed:
            raise RuntimeError('an active environment is required to finish an episode')
        runtime = getattr(self.ctx, 'runtime', None)
        finish = getattr(runtime, 'finish_episode', None)
        if not callable(finish):
            raise RuntimeError('the episode runtime does not support explicit trajectory finalization')
        from .navigation import interrupt
        interrupt(self, 'agent_stop')
        existing = self._ended
        result = dict(finish(reason=existing or reason))
        if not result.get('end_reason') or not result.get('termination', {}).get('done'):
            raise RuntimeError('the episode runtime did not confirm trajectory finalization')
        self._ended = str(result['end_reason'])
        if self._navigation_evaluation is not None:
            self._navigation_evaluation.observe(self._base_pose(), self.elapsed_s)
            self._navigation_evaluation.finish(self._ended, stop_called=existing is None)
        result['already_ended'] = bool(existing is not None or result.get('already_ended'))
        return result

    def close(self, exit_code: int = 0):
        """Shut the episode runtime and the simulator down (idempotent). Isaac Sim's fast shutdown ends the
        process inside this call; `add_close_hook` callbacks run just before. `exit_code` != 0 marks a failed run."""
        if self.closed:
            return
        if self._navigation_evaluation is not None:
            self._navigation_evaluation.finish(self._ended or 'closed_without_stop',
                invalid_reason='simulator_or_runner_failure' if exit_code else None)
        self.closed = True
        ctx, self.ctx = self.ctx, None
        if ctx is not None:
            self.backend.close(ctx, hooks=list(self.close_hooks), exit_code=int(exit_code))

    # ------------------------------------------------------------------ stepping internals
    @property
    def elapsed_s(self) -> float:
        """Simulation seconds since the last reset (physics steps x dt)."""
        if self.ctx is None:
            return 0.0
        return (int(self.ctx.step) - self._episode_start_step) * float(self.ctx.dt)

    @property
    def episode_over(self) -> Optional[str]:
        """The end reason once the episode terminated / was truncated (None while it runs)."""
        return self._ended

    def _holding(self) -> bool:
        return getattr(getattr(self.ctx, 'grasp', None), 'held_object_id', None) is not None

    def _gripper_trigger(self, opening: float) -> Optional[dict]:
        """`gripper_grasp` edge trigger (module docstring): closing across the threshold while nothing is
        held -> grasp, opening across it while holding -> release. The edge is always consumed."""
        previous, self._last_gripper = self._last_gripper, float(opening)
        if not self.config.gripper_grasp or previous is None:
            return None
        threshold = float(self.config.gripper_grasp_threshold)
        if opening >= threshold:
            self._reserve_object_grasp(False)
        if previous >= threshold > opening and not self._holding():
            if self._door_grip_here():
                return None
            # One closing selects one target. Even a refused object grasp must not become a door
            # grip later when slower physical fingers finally cross the measured threshold.
            self._reserve_object_grasp(True)
            return {'type': 'grasp'}
        if previous < threshold <= opening and self._holding():
            return {'type': 'release'}
        return None

    def _door_grip_here(self) -> bool:
        """Prefer the nearby handle unless an accessible pickable surface is strictly nearer.

        Actual visible handles keep distance priority (ties belong to the handle). A panel-close
        candidate uses the moving body's broad AABB, which can enclose an open drawer's contents;
        an accessible, in-reach object takes priority over that approximate panel region. Visibility
        and through-panel gating remain the ordinary grasp checks.
        """
        gestures = getattr(getattr(self.ctx, 'runtime', None), 'gestures', None)
        fn = getattr(gestures, 'operate_candidate', None)
        grasp = getattr(self.ctx, 'grasp', None)
        if not callable(fn) or grasp is None:
            return False
        tool = grasp.eef_position()
        info_fn = getattr(gestures, 'operate_candidate_info', None)
        if not callable(info_fn):
            return fn(tool) is not None
        candidate = info_fn(tool)
        if candidate is None:
            return False
        nearest = getattr(grasp, 'nearest_pickable', None)
        can_grasp = getattr(grasp, 'can_grasp', None)
        distance = getattr(getattr(grasp, 'registry', None), 'distance', None)
        if not all(callable(f) for f in (nearest, can_grasp, distance)):
            return True
        object_id, _ = nearest()
        if object_id is None or not can_grasp(object_id).ok:
            return True
        object_distance = float(distance(object_id, tool, 'bbox'))
        if candidate.get('part') == 'panel':
            # A point inside a drawer's moving-body box has distance zero even
            # when the actual floor/panel is well behind the reachable object.
            # Do not turn a normal vessel pickup into a drawer-close gesture.
            log = getattr(getattr(self.ctx, 'event_log', None), 'log', None)
            if callable(log):
                log('gripper_target_selection', selected='object', object_id=object_id,
                    appliance_id=candidate.get('object_id'), candidate_part='panel',
                    candidate_distance_m=float(candidate['distance_m']), object_distance_m=object_distance,
                    reason='accessible_object_before_broad_panel_region')
            return False
        return not object_distance + 1e-6 < float(candidate['distance_m'])

    def _reserve_object_grasp(self, active: bool) -> None:
        gestures = getattr(getattr(self.ctx, 'runtime', None), 'gestures', None)
        reserve = getattr(gestures, 'reserve_object_grasp', None)
        if callable(reserve):
            reserve(bool(active))

    def _base_pose(self) -> Tuple[float, float, float]:
        position, orientation = self.ctx.robot.get_pose()
        return float(position[0]), float(position[1]), yaw_of_wxyz(orientation)

    def _measure_base_velocity(self, pose0, duration: float):
        x0, y0, yaw0 = pose0
        x1, y1, yaw1 = self._base_pose()
        dyaw = wrap_angle(yaw1 - yaw0)
        mid = yaw0 + 0.5 * dyaw
        forward = math.cos(mid) * (x1 - x0) + math.sin(mid) * (y1 - y0)
        left = -math.sin(mid) * (x1 - x0) + math.cos(mid) * (y1 - y0)
        if duration <= 0:
            self._base_velocity = self._zero_base_velocity()
        elif getattr(self.adapter, 'holonomic', False):
            self._base_velocity = (forward / duration, left / duration, dyaw / duration)
        else:
            self._base_velocity = (forward / duration, dyaw / duration)

    def _zero_base_velocity(self):
        return (0.0, 0.0, 0.0) if getattr(getattr(self, 'adapter', None), 'holonomic', False) else (0.0, 0.0)

    def _termination(self) -> Tuple[bool, bool, Optional[str]]:
        """(terminated, truncated, end reason): a runtime reason in `time_limit_reasons` (its horizon) and
        `max_episode_s` are time limits, i.e. truncation; any other runtime end is termination."""
        runtime = getattr(self.ctx, 'runtime', None)
        done = getattr(runtime, 'done', None) if runtime is not None else None
        if callable(done) and bool(done()):
            reason = runtime_end_reason(runtime) or 'done'
            if reason in self.config.time_limit_reasons:
                return False, True, str(reason)
            return True, False, str(reason)
        limit = self.config.max_episode_s
        if limit is not None and self.elapsed_s >= float(limit) - 1e-9:
            return False, True, 'max_episode_s'
        return False, False, None

    def _completed_tasks(self) -> int:
        runtime = getattr(self.ctx, 'runtime', None) if self.ctx is not None else None
        if runtime is None:
            return 0
        order = getattr(getattr(runtime, 'taskbook', None), 'completion_order', None)
        if order is not None:
            return len(order)
        status = getattr(runtime, 'status', None)
        tasks = (status() or {}).get('tasks') if callable(status) else None
        if isinstance(tasks, Mapping):
            return sum(1 for t in tasks.values() if isinstance(t, Mapping) and t.get('completed'))
        return 0

    def _reward(self) -> float:
        if self.config.reward != 'task_progress':
            return 0.0
        done = self._completed_tasks()
        reward, self._progress = float(done - self._progress), done
        return reward

    def _privileged(self, final: bool) -> Dict[str, Any]:
        ctx = self.ctx
        x, y, yaw = self._base_pose()
        out = {'robot_pose': [x, y, yaw], 'tool_world': jsonable(np.asarray(ctx.grasp.eef_position(), dtype=float)),
               'status': jsonable(ctx._hook('status') or {}) if ctx.runtime is not None else {}}
        report = getattr(ctx.runtime, 'preset_report', None) if ctx.runtime is not None else None
        if report is not None:
            out['preset_report'] = jsonable({k: v for k, v in report.items() if k != 'digest_values'})
            out['skill'] = self.config.skill
        if final:
            out['summary'] = self.evaluator_summary()
        return out

    # ------------------------------------------------------------------ observation
    def _read_cameras(self) -> Dict[str, Mapping[str, Any]]:
        """Re-read the selected cameras after a render and store them in the robot observation."""
        ctx = self.ctx
        sensors = getattr(ctx.robot, 'sensors', {}) or {}
        raw = ctx.last_obs if isinstance(ctx.last_obs, dict) else {}
        store = raw.setdefault('sensors', {}) if isinstance(raw, dict) else {}
        out = {}
        for cam in self.config.cameras:
            sensor = sensors.get(cam)
            if sensor is None:
                raise RuntimeError(f'the robot has no sensor {cam!r} (sensors: {sorted(sensors)})')
            data = sensor.get_data()
            store[cam] = data
            out[cam] = data
        ctx.last_obs = raw
        return out

    def _raw_sensor(self, name: str) -> Mapping[str, Any]:
        raw = self.ctx.last_obs if isinstance(self.ctx.last_obs, Mapping) else {}
        sensors = raw.get('sensors') if isinstance(raw.get('sensors'), Mapping) else {}
        return sensors.get(name) or {}

    def _tool_in_base(self) -> List[float]:
        ctx = self.ctx
        position, orientation = ctx.robot.get_pose()
        tool = np.asarray(ctx.grasp.eef_position(), dtype=float)
        yaw = yaw_of_wxyz(orientation)
        dx, dy, dz = tool[0] - float(position[0]), tool[1] - float(position[1]), tool[2] - float(position[2])
        c, s = math.cos(yaw), math.sin(yaw)
        return [c * dx + s * dy, -s * dx + c * dy, dz]

    def _observe(self, warmup: bool, *, capture_images=True, runtime_obs=None) -> Tuple[dict, int, Dict[str, bool]]:
        """Render once (at reset: up to `warmup_renders` syncs until the cameras are valid, then
        `reset_settle_syncs` more), read, assemble."""
        cfg = self.config
        ctx = self.ctx
        renders, cams = 0, {}
        camera_started = time.perf_counter()
        capture=None
        if capture_images and cfg.camera_sync == REGISTERED_POLICY_CAMERAS:
            from .policy_camera_capture import read_policy_frame
            try:
                cams,renders,capture=read_policy_frame(self,reset=warmup)
            except Exception:
                # A preceding control command was already applied by step().
                # Do not admit stale pixels or allow the client to repeat it.
                self._ended='policy_camera_alignment_failure'
                raise
        attempts = (0 if not capture_images or capture is not None else max(1, int(cfg.warmup_renders)) if warmup else 1)
        for _ in range(attempts):
            renders += int(self.backend.render(ctx, cfg, cfg.cameras) or 1)
            cams = self._read_cameras()
            if all(bool(d.get('valid')) for d in cams.values()):
                break
        if capture_images and capture is None and warmup and cfg.cameras and int(cfg.reset_settle_syncs) > 0:
            # the renderer's temporal history (anti-aliasing / denoiser / exposure) still holds the previous
            # view after an in-place reset: a few more syncs of the static start state let it settle
            for _ in range(int(cfg.reset_settle_syncs)):
                renders += int(self.backend.render(ctx, cfg, cfg.cameras) or 1)
            cams = self._read_cameras()
        self._runtime_timing['camera_capture_registration_ms'] = (time.perf_counter()-camera_started)*1000
        assembly_started = time.perf_counter()
        consume_messages = runtime_obs is None
        if runtime_obs is None:
            runtime_obs = ctx.observation() if getattr(ctx, 'runtime', None) is not None else {}
            self._runtime_observation_cache = copy.deepcopy({k: v for k,v in runtime_obs.items() if k not in ('sensors', 'proprioception')})
        obs: Dict[str, Any] = {'images': {}, 'observation_kind': 'camera' if capture_images else 'public_state'}
        if cfg.include_depth:
            obs['depth'] = {}
        obs['camera_valid'] = {}
        fresh = {}
        for cam in cfg.cameras if capture_images else ():
            data = cams.get(cam) or {}
            native_hw = self.native_shape(cam)
            obs['images'][cam] = self._camera_image(cam, camera_rgb(data, native_hw))
            if cfg.include_depth and self._camera_specs[cam]['depth']:
                obs['depth'][cam] = self._camera_image(cam, camera_depth(data, native_hw), depth=True)
            obs['camera_valid'][cam] = bool(data.get('valid'))
            fresh[cam] = bool(data.get('fresh'))
        if cfg.include_proprio:
            values = list(self.adapter.proprio_joints(ctx)) + self._tool_in_base() + list(self._base_velocity)
            values.append(1.0 if self._held_object(runtime_obs) is not None else 0.0)
            obs['proprio'] = np.asarray(values, dtype=np.float32)
            obs['proprio_names'] = list(self.proprio_names())
        if cfg.include_lidar:
            parts = []
            for n in self.lidar_names():
                spec = self.adapter.lidar_specs()[n]
                parts.append(lidar_ranges(self._raw_sensor(n), spec['num_rays'], spec['max_range']))
            obs['lidar'] = np.concatenate(parts).astype(np.float32)
        if cfg.include_imu:
            obs['imu'] = imu_vector(self._raw_sensor(cfg.imu_sensor), self._imu_outputs())
        pending = list(runtime_obs.get('messages') or [])
        obs['instruction'] = instruction_text(pending, cfg.instruction_kinds)
        new_messages = jsonable(list(runtime_obs.get('new_messages') or []))
        if consume_messages:
            self._transcript.extend(new_messages)  # observe replays the cached public receipt
        obs['messages'] = new_messages
        obs['action_results'] = jsonable(list(runtime_obs.get('action_results') or []))
        obs['known_objects'] = jsonable(list(runtime_obs.get('known_objects') or []))
        if cfg.assisted_object_skills and capture_images:
            usable = {name for name in cfg.cameras if obs['camera_valid'].get(name) and fresh.get(name)}
            obs['object_skill_targets'] = ctx.object_skills.observe_targets(ctx, usable)
        if cfg.manipulation_mode == ALL_MAGIC:
            placement = ctx.runtime.world.explicit_placement
            mechanisms = ctx.runtime.world.observed_mechanisms
            people = ctx.runtime.world.observed_people
            if capture_images:
                usable = {name for name in cfg.cameras if obs['camera_valid'].get(name) and fresh.get(name)}
                mechanisms.observe(usable)
                people.observe(usable)
                placement.discover(usable)
            obs['observed_people'] = jsonable(people.observation())
            obs['observed_mechanisms'] = jsonable(mechanisms.observation())
            obs['placement_targets'] = jsonable(placement.targets())
            obs['placement'] = jsonable(placement.status(refresh=True))
        obs['held_object'] = self._held_object(runtime_obs)
        obs['gripper_contact'] = self._gripper_contact()
        obs['appliance_states'] = jsonable(list(runtime_obs.get('appliance_states') or []))
        obs['ambient'] = [str(a) for a in (runtime_obs.get('ambient') or [])]
        obs['sim_time'] = float(runtime_obs['sim_time']) if 'sim_time' in runtime_obs else round(self.elapsed_s, 9)
        self._runtime_timing['public_observation_assembly_ms'] = (time.perf_counter()-assembly_started)*1000
        bind_started = time.perf_counter()
        if capture is not None:
            from .policy_camera_capture import bind_returned_observation
            try:
                obs['camera_capture']=bind_returned_observation(self,capture,obs)
            except Exception:
                self._ended='policy_camera_alignment_failure'
                raise
        self._runtime_timing['image_digest_manifest_ms'] = (time.perf_counter()-bind_started)*1000
        obs['physics_receipt'] = self._physics_receipt(obs['sim_time'])
        obs['transcript'] = transcript_text(self._transcript)
        self._last_obs = obs
        return obs, renders, fresh

    def _held_object(self, runtime_obs: Mapping[str, Any]) -> Optional[str]:
        if 'held_object' in runtime_obs:
            held = runtime_obs['held_object']
        else:
            held = getattr(getattr(self.ctx, 'grasp', None), 'held_object_id', None)
        return None if held is None else str(held)

    # ------------------------------------------------------------------ evaluator side (privileged)
    def evaluator_summary(self) -> Dict[str, Any]:
        """The episode runtime's evaluator summary (privileged: for scoring, never a policy input)."""
        runtime = getattr(self.ctx, 'runtime', None) if self.ctx is not None else None
        summary = getattr(runtime, 'summary', None)
        return jsonable(summary() or {}) if callable(summary) else {}

    def delivered_messages(self) -> List[Dict[str, Any]]:
        """Every message delivered to the robot this episode (the outbox, policy-facing envelopes)."""
        runtime = getattr(self.ctx, 'runtime', None) if self.ctx is not None else None
        delivered = getattr(getattr(runtime, 'outbox', None), 'delivered', None)
        return jsonable(delivered()) if callable(delivered) else []

    # ------------------------------------------------------------------ spec
    @property
    def spec(self) -> 'SpecAccessor':
        """``env.spec()`` -> `describe()`; attribute access (``env.spec.id``) and wrappers see a gymnasium
        `EnvSpec` (`gym_spec()`), so gymnasium's wrappers keep working."""
        return SpecAccessor(self)

    @spec.setter
    def spec(self, value):  # gymnasium.make assigns the registered EnvSpec here
        self.__dict__['_gym_spec'] = value

    def gym_spec(self):
        """The gymnasium `EnvSpec` (the registered one when made through gymnasium.make)."""
        stored = self.__dict__.get('_gym_spec')
        if stored is not None:
            return stored
        from gymnasium.envs.registration import EnvSpec

        name = (self.config.episode if self.config.case_factory is None else getattr(self.case, 'name', 'case')) or 'case'
        return EnvSpec(id=f'HERA/{name}-v0', entry_point='evaluation_benchmarks.vla.env:HeraEnv')

    def describe(self) -> Dict[str, Any]:
        """JSON-serialisable description of the observation and action spaces (names, shapes, dtypes,
        units, ranges, index order of the flat vectors) and the timing / reward / termination rules."""
        cfg = self.config
        cameras = {}
        for cam in cfg.cameras:
            h, w = self.camera_shape(cam)
            spec = self._camera_specs[cam]
            native_w, native_h = spec['resolution']
            entry = {'shape': [h, w, 3], 'dtype': 'uint8', 'units': 'RGB', 'native_shape': [native_h, native_w, 3],
                     'rotate_deg_ccw': cfg.camera_rotation(cam),
                     'resize': None if cfg.camera_image_size(cam) is None else cfg.camera_resize(cam),
                     'model': spec.get('model', ''), 'hfov_deg': spec.get('hfov_deg'),
                     'hfov_axis': 'across the native width', 'intrinsics': self._intrinsics(cam),
                     'depth': bool(cfg.include_depth and spec['depth'])}
            if entry['depth']:
                entry['depth_shape'] = [h, w]
                entry['depth_range_m'] = spec.get('depth_range')
            cameras[cam] = entry
        observation = {
            'space': describe_space(self.observation_space),
            'cameras': cameras,
            'images': 'uint8 H x W x 3 RGB per camera (monochrome imagers repeated to 3 channels)',
            'depth': 'float32 H x W metres per depth camera; 0 = no data (outside the depth range)',
            'camera_valid': 'bool per camera: the image is a real rendered frame (false for the empty first frames)',
            'instruction': {'type': 'str', 'kinds': list(cfg.instruction_kinds),
                            'format': 'one "<speaker_id>: <text>" line per delivered, unacknowledged message, delivery order',
                            'acknowledge': 'optional and never scored: ack / ack_all only remove messages from instruction'},
            'transcript': {'type': 'str', 'kinds': 'all (requests and replies)',
                           'format': 'one "<speaker_id>: <text>" line per message delivered this episode, delivery order; '
                                     'acknowledging does not remove anything'},
            'messages': {'type': 'list', 'item_keys': ['message_id', 'seq', 'sim_time', 'speaker_id', 'kind', 'text', 'reply_to'],
                         'meaning': 'envelopes delivered since the previous step'},
            'action_results': {'type': 'list', 'item_keys': ['action_id', 'type', 'ok', 'status', 'sim_time', 'error?'],
                               'meaning': 'acknowledgements that changed since the previous step (pending -> completed / failed)'},
            'known_objects': {'type': 'list', 'item_keys': ['object_id', 'class', 'first_seen', 'last_seen']},
            'held_object': {'type': 'str|null'},
            'gripper_contact': {'type': 'dict|null', 'item_keys': ['valid', 'frame', 'status'],
                                'meaning': 'finger-contact observation, null if the contact sensor is unbound'},
            'ambient': {'type': 'list[str]', 'meaning': 'sounds and signals the robot perceives this step wherever it is '
                                                        '(e.g. "smoke alarm sounding" while an alarm is on); empty when quiet'},
            'sim_time': {'type': 'float', 'units': 's', 'meaning': "the episode runtime's clock (the messages' sim_time)"},
        }
        if cfg.manipulation_mode == ALL_MAGIC:
            observation['observed_people'] = {'type': 'list', 'item_keys': ['person_id', 'visible', 'first_seen', 'last_seen', 'image_region?'],
                'meaning': 'camera-recognised legal person_id; current image_region has camera and normalized xyxy, omitted when not visible; no hidden recipient or role labels'}
            observation['observed_mechanisms'] = {'type': 'list', 'item_keys': ['appliance_id', 'class', 'controls', 'first_seen', 'last_seen'],
                'meaning': 'camera-recognised appliance_id and state values for the operate command; separate from graspable objects'}
            observation['placement_targets'] = {'type': 'list', 'item_keys': ['target_id', 'kind', 'relations', 'first_seen', 'last_seen']}
            from ..scenario.explicit_placement import contract as placement_contract
            observation['placement'] = {'type': 'dict|null', 'schema': placement_contract()['schema']}
        observation['appliance_states'] = {'type': 'list', 'schema': 'hera.public-appliance-interface/v1', 'modality': 'scripted_appliance_telemetry'}
        observation['observation_kind'] = {'type': 'str', 'values': ['camera', 'public_state'],
            'capture_modes': ['full', 'state'], 'default': 'full',
            'capture_only_rpc': 'observe', 'state_images': 'omitted, never stale pixels',
            'cached_public_receipt': 'observe replays last step messages and action results without draining'}
        observation['physics_receipt'] = {'type': 'dict', 'version': 'hera.physics-receipt/v1'}
        if cfg.assisted_object_skills:
            observation['object_skill_targets'] = {'type':'list','item_keys':['destination_id','operation'],
                                                   'visibility':'current local camera and supporting collider'}
        if cfg.include_proprio:
            observation['proprio'] = {'shape': [len(self.proprio_names())], 'dtype': 'float32',
                                      'names': list(self.proprio_names()), 'units': list(self.proprio_units()),
                                      'frames': 'tool_* in the robot base frame (x forward, y left, z up); base_* measured over the last policy step'}
        if cfg.include_lidar:
            names = self.lidar_names()
            parts, offset = [], 0
            for n in names:
                spec = self.adapter.lidar_specs()[n]
                if spec.get('angle_min_deg') is not None:
                    angles = (f'ray i at {spec["angle_min_deg"]} + ({spec["angle_max_deg"]} - {spec["angle_min_deg"]}) i / '
                              f'(num_rays - 1) deg about the scan frame z (+x = the laser frame x)')
                else:
                    angles = 'ray i at -pi + 2 pi i / num_rays about the scan frame z (+x = the laser frame x)'
                parts.append({'sensor': n, 'offset': offset, 'num_rays': spec['num_rays'], 'min_range': spec['min_range'],
                              'max_range': spec['max_range'], 'scan_hz': spec.get('scan_hz'), 'angles': angles,
                              **({'mount': spec['mount']} if spec.get('mount') else {})})
                offset += int(spec['num_rays'])
            observation['lidar'] = {'sensor': names[0] if len(names) == 1 else list(names), 'shape': [offset],
                                    'dtype': 'float32', 'units': 'm', 'parts': parts,
                                    'min_range': min(p_['min_range'] for p_ in parts),
                                    'max_range': max(p_['max_range'] for p_ in parts), 'scan_hz': parts[0]['scan_hz'],
                                    'angles': parts[0]['angles'] if len(parts) == 1 else 'per part (parts[k].angles)',
                                    'fill': '0 = blocked closer than min_range, max_range = no return'}
        if cfg.include_imu:
            outputs = self._imu_outputs()
            observation['imu'] = {'sensor': cfg.imu_sensor, 'dtype': 'float32',
                                  'names': [c for o in outputs for c in IMU_COMPONENTS[o][0]],
                                  'units': [IMU_COMPONENTS[o][1] for o in outputs for _ in IMU_COMPONENTS[o][0]],
                                  'axes': self.adapter.imu_specs()[cfg.imu_sensor].get('axes')}
        action = self.adapter.describe(self.action_mode)
        action.update({
            'space': describe_space(self.action_space),
            'dict_form': {'base': ('[v_forward m/s, v_left m/s, yaw_rate rad/s]' if self.adapter.holonomic
                                   else '[v_forward m/s, yaw_rate rad/s]'), 'joints': '{group: absolute goal} (mode joint)',
                          'joint_delta': '{group: delta} (mode joint_delta; head groups in mode ee_delta)',
                          'ee_delta': f'[dx, dy, dz] m in {self.adapter.ee_frame} (mode ee_delta)',
                          'wrist_delta': '[dyaw, dpitch, droll] rad (mode ee_delta)', 'gripper': '0 closed .. 1 open',
                          'command': 'structured action dict for DemoContext.act, e.g. {"type": "say", "intent": ..., "text": ...}',
                          'command_id': 'integer of the command enum (0, negative or NaN = no command)',
                          'vector': 'the flat vector (+ command_id key)'},
            'commands': self._command_entries(),
            'chunking': {'forms': ['list of actions', '2-D array (T x flat)',
                                   "{'actions': chunk[, 'command_id': int | T ints]} (other keys, e.g. an OpenPI "
                                   "response's server_timing, are ignored and listed in info['ignored_action_keys'])",
                                   "{'vector': T x flat, 'command_id': int | T ints}"],
                         'execution': 'sequential at control_hz; the observation after the last executed action',
                         'stop_on_done': cfg.stop_chunk_on_done,
                         'scalar_command_id': 'fires with the first action of a vector chunk only'},
            'hold': 'zero-order hold over the substeps; joint goals persist until changed; the adapter rate-limits',
            'gripper_grasp': {'enabled': cfg.gripper_grasp, 'threshold': cfg.gripper_grasp_threshold,
                              'rule': 'edge-triggered on the commanded gripper value: crossing below the threshold '
                                      'while nothing is held -> grasp; crossing above it while holding -> release. '
                                      'The first edge is taken from the measured opening at reset. The trigger runs '
                                      'after an explicit command of the same row, unless that command is one of '
                                      f'{sorted(GRIPPER_COMMAND_TYPES)} (then the explicit command wins).'},
        })
        if action.get('gripper_force') is not None:
            action['dict_form']['gripper_force'] = ('positive closing effort in N per finger, bounded by '
                "action.gripper_force.maximum; persists until a gripper aperture/release command; no grasp acknowledgement")
        if action.get('gripper_preload') is not None:
            action['dict_form']['gripper_preload'] = ('positive virtual spring preload in N per finger, bounded by '
                'action.gripper_preload.maximum; original native PD gains and motor limits; persists across arm/base updates; '
                'an aperture/release command cancels it; not measured contact force or grasp acknowledgement')
        from ..robots.head_optics import policy_camera_mount
        mount=getattr(self.ctx,'head_optics_receipt',None)
        from ..manipulation.hand_profile_evidence import public_hand_profile
        out = {
            'hand_profile':public_hand_profile(self.ctx,cfg.hand_profile,self.embodiment_name),
            'head_optics':cfg.head_optics,'head_camera_mount':policy_camera_mount(mount) if mount is not None else None,
            'hera_env_spec_version': SPEC_VERSION,
            # convenience keys (also found by a key search of the nested description)
            'action_mode': self.action_mode, 'cameras': list(cfg.cameras),
            'solver_profile': cfg.solver_profile,
            'proprio_names': list(self.proprio_names()) if cfg.include_proprio else [],
            'flat_action_names': [e.name for e in self.adapter.layout(self.action_mode)],
            'episode': cfg.episode if cfg.case_factory is None else None,
            'case': getattr(self.case, 'name', None), 'embodiment': self.embodiment_name,
            'timing': {'physics_hz': float(cfg.physics_hz), 'control_hz_requested': float(cfg.control_hz),
                       'control_hz': 1.0 / self.control_period_s, 'substeps': self.substeps,
                       'control_period_s': self.control_period_s, 'camera_sync': cfg.camera_sync,
                       'renders_per_step': RENDERS_PER_BATCH if cfg.camera_sync == REGISTERED_POLICY_CAMERAS else cfg.renders_per_step if cfg.camera_sync == 'render' else None,
                       'rt_subframes': cfg.rt_subframes if cfg.camera_sync == 'orchestrator' else None},
            'observation': observation,
            'action': action,
            'reward': {'type': cfg.reward, 'task_progress': '+1 per newly completed task (evaluator-derived, privileged signal)'},
            'termination': {'terminated': 'the episode runtime ended the episode for a task reason (success: all tasks done)',
                            'truncated': 'a time limit: the runtime horizon (end reasons time_limit_reasons) or '
                                         'max_episode_s of simulation time',
                            'time_limit_reasons': list(cfg.time_limit_reasons), 'max_episode_s': cfg.max_episode_s,
                            'end_reason': "info['end_reason'] on the last step",
                            'after_end': 'step raises EpisodeOverError (server: error reply EpisodeOver) until reset'},
            'info': {'privileged_info': cfg.privileged_info,
                     'keys': ['policy_steps', 'chunk_length', 'physics_steps', 'elapsed_s', 'control_period_s', 'renders',
                              'camera_fresh', 'command_acks', 'action_feedback', 'end_reason?', 'ignored_action_keys?']
                     + (['privileged'] if cfg.privileged_info else [])},
            'reset': {'first': 'boots Isaac Sim and the episode', 'later': 'in place: timeline Stop/Play + reset_case_state + warm-up',
                      'options': list(OPTION_KEYS), 'settle_syncs': int(cfg.reset_settle_syncs),
                      'seed': 'accepted and recorded, currently unused: the episode has no sampled parameters'},
            'spec_revision': self._spec_revision,
            'provisional': self.ctx is None,
            'provisional_note': 'before the first reset the action ranges come from the robot config; the reset '
                                'binds the robot and may change them (spec_revision increases)',
        }
        mode = self.episode_mode()
        if mode is not None:
            out['episode_mode'] = mode
        grasp = self._physical_gripper()
        if cfg.assisted_object_skills:
            from .verified_trajectory import PROTOCOL
            from ..manipulation.assisted_grasp import AssistedGrasp
            bound = self.ctx is not None and isinstance(getattr(self.ctx, 'grasp', None), AssistedGrasp) and grasp is not None
            if self.ctx is not None and not bound:
                raise RuntimeError('Assisted simulator and native sensor binding disagree')
            out['manipulation'] = {'protocol': PROTOCOL, 'assisted': True, 'runtime_bound': bound,
                                   'holding_basis': 'usd_fixed_joint', 'contact_source':'native_bilateral_sensor',
                                   'diagnostic_only':bool(cfg.assisted_diagnostic_prefix),
                                    'object_skill': {'operations':['pick','place','operate'],'operate_states':['open','closed'],
                                                     'physics_hz':120,'selection':'unique_exact_compatible_source_range',
                                                     'current_runtime_preverified':False}}
        elif cfg.manipulation_mode == ALL_MAGIC:
            from ..manipulation.all_magic import AllMagicGrasp
            bound = self.ctx is not None and isinstance(getattr(self.ctx, 'grasp', None), AllMagicGrasp) and grasp is not None
            # Injected backends can provide observations without Isaac sensor bindings.
            if self.ctx is not None and isinstance(self.backend, IsaacBackend) and not bound:
                raise RuntimeError('All-magic simulator and native sensor binding disagree')
            out['manipulation'] = all_magic_contract(bound=bound)  # the operable area, not the --threshold radius
        if cfg.privileged_info:
            # the arrival profile encodes the future order of the requests (MECH §1, §4): the spec reaches
            # the policy (HeraEnvClient.spec()), so it carries the profile only in privileged (debug) runs
            out['profile'] = cfg.profile
            out['skill'] = cfg.skill
        from .navigation import contract
        out['navigation'] = contract()
        out['navigation']['available'] = bool(getattr(self.adapter, 'holonomic', False))
        return out

    def _physical_gripper(self):
        """Check the actual reset context, not the requested profile or a process flag."""
        observer = getattr(self.ctx, 'contact_observer', None)
        if observer is None:
            return None
        from ..manipulation.grasp import GraspManager
        from ..manipulation.physical_contacts import PhysicalContactObserver
        from ..scenario.manager import DemoWorldAdapter, ScenarioManager

        grasp = getattr(self.ctx, 'grasp', None)
        if self.config.assisted_object_skills or self.config.manipulation_mode == ALL_MAGIC:
            grasp = getattr(grasp, 'native_contacts', None)
        actuator = getattr(getattr(self.ctx, 'robot', None), 'command_gripper', None)
        runtime = getattr(self.ctx, 'runtime', None)
        world = getattr(runtime, 'world', None)
        if (isinstance(runtime, ScenarioManager) and isinstance(world, DemoWorldAdapter) and world.ctx is self.ctx
                and isinstance(grasp, GraspManager) and isinstance(observer, PhysicalContactObserver)
                and callable(actuator) and grasp.command_gripper == actuator
                and grasp.observe_contacts == observer.observe):
            return grasp
        return None

    def _gripper_contact(self):
        grasp = self._physical_gripper()
        if grasp is None:
            return None
        state = grasp.get_state()
        # Keep raw contact actors, unobserved object IDs and world geometry private.
        valid = state['observation_valid'] and state['status'] != 'target_contact_unobservable'
        return {'valid': valid, 'frame': state['observation_frame'], 'status': state['status']}

    def _command_entries(self) -> List[Dict[str, Any]]:
        """The command enum; a command the social mode turns off is marked ``available: false`` (it returns
        the generic unsupported_action; the gesture is its channel)."""
        mode = self.episode_mode() or {}
        off = set(mode.get('commands_disabled') or ())
        out = []
        magic = self.config.manipulation_mode == ALL_MAGIC
        for i, (name, action, description) in enumerate(COMMANDS):
            if magic:  # the original (b0e3d930) descriptions; same ids and actions
                description = COMMAND_DESCRIPTIONS.get(name, description)
            entry = {'id': i, 'name': name, 'action': action, 'description': description}
            if off and action is not None:
                kind = action.get('intent') if action.get('type') == 'say' else action.get('type')
                if kind in off or (action.get('type') == 'say' and action.get('intent') == 'ask_substitute' and 'present' in off):
                    entry.update(available=False, reason='social mode gesture: use the gesture')
            out.append(entry)
        if self.config.assisted_object_skills:
            # Structured named command only. Do not publish a discrete-action ID.
            out.append({'id':None, 'name':'object_skill', 'action':{'type':'object_skill'},
                        'description':'one local assisted interaction control period', 'available':True})
        if magic:
            # Structured named commands without an enum id (the enum keeps its ids).
            described = {row['type']: row['description'] for row in STRUCTURED_COMMANDS}
            for kind in ('put_back', 'place_in_container', 'open', 'close'):
                out.append({'id': None, 'name': kind, 'action': {'type': kind}, 'description': described[kind],
                            'available': True})
        return out

    def _intrinsics(self, cam: str) -> Optional[List[List[float]]]:
        """Pinhole camera matrix of the observation image (native hfov across the native width, then
        `image_rotate`, then `image_size` / `image_resize`)."""
        spec = self._camera_specs[cam]
        hfov = spec.get('hfov_deg')
        if not hfov:
            return None
        native_w, native_h = spec['resolution']
        k = pinhole_intrinsics(native_w, native_h, hfov)
        rotation = self.config.camera_rotation(cam)
        k = rotate_intrinsics(k, (native_h, native_w), rotation)
        k = resize_intrinsics(k, rotated_hw((native_h, native_w), rotation), self.config.camera_image_size(cam),
                              self.config.camera_resize(cam))
        return [[round(float(v), 6) for v in row] for row in k]


class SpecAccessor:
    """What ``HeraEnv.spec`` returns: callable (``env.spec()`` = `HeraEnv.describe()`, the JSON description)
    and, for gymnasium, a stand-in for its `EnvSpec` (attributes and deep copies resolve to `gym_spec()`)."""

    __slots__ = ('_env',)

    def __init__(self, env: 'HeraEnv'):
        self._env = env

    def __call__(self) -> Dict[str, Any]:
        return self._env.describe()

    def __getattr__(self, name):
        return getattr(self._env.gym_spec(), name)

    def __deepcopy__(self, memo):
        import copy

        return copy.deepcopy(self._env.gym_spec(), memo)

    def __repr__(self):
        return f'SpecAccessor({self._env.gym_spec().id})'


def make_env(name: str = 'E08_thick_book@kujiale_0075', backend=None, agent_profile: Optional[str] = None, **kwargs) -> HeraEnv:
    """`HeraEnv` of the registered episode `name` (`scenario.episode_registry.EPISODES`); keyword arguments are
    `HeraEnvConfig` fields. `agent_profile` ('pure_vla' | 'hierarchical' | 'scripted') fills the evaluation-mode
    defaults (`HeraEnvConfig.with_profile`); explicit keywords win."""
    if agent_profile is not None:
        return HeraEnv(HeraEnvConfig.with_profile(agent_profile, episode=name, **kwargs), backend=backend)
    return HeraEnv(HeraEnvConfig(episode=name, **kwargs), backend=backend)
