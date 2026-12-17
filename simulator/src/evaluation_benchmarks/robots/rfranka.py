"""Rfranka: the Ridgeback + Franka with a compact 0.42 x 0.36 m chassis - HERA's embodiment
from 2026-10-19 (blueprint_batch3/BATCH3_PLAN.md).

The asset is built by ``scripts/build_rfranka_asset.py`` from ``robots/rfranka/config/rfranka.yaml`` into
``<HERA_ASSET_ROOT>/Robots/rfranka/rfranka.usda``, a layer over the stock ridgeback_franka.usd. The robot reuses the
`RidgebackFranka` adapter (virtual planar base driven by chassis-local velocities, PINK Cartesian IK at the fingertip
point) and adds:

* the camera mast's pan / tilt head (``action['head'] = [pan, tilt]`` joint targets in rad; negative tilt looks down), rate-limited to ``max_head_speed``;
* the HERA sensor suite of the YAML (`make_rfranka_sensor_cfgs`): two Hokuyo UST-10LX scans (front / rear, 270 deg,
  PhysX raycasts that ignore the robot's own colliders), a D435if RGB-D head camera, a D405 RGB-D hand camera and a
  base IMU;
* ``get_obs`` extras: the head joints, the gripper opening and the base pose in the planar joints.

The adapter defers pxr and omni imports until after SimulationApp starts.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from pydantic import Field

from evaluation_benchmarks.core import assets
from evaluation_benchmarks.isaac_runtime.articulation import ArticulationAction
from evaluation_benchmarks.isaac_runtime.config import InverseKinematicsControllerCfg
from evaluation_benchmarks.isaac_runtime.robot import BaseRobot
# Keep the session and its factory importable from this robot module.
from evaluation_benchmarks.manipulation.teleop import RfrankaJointSession, rfranka_joint_session  # noqa: F401
from evaluation_benchmarks.robots.ridgeback_franka import RidgebackFranka, RidgebackFrankaCfg

from evaluation_benchmarks.robots.rfranka_paths import CONFIG_PATH, ik_files as rfranka_ik_files  # noqa: E402,F401
from evaluation_benchmarks.robots.rfranka_paths import load_config as load_rfranka_config  # noqa: E402,F401
from evaluation_benchmarks.robots.rfranka_paths import usd as rfranka_usd  # noqa: E402,F401


def _head(config: dict):
    """(joint names, home, lower limits, upper limits) of the pan / tilt head (rad), or empty tuples."""
    mast = config.get('mast') or {}
    if not mast.get('enabled', True):
        return (), (), (), ()
    pan, tilt = mast['pan'], mast['tilt']
    rad = math.radians
    return ((pan['joint'], tilt['joint']), (rad(pan['home_deg']), rad(tilt['home_deg'])),
            (rad(pan['lower_deg']), rad(tilt['lower_deg'])), (rad(pan['upper_deg']), rad(tilt['upper_deg'])))


class RfrankaCfg(RidgebackFrankaCfg):
    name: str = 'rfranka'
    type: str = 'HeraRfranka'
    hand_profile: str = 'source_independent_v1'
    prim_path: str = '/rfranka'
    usd_path: str = Field(default_factory=lambda: str(rfranka_usd()))
    head_joint_names: Tuple[str, ...] = ('head_pan_joint', 'head_tilt_joint')
    head_home: Tuple[float, ...] = (0.0, math.radians(-35.0))
    head_lower: Tuple[float, ...] = (math.radians(-170.0), math.radians(-80.0))   # rad (the asset's joint limits)
    head_upper: Tuple[float, ...] = (math.radians(170.0), math.radians(30.0))
    head_stiffness: float = 2000.0
    head_damping: float = 100.0
    max_head_speed: float = Field(default=1.5, gt=0)          # rad/s per joint
    eef_contact_links: Tuple[str, ...] = ('panda_hand', 'panda_leftfinger', 'panda_rightfinger')
    footprint_radius_m: float = 0.28
    # the Franka's URDF joint limits (rad; the lula / PINK model the planner and the IK use)
    arm_lower: Tuple[float, ...] = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
    arm_upper: Tuple[float, ...] = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
    finger_range: Tuple[float, float] = (0.0, 0.04)
    # joint-space session / scripted driver rate caps (rad/s, m/s for the fingers)
    rates: Dict[str, float] = Field(default_factory=lambda: {
        **{f'panda_joint{i}': 1.0 for i in range(1, 8)}, 'head_pan': 1.5, 'head_tilt': 1.5, 'gripper': 0.1})


def make_rfranka_sensor_cfgs(names: Optional[Sequence[str]] = None, config: Optional[dict] = None) -> list:
    """HERA sensor configs for the suite in rfranka.yaml (`names`: a subset)."""
    from evaluation_benchmarks.sensors import HeraCameraCfg, HeraImuCfg, HeraScanLidarCfg

    config = config or load_rfranka_config()
    specs = config['sensors']
    if names is not None:
        unknown = sorted(set(names) - set(specs))
        if unknown:
            raise ValueError(f'unknown Rfranka sensors {unknown}; available: {sorted(specs)}')
    head_on = bool((config.get('mast') or {}).get('enabled', True))
    out = []
    for name, spec in specs.items():
        if names is not None and name not in names:
            continue
        if spec.get('parent', '').startswith('head_') and not head_on:
            continue
        kind = spec['kind']
        if kind == 'scan_lidar':
            out.append(HeraScanLidarCfg(
                name=name, prim_path=spec['parent'], mount_offset=tuple(spec.get('mount_offset', (0, 0, 0))),
                num_rays=int(spec['num_rays']), angle_min=math.radians(float(spec['angle_min_deg'])),
                angle_max=math.radians(float(spec['angle_max_deg'])), min_range=float(spec['min_range']),
                max_range=float(spec['max_range']), scan_hz=spec.get('scan_hz'),
            ))
        elif kind == 'camera':
            depth_range = spec.get('depth_range')
            out.append(HeraCameraCfg(
                name=name, prim_path=name, resolution=tuple(spec['resolution']), hfov_deg=spec.get('hfov_deg'),
                clipping=tuple(spec['clipping']), depth=depth_range is not None,
                depth_range=tuple(depth_range) if depth_range else None,
            ))
        elif kind == 'imu':
            extra = {}
            if spec.get('mount_offset') is not None:
                extra['mount_offset'] = tuple(spec['mount_offset'])
            out.append(HeraImuCfg(name=name, prim_path=spec['parent'], output_axes=spec.get('output_axes', 'body'), **extra))
        else:
            raise ValueError(f'unknown sensor kind {kind!r} for {name}')
    return out


def make_rfranka_config(*, sensors=None, sensor_names: Optional[Sequence[str]] = None, urdf_path=None,
                        description_path=None, ik_hand_frame: str = 'panda_hand', ik_max_iterations: int = 2,
                        **kwargs) -> RfrankaCfg:
    """Rfranka robot config with the HERA sensor suite (`sensors=[]` for none, `sensor_names` for a subset);
    keyword arguments override `RfrankaCfg` fields (position, orientation, control_dt, max_base_speed, ...)."""
    config = load_rfranka_config()
    urdf_default, descriptor_default = rfranka_ik_files(config)
    arm = InverseKinematicsControllerCfg(
        name='arm_ik',
        robot_description_path=str(description_path or descriptor_default),
        robot_urdf_path=str(urdf_path or urdf_default),
        end_effector_frame_name=ik_hand_frame, threshold=0.01, reference='world',
        max_iterations=ik_max_iterations, restarts=0, use_default_seed=False,
    )
    head_joints, head_home, head_lower, head_upper = _head(config)
    links, command = config['links'], config['command']
    defaults = dict(
        usd_path=str(rfranka_usd(config)), arm_home=tuple(float(v) for v in config['arm_home']),
        base_link=links['base_link'], arm_base_link=links['arm_base_link'], hand_link=links['hand_link'],
        tool_offset=tuple(float(v) for v in links['tool_offset']),
        eef_contact_links=tuple(links['eef_contact_links']),
        max_base_speed=float(command['max_base_speed']), max_base_yaw_speed=float(command['max_base_yaw_speed']),
        head_joint_names=tuple(head_joints), head_home=tuple(head_home), head_lower=tuple(head_lower),
        head_upper=tuple(head_upper),
    )
    mast = config.get('mast') or {}
    if mast.get('enabled', True):
        drive = mast['drive']
        defaults.update(head_stiffness=float(drive['stiffness']), head_damping=float(drive['damping']))
    defaults.update(kwargs)
    if sensors is None:
        sensors = make_rfranka_sensor_cfgs(sensor_names, config)
    return RfrankaCfg(controllers=[arm], sensors=list(sensors), **defaults)


@BaseRobot.register('HeraRfranka')
class Rfranka(RidgebackFranka):
    """`RidgebackFranka` plus the pan / tilt head and the observation extras (module docstring)."""

    def __init__(self, config: RfrankaCfg, scene):
        super().__init__(config, scene)
        self._head_indices = None
        self._head_target = None

    def post_reset(self):
        super().post_reset()
        cfg = self.config
        art = self.articulation
        self._head_indices = [art.get_dof_index(n) for n in cfg.head_joint_names] if cfg.head_joint_names else []
        if self._head_indices:
            n = len(self._head_indices)
            art.set_gains(np.full(n, cfg.head_stiffness), np.full(n, cfg.head_damping), self._head_indices)
            home = np.asarray(cfg.head_home, dtype=float)
            art.set_joint_positions(home, self._head_indices)
            art.apply_action(ArticulationAction(joint_positions=home, joint_indices=self._head_indices))
            self._head_target = home.copy()

    def head_limits(self) -> np.ndarray:
        """(n, 2) lower / upper limits of the head joints (rad), from the config (the asset's joint limits)."""
        if not self._head_indices:
            return np.zeros((0, 2))
        return np.stack([np.asarray(self.config.head_lower, float), np.asarray(self.config.head_upper, float)], axis=1)

    def _drive_head(self, command):
        if not self._head_indices:
            raise ValueError('this Rfranka has no head (mast disabled)')
        target = np.asarray(command, dtype=float)
        if target.shape != (len(self._head_indices),) or not np.isfinite(target).all():
            raise ValueError(f'head must be {len(self._head_indices)} finite joint targets [pan, tilt] (rad)')
        lim = self.head_limits()
        target = np.clip(target, lim[:, 0], lim[:, 1])
        step = self.config.max_head_speed * self.config.control_dt
        current = self._head_target if self._head_target is not None else self.head_joint_positions()
        self._head_target = current + np.clip(target - current, -step, step)
        self.articulation.apply_action(ArticulationAction(joint_positions=self._head_target, joint_indices=self._head_indices))

    def head_joint_positions(self) -> np.ndarray:
        if not self._head_indices:
            return np.zeros(0)
        return np.asarray(self.articulation.get_joint_positions(self._head_indices), dtype=float)

    def gripper_opening(self) -> float:
        """Measured physical finger gap in metres (both finger travels)."""
        art = self.articulation
        idx = [art.get_dof_index(n) for n in self.config.finger_joint_names]
        return float(np.sum(art.get_joint_positions(idx)))

    def gripper_command(self) -> Optional[float]:
        """The finger gap last commanded (m, both fingers); None before any command."""
        goal = getattr(self, '_finger_goal', None)
        return None if goal is None else len(self.config.finger_joint_names) * goal

    # ---- joint space (the scripted rollout's joint session, `joint_targets` actions)
    @property
    def servo_joints(self) -> Tuple[str, ...]:
        """Logical joints a joint-space session / the scripted driver may servo."""
        head = ('head_pan', 'head_tilt') if self._head_indices else ()
        return tuple(self.config.arm_joint_names) + head + ('gripper',)

    def joint_state(self) -> Dict[str, float]:
        """{panda_joint1..7, head_pan, head_tilt, gripper (one finger's travel, m)}: measured."""
        art = self.articulation
        values = dict(zip(art.dof_names, np.asarray(art.get_joint_positions(), dtype=float)))
        out = {n: float(values[n]) for n in self.config.arm_joint_names}
        if self._head_indices:
            out['head_pan'] = float(values[self.config.head_joint_names[0]])
            out['head_tilt'] = float(values[self.config.head_joint_names[1]])
        out['gripper'] = float(values[self.config.finger_joint_names[0]])
        return out

    def joint_limits(self) -> Dict[str, Tuple[float, float]]:
        cfg = self.config
        out = {n: (float(lo), float(hi)) for n, lo, hi in zip(cfg.arm_joint_names, cfg.arm_lower, cfg.arm_upper)}
        if self._head_indices:
            out['head_pan'] = (float(cfg.head_lower[0]), float(cfg.head_upper[0]))
            out['head_tilt'] = (float(cfg.head_lower[1]), float(cfg.head_upper[1]))
        out['gripper'] = (float(cfg.finger_range[0]), float(cfg.finger_range[1]))
        return out

    def _drive_arm_joints(self, target):
        """Position targets for the 7 arm joints, rate-limited (`max_arm_joint_speed`) and kept within
        `max_arm_target_lead` of the measured joints (as the IK branch)."""
        cfg = self.config
        target = np.clip(np.asarray(target, dtype=float), np.asarray(cfg.arm_lower), np.asarray(cfg.arm_upper))
        art = self.articulation
        current = np.asarray(art.get_joint_positions(self._arm_indices), dtype=float)
        previous = art.unwrap().get_dof_position_targets(dof_indices=self._arm_indices).numpy()[0]
        limit = cfg.max_arm_joint_speed * cfg.control_dt
        target = previous + np.clip(target - previous, -limit, limit)
        target = np.clip(target, current - cfg.max_arm_target_lead, current + cfg.max_arm_target_lead)
        art.apply_action(ArticulationAction(joint_positions=target, joint_indices=self._arm_indices))

    def _drive_fingers(self, opening):
        """Update the continuous finger goal; discrete commands retain ownership.

        The inherited finite-force controller advances toward this goal once per
        tick, with the same speed bound as close/open requests.
        """
        value = float(opening)
        if not np.isfinite(value):
            raise ValueError('gripper joint target must be finite')
        if not self.gripper_command_active():
            lo, hi = self.config.finger_range
            self._finger_goal = float(np.clip(value, max(lo, self._finger_limits[0]),
                                              min(hi, self._finger_limits[1])))

    def apply_action(self, action):
        action = dict(action or {})
        head = action.pop('head', None)
        if head is not None:
            self._drive_head(head)
        targets = action.pop('joint_targets', None)
        if targets:
            arm = [targets.get(n) for n in self.config.arm_joint_names]
            if all(v is not None for v in arm):
                self._drive_arm_joints(arm)
            if self._head_indices and targets.get('head_pan') is not None and targets.get('head_tilt') is not None:
                self._drive_head([targets['head_pan'], targets['head_tilt']])
            if targets.get('gripper') is not None:
                self._drive_fingers(targets['gripper'])
        super().apply_action(action)

    def get_obs(self):
        obs = super().get_obs()
        obs['head_joint_positions'] = self.head_joint_positions()
        obs['gripper_opening'] = self.gripper_opening()
        return obs
