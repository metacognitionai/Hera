"""Ridgeback Franka using the asset's physical planar base joints.

The asset is a fixed-root articulation with X/Y/yaw DOFs; its articulation
root is not the moving chassis. Paths and drive parameters live in the config
so another asset can use the same adapter with its own mapping.
"""
from pathlib import Path

import numpy as np
from pydantic import Field, NonNegativeFloat

from evaluation_benchmarks.core import assets
from evaluation_benchmarks.isaac_runtime.articulation import ArticulationAction, IsaacsimArticulation
from evaluation_benchmarks.isaac_runtime.config import InverseKinematicsControllerCfg, RobotCfg
from evaluation_benchmarks.isaac_runtime.robot import BaseRobot
from evaluation_benchmarks.isaac_runtime.utils import gm
from evaluation_benchmarks.robots import rfranka_paths


DEFAULT_USD = str(assets.robot_dir('ridgeback_franka') / 'ridgeback_franka.usd')


class RidgebackFrankaCfg(RobotCfg):
    name: str = 'ridgeback_franka'
    type: str = 'BenchmarkRidgebackFranka'
    prim_path: str = '/ridgeback_franka'
    usd_path: str = DEFAULT_USD
    orientation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    base_link: str = 'base_link'
    arm_base_link: str = 'panda_link0'
    hand_link: str = 'panda_hand'
    tool_offset: tuple[float, float, float] = (0.0, 0.0, 0.10335)
    root_anchor_joint: str = 'world/FixedJoint'
    base_joint_names: tuple[str, str, str] = (
        'dummy_base_prismatic_x_joint', 'dummy_base_prismatic_y_joint', 'dummy_base_revolute_z_joint',
    )
    arm_joint_names: tuple[str, ...] = tuple(f'panda_joint{i}' for i in range(1, 8))
    finger_joint_names: tuple[str, str] = ('panda_finger_joint1', 'panda_finger_joint2')
    arm_home: tuple[float, ...] = (0.0, -0.5, 0.0, -2.2, 0.0, 1.7, 0.785398)
    finger_open: float = 0.035
    finger_max_effort: float = Field(default=20.0, gt=0, allow_inf_nan=False)
    finger_stiffness: float = Field(default=800.0, gt=0, allow_inf_nan=False)
    finger_damping: float = Field(default=40.0, ge=0, allow_inf_nan=False)
    finger_max_speed: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    finger_force_ramp: float = Field(default=80.0, gt=0, allow_inf_nan=False)  # N/s per finger
    base_damping: tuple[float, float, float] = (10000.0, 10000.0, 10000.0)
    # These joints are virtual planar coordinates, not physical wheel bearings.
    # The asset's legacy load-dependent friction can stall them far from spawn.
    base_joint_friction: tuple[NonNegativeFloat, NonNegativeFloat, NonNegativeFloat] = (0.0, 0.0, 0.0)
    arm_stiffness: float = 4000.0
    arm_damping: float = 200.0
    arm_max_efforts: tuple[float, ...] = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
    max_arm_joint_speed: float = Field(default=1.0, gt=0)
    max_arm_target_lead: float = Field(default=0.15, gt=0)
    max_base_speed: float = Field(default=0.6, gt=0)
    max_base_yaw_speed: float = Field(default=0.8, gt=0)
    control_dt: float = Field(default=1 / 120, gt=0)


def make_ridgeback_config(*, urdf_path=None, description_path=None, ik_hand_frame='panda_hand',
                          ik_max_iterations=2, **kwargs):
    """Use the PINK IK controller and local Franka kinematics files."""
    franka = Path(gm.ASSET_PATH) / 'robots/franka'
    urdf = franka / 'lula_franka_gen.urdf'
    descriptor = franka / 'rmpflow/robot_descriptor.yaml'
    if (not urdf_path and not urdf.is_file()) or (not description_path and not descriptor.is_file()):
        # HERA ships the same Panda arm kinematics alongside the smaller chassis.
        urdf, descriptor = rfranka_paths.ik_files()
    arm = InverseKinematicsControllerCfg(
        name='arm_ik',
        robot_description_path=str(description_path or descriptor),
        robot_urdf_path=str(urdf_path or urdf),
        end_effector_frame_name=ik_hand_frame, threshold=0.01, reference='world',
        # Incremental teleop must return promptly even for an unreachable target.
        # Continue from measured joints on the next tick instead of restarting.
        max_iterations=ik_max_iterations, restarts=0, use_default_seed=False,
    )
    return RidgebackFrankaCfg(controllers=[arm], sensors=[], **kwargs)


def _yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


@BaseRobot.register('BenchmarkRidgebackFranka')
class RidgebackFranka(BaseRobot):
    def __init__(self, config: RidgebackFrankaCfg, scene):
        super().__init__(config, scene)
        if not np.allclose(config.scale, 1):
            raise ValueError('Ridgeback physical drives currently require meter-scale assets (scale=1)')
        if len(config.arm_home) != len(config.arm_joint_names):
            raise ValueError('arm_home must match arm_joint_names')
        self.articulation = IsaacsimArticulation(
            prim_path=config.prim_path, name=config.name, usd_path=config.usd_path,
            position=config.position, orientation=config.orientation, scale=config.scale,
        )
        # Move the fixed root's world-side anchor with its spawn pose. Leaving
        # it at the authored origin pulls a nonzero spawn back on the first step.
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
        from evaluation_benchmarks.manipulation.grasp import _session_edits

        stage = scene.stage
        joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath(self.path(config.root_anchor_joint)))
        if not joint or joint.GetBody0Rel().GetTargets() or len(joint.GetBody1Rel().GetTargets()) != 1:
            raise ValueError('root_anchor_joint must connect the world to one root body')
        body = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
        local = Gf.Transform()
        local.SetTranslation(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
        local.SetRotation(Gf.Rotation(Gf.Quatd(joint.GetLocalRot1Attr().Get())))
        pose = Gf.Transform(local.GetMatrix() * UsdGeom.Xformable(body).ComputeLocalToWorldTransform(0))
        with _session_edits(stage):
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(pose.GetTranslation()))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(pose.GetRotation().GetQuat()))
            for name, friction in zip(config.base_joint_names, config.base_joint_friction):
                matches = [p for p in Usd.PrimRange(stage.GetPrimAtPath(config.prim_path))
                           if p.IsA(UsdPhysics.Joint) and p.GetName() == name]
                if len(matches) != 1:
                    raise ValueError(f'expected one base joint named {name}, found {len(matches)}')
                # Author before physics parses the asset. Isaac 6's per-axis
                # friction getter does not expose this older coefficient, so
                # setting only the newer static/dynamic/viscous terms misses it.
                matches[0].CreateAttribute('physxJoint:jointFriction', Sdf.ValueTypeNames.Float).Set(float(friction))
        self._base_indices = self._arm_indices = None
        from evaluation_benchmarks.manipulation.physical_contacts import author_gripper_force_drives, enable_robot_self_collisions

        author_gripper_force_drives(stage, config.prim_path, dict.fromkeys(config.finger_joint_names, config.finger_max_effort))
        # This is the same pre-PhysX-parse point exercised by the native A/B.
        # No task, contact, candidate object or score is available to this call.
        if getattr(config,'hand_profile',None) is not None:
            from evaluation_benchmarks.manipulation.franka_hand_coupling import configure_source_hand
            self.hand_source_receipt=configure_source_hand(stage,config.prim_path,config.hand_profile)
        self.physical_self_collision = enable_robot_self_collisions(stage, config.prim_path)
        self._finger_indices = None
        self._finger_goal = self.config.finger_open
        self._finger_target = self.config.finger_open
        self._gripper_command_active = False
        self._verified_finger_targets = None
        self._finger_force = None
        self._finger_preload = None
        self._finger_preload_applied = 0.0
        self._finger_preload_targets = None
        self._finger_effort = 0.0

    def path(self, relative):
        return self.config.prim_path + '/' + relative

    def get_robot_scale(self):
        return np.asarray(self.config.scale)

    def get_robot_base(self):
        return self._rigid_body_map[self.path(self.config.base_link)]

    def get_robot_ik_base(self):
        return self._rigid_body_map[self.path(self.config.arm_base_link)]

    def get_pose(self):
        return self.get_robot_base().get_pose()

    def tool_pose(self):
        from evaluation_benchmarks.isaac_runtime.rotations import quat_to_rot_matrix

        p, q = self._rigid_body_map[self.path(self.config.hand_link)].get_world_pose()
        return p + quat_to_rot_matrix(q) @ np.asarray(self.config.tool_offset), q

    def gripper_contact_groups(self):
        return {'left': [self.path('panda_leftfinger')], 'right': [self.path('panda_rightfinger')]}

    def command_gripper(self, aperture_m):
        """Set a persistent aperture goal for finite-force position drives."""
        aperture_m = float(aperture_m)
        if not np.isfinite(aperture_m) or aperture_m < 0:
            raise ValueError('gripper aperture must be finite and nonnegative')
        self._restore_finger_position_control()
        self._finger_preload = None
        self._finger_goal = float(np.clip(aperture_m / 2.0, *self._finger_limits))
        self._gripper_command_active = True
        return {'aperture_m': 2 * self._finger_goal, 'mode': 'finite_force_position_drive'}

    def command_gripper_force(self, per_finger_force_n, *, match_closed_drive=False):
        """Latch native closing efforts, bounded by the evaluation motor force limit.

        This is an actuator request, not a grasp acknowledgement. It reads no
        object state and creates no attachment. Native joint limits and maximum
        velocities remain unchanged. An aperture command cancels force mode.
        """
        force = float(per_finger_force_n)
        if not np.isfinite(force) or not 0.0 < force <= self.config.finger_max_effort:
            raise ValueError(f'finger force must be in (0, {self.config.finger_max_effort}] N')
        if getattr(self, '_finger_force', None) is None:
            initial_effort = 0.
            if match_closed_drive:
                if (not self._gripper_command_active or self._finger_goal!=self._finger_limits[0]
                        or getattr(self,'_finger_preload',None) is not None):
                    raise ValueError('matching a grip requires the active closed-aperture drive')
                ids = self._finger_indices
                art = self.articulation
                native = art.unwrap()
                q = np.asarray(art.get_joint_positions(ids),float)
                dq = np.asarray(art.get_joint_velocities(ids),float)
                target = native.get_dof_position_targets().numpy()[0,ids]
                velocity_target = native.get_dof_velocity_targets().numpy()[0,ids]
                pd = self.config.finger_stiffness*(target-q) + self.config.finger_damping*(velocity_target-dq)
                if pd.shape!=(2,) or not np.isfinite(pd).all():
                    raise ValueError('cannot transfer an unmeasured finger drive')
                # Request the previous PD load on the coupled pair. The normal
                # force ramp continues from that command on the next native tick.
                initial_effort = float(np.clip(pd.mean(), -force, 0.))
            art = self.articulation
            art.set_gains(np.zeros(2), np.zeros(2), self._finger_indices)
            self._finger_effort = initial_effort
        self._finger_preload = None
        self._finger_force = force
        self._finger_goal = self._finger_limits[0]
        self._gripper_command_active = True
        return {'mode': 'bounded_closing_effort', 'per_finger_force_n': force,
                'effort_at_request_n': self._finger_effort,
                'force_limit_n': self.config.finger_max_effort,
                'joint_speed_limit_mps': self.config.finger_max_speed,
                'status': 'requested'}

    def command_gripper_preload(self, per_finger_preload_n):
        """Latch a virtual spring preload using the established evaluation PD profile.

        Every physical update renews q_target = q_measured - preload / K.
        The request ramps at the configured N/s; native damping, motor force,
        velocity and joint limits remain unchanged. This is not measured contact
        force or evidence of possession. Opening or clearing ownership cancels it.
        """
        preload = float(per_finger_preload_n)
        if not np.isfinite(preload) or not 0.0 < preload <= self.config.finger_max_effort:
            raise ValueError(f'finger preload must be in (0, {self.config.finger_max_effort}] N')
        self._restore_finger_position_control()
        if getattr(self, '_finger_preload', None) is None:
            self._finger_preload_applied = 0.0
            self._finger_preload_targets = None
        self._finger_preload = preload
        self._gripper_command_active = True
        return {'mode': 'implicit_spring_preload', 'per_finger_preload_n': preload,
                'force_limit_n': self.config.finger_max_effort, 'status': 'requested'}

    def _restore_finger_position_control(self):
        if getattr(self, '_finger_force', None) is None:
            if getattr(self, '_finger_preload', None) is not None:
                self._finger_target = self.gripper_value()
            return
        self.articulation.apply_action(ArticulationAction(
            joint_efforts=np.zeros(2), joint_indices=self._finger_indices))
        self.articulation.set_gains(np.full(2, self.config.finger_stiffness),
                                    np.full(2, self.config.finger_damping), self._finger_indices)
        self._finger_force = None
        self._finger_effort = 0.0
        self._finger_target = self.gripper_value()

    def gripper_control_state(self):
        force = getattr(self, '_finger_force', None)
        preload = getattr(self, '_finger_preload', None)
        return {'mode': ('implicit_spring_preload' if preload is not None else
                        'finite_force_position_drive' if force is None else 'bounded_closing_effort'),
                'commanded_per_finger_force_n': force,
                'applied_joint_effort_n': float(getattr(self, '_finger_effort', 0.0)),
                'commanded_preload_n': preload,
                'ramped_preload_n': float(getattr(self, '_finger_preload_applied', 0.0)) if preload is not None else 0.0,
                'preload_position_targets_m': getattr(self, '_finger_preload_targets', None) if preload is not None else None,
                'force_limit_n': self.config.finger_max_effort,
                'joint_speed_limit_mps': self.config.finger_max_speed}

    def gripper_value(self) -> float:
        """Measured travel of one finger in metres (the joint-space control unit)."""
        return float(np.mean(self.articulation.get_joint_positions(self._finger_indices)))

    def gripper_command_active(self) -> bool:
        return self._gripper_command_active

    def clear_gripper_command(self) -> bool:
        """Give explicit continuous input control, starting at the measured fingers."""
        was_active = self._gripper_command_active
        if was_active:
            self._restore_finger_position_control()
            self._finger_preload = None
            self._finger_goal = self._finger_target = self.gripper_value()
            self._gripper_command_active = False
        return was_active

    def command_verified_finger_targets(self, targets):
        """Private assisted replay: one native position-drive output, never measured state."""
        values=np.asarray(targets,dtype=float)
        lo,hi=self._finger_limits
        if values.shape!=(2,) or not np.isfinite(values).all() or np.any(values<lo) or np.any(values>hi):
            raise ValueError('recorded native finger targets must be finite and inside live joint limits')
        if getattr(self,'_finger_force',None) is not None or getattr(self,'_finger_preload',None) is not None:
            raise ValueError('recorded position targets cannot overlap native effort or preload')
        self._verified_finger_targets=values.copy()

    def clear_verified_finger_targets(self):
        """Drop an unconsumed private one-tick target after success or failure."""
        self._verified_finger_targets=None

    def _drive_gripper(self):
        recorded=getattr(self,'_verified_finger_targets',None)
        if recorded is not None:
            # These are already the original native120Hz drive outputs. Do not
            # rate-limit them a second time; native motor gains/force/speed limits remain.
            self._verified_finger_targets=None
            self._finger_target=float(np.mean(recorded))
            self.articulation.apply_action(ArticulationAction(
                joint_positions=recorded,joint_indices=self._finger_indices))
            return
        preload = getattr(self, '_finger_preload', None)
        if preload is not None:
            increment = self.config.finger_force_ramp * self.config.control_dt
            self._finger_preload_applied += float(np.clip(
                preload-self._finger_preload_applied, -increment, increment))
            measured = np.asarray(self.articulation.get_joint_positions(self._finger_indices), float)
            if measured.shape != (2,) or not np.isfinite(measured).all():
                raise RuntimeError('finite native finger positions required for spring preload')
            targets = measured-self._finger_preload_applied/self.config.finger_stiffness
            # A virtual spring anchor may be below the physical lower stop.
            # Clamping that anchor to zero would erase preload on a thin sheet.
            # This writes only ordinary drive targets; actual limits stay native.
            self._finger_preload_targets = targets.tolist()
            self.articulation.apply_action(ArticulationAction(
                joint_positions=targets, joint_indices=self._finger_indices))
            return
        force = getattr(self, '_finger_force', None)
        if force is not None:
            increment = self.config.finger_force_ramp * self.config.control_dt
            self._finger_effort += float(np.clip(-force-self._finger_effort, -increment, increment))
            self._finger_effort = float(np.clip(self._finger_effort, -self.config.finger_max_effort, 0.0))
            # set_dof_efforts is transient: renew it on every physical update,
            # including ticks containing only an arm or base command.
            self.articulation.apply_action(ArticulationAction(
                joint_efforts=np.full(2, self._finger_effort), joint_indices=self._finger_indices))
            return
        step = self.config.finger_max_speed * self.config.control_dt
        self._finger_target += float(np.clip(self._finger_goal - self._finger_target, -step, step))
        self.articulation.apply_action(ArticulationAction(
            joint_positions=np.full(2, self._finger_target), joint_indices=self._finger_indices,
        ))

    def post_reset(self):
        super().post_reset()
        art = self.articulation
        self._base_indices = [art.get_dof_index(n) for n in self.config.base_joint_names]
        self._arm_indices = [art.get_dof_index(n) for n in self.config.arm_joint_names]
        fingers = self._finger_indices = [art.get_dof_index(n) for n in self.config.finger_joint_names]
        lower, upper = art.unwrap().get_dof_limits()
        self._finger_limits = (float(np.max(lower.numpy()[0][fingers])), float(np.min(upper.numpy()[0][fingers])))
        self._finger_goal = self._finger_target = float(np.clip(self.config.finger_open, *self._finger_limits))
        self._gripper_command_active = False
        self._verified_finger_targets = None
        self._finger_force = None
        self._finger_preload = None
        self._finger_preload_applied = 0.0
        self._finger_preload_targets = None
        self._finger_effort = 0.0
        art.apply_action(ArticulationAction(joint_efforts=np.zeros(2), joint_indices=fingers))
        art.set_gains(np.full(2, self.config.finger_stiffness), np.full(2, self.config.finger_damping), fingers)
        art.unwrap().set_dof_max_efforts([[self.config.finger_max_effort] * 2], dof_indices=fingers)
        art.unwrap().set_dof_max_velocities([[self.config.finger_max_speed] * 2], dof_indices=fingers)
        art.set_gains(np.zeros(3), np.asarray(self.config.base_damping), self._base_indices)
        art.set_gains(np.full(len(self._arm_indices), self.config.arm_stiffness),
                      np.full(len(self._arm_indices), self.config.arm_damping), self._arm_indices)
        art.unwrap().set_dof_max_efforts([self.config.arm_max_efforts], dof_indices=self._arm_indices)
        art.unwrap().set_dof_max_velocities(
            [[self.config.max_arm_joint_speed] * len(self._arm_indices)], dof_indices=self._arm_indices,
        )
        art.set_joint_positions(np.asarray(self.config.arm_home), self._arm_indices)
        # (the planar joints are spawn-anchored, 0 = the episode start: after Stop -> Play the
        # arm comes back stretched for a few frames and pushed the base 7.7 cm off its start, M09@kujiale_0046's VLA reset)
        art.set_joint_positions(np.zeros(len(self._base_indices)), self._base_indices)
        art.set_joint_positions(np.full(len(fingers), self.config.finger_open), fingers)
        art.apply_action(ArticulationAction(joint_positions=np.full(2, self._finger_target), joint_indices=fingers))
        art.set_joint_velocities(np.zeros(art.num_dof))

    def _drive_base(self, command):
        command = np.asarray(command, dtype=float)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError('base_velocity must be finite [forward m/s, left m/s, yaw rad/s]')
        command = command.copy()
        speed = np.linalg.norm(command[:2])
        if speed > self.config.max_base_speed:
            command[:2] *= self.config.max_base_speed / speed
        command[2] = np.clip(command[2], -self.config.max_base_yaw_speed, self.config.max_base_yaw_speed)
        # Planar axes live in the fixed root frame, while input is chassis-local.
        yaw = _yaw(self.get_robot_base().get_world_pose()[1]) - _yaw(self.articulation.get_world_pose()[1])
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy, wz = command
        targets = np.array([c * vx - s * vy, s * vx + c * vy, wz])
        self.articulation.apply_action(ArticulationAction(joint_velocities=targets, joint_indices=self._base_indices))

    def hold_arm(self):
        """Cancel stored arm motion when switching to camera controls."""
        self.articulation.apply_action(ArticulationAction(
            joint_positions=self.articulation.get_joint_positions(self._arm_indices),
            joint_velocities=np.zeros(len(self._arm_indices)), joint_indices=self._arm_indices,
        ))

    def apply_action(self, action):
        if sum(key in action for key in ('gripper_force','gripper_preload','gripper_aperture')) > 1:
            raise ValueError('choose one gripper aperture, effort or spring preload command')
        self._drive_base(action.get('base_velocity', (0.0, 0.0, 0.0)))
        for name, command in action.items():
            if name == 'base_velocity':
                continue
            if name == 'gripper_aperture':
                self.command_gripper(command)
                continue
            if name == 'gripper_force':
                self.command_gripper_force(command)
                continue
            if name == 'gripper_preload':
                self.command_gripper_preload(command)
                continue
            if name not in self.controllers:
                raise ValueError(f'unknown Ridgeback controller: {name}')
            if name == 'arm_ik' and command[0] is not None:
                from evaluation_benchmarks.isaac_runtime.rotations import quat_to_rot_matrix

                # Benchmark targets name the fingertip point, while the shared
                # URDF and USD agree exactly on panda_hand (right_gripper has a
                # different orientation and offset in the Franka URDF).
                orientation = self.tool_pose()[1] if command[1] is None else np.asarray(command[1])
                hand_position = np.asarray(command[0]) - quat_to_rot_matrix(orientation) @ np.asarray(self.config.tool_offset)
                command = [hand_position, orientation]
            control = self.controllers[name].action_to_control(command)
            # Bound IK seed changes and recovery targets to physical joint speeds.
            if control.joint_positions is not None:
                current = self.articulation.get_joint_positions(control.joint_indices)
                previous = self.articulation.unwrap().get_dof_position_targets(
                    dof_indices=control.joint_indices,
                ).numpy()[0]
                limit = self.config.max_arm_joint_speed * self.config.control_dt
                target = previous + np.clip(np.asarray(control.joint_positions) - previous, -limit, limit)
                lead = self.config.max_arm_target_lead
                control.joint_positions = np.clip(target, current - lead, current + lead)
            self.articulation.apply_action(control)
        self._drive_gripper()

    def get_obs(self):
        position, orientation = self.get_pose()
        controllers, sensors = self._get_controllers_and_sensors_obs()
        eef_position, eef_orientation = self.tool_pose()
        return self._make_ordered({
            'position': position, 'orientation': orientation,
            'eef_position': eef_position - self.articulation.offset, 'eef_orientation': eef_orientation,
            'joint_positions': self.articulation.get_joint_positions(),
            'gripper_control': self.gripper_control_state(),
            'controllers': controllers, 'sensors': sensors,
        })
