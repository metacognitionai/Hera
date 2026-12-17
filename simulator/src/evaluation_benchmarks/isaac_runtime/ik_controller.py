"""Ridgeback and Rfranka arm kinematics with Isaac Sim 6's PINK extension."""
# (C) Copyright 2023-2024, PJLAB

from dataclasses import dataclass, field

import numpy as np

from .articulation import ArticulationAction, ArticulationSubset
from .config import InverseKinematicsControllerCfg
from .robot import BaseController, BaseRobot
from .rotations import rot_matrix_to_quat
from .scene import IScene


@dataclass
class LulaRobotDescription:
    """Read the Lula YAML chain and seed without loading the legacy Lula extension."""

    cspace: list[str]
    root_link: str | None = None
    default_q: list[float] = field(default_factory=list)
    acceleration_limits: list[float] | None = None
    jerk_limits: list[float] | None = None

    @classmethod
    def load(cls, path: str) -> 'LulaRobotDescription':
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f) or {}
        cspace = list(data.get('cspace') or [])
        if not cspace:
            raise ValueError(f'robot description {path} defines no cspace joints')
        default_q = [float(v) for v in (data.get('default_q') or [])]
        if default_q and len(default_q) != len(cspace):
            raise ValueError(f'robot description {path}: default_q has {len(default_q)} entries for {len(cspace)} joints')
        return cls(
            cspace=cspace,
            root_link=data.get('root_link'),
            default_q=default_q or [0.0] * len(cspace),
            acceleration_limits=data.get('acceleration_limits'),
            jerk_limits=data.get('jerk_limits'),
        )


def _se3(position, orientation_wxyz):
    """``pin.SE3`` from a position and a scalar-first quaternion (Isaac Sim convention)."""
    import pinocchio as pin

    w, x, y, z = (float(v) for v in orientation_wxyz)
    rotation = pin.Quaternion(w, x, y, z).normalized().toRotationMatrix()
    return pin.SE3(rotation, np.asarray(position, dtype=np.float64).reshape(3))


def _disambiguate_frame_names(model) -> None:
    """Keep body names unique for Pinocchio when a fixed joint shares a body name."""
    import pinocchio as pin

    seen = {}
    for frame in model.frames:
        seen.setdefault(frame.name, []).append(frame)
    for name, frames in seen.items():
        if len(frames) < 2:
            continue
        for frame in frames:
            if frame.type != pin.FrameType.BODY:
                frame.name = f'{name}_joint_frame'


class PinkArmSolver:
    """Solve in the moving arm base frame, locking joints outside the Lula chain."""

    def __init__(
        self,
        urdf_path: str,
        description: LulaRobotDescription,
        end_effector_frame: str,
        position_tolerance: float = 1e-3,
        orientation_tolerance: float = 1e-2,
        max_iterations: int = 50,
        orientation_cost: float = 1.0,
        posture_cost: float = 1e-3,
        restarts: int = 2,
        use_default_seed: bool = True,
    ):
        import pinocchio as pin
        import pink
        from pink.limits import ConfigurationLimit
        from pink.tasks import FrameTask, PostureTask

        full_model = pin.buildModelFromUrdf(urdf_path)
        missing = [j for j in description.cspace if not full_model.existJointName(j)]
        if missing:
            raise ValueError(f'cspace joints {missing} are not in {urdf_path}')
        _disambiguate_frame_names(full_model)
        locked = [jid for jid in range(1, full_model.njoints) if full_model.names[jid] not in description.cspace]
        self.model = pin.buildReducedModel(full_model, locked, pin.neutral(full_model))
        self.data = self.model.createData()
        self.cspace = list(description.cspace)
        self.root_frame = description.root_link or self.model.frames[1].name
        self.eef_frame = end_effector_frame
        for frame in (self.root_frame, self.eef_frame):
            if not self.model.existFrame(frame):
                raise ValueError(f"frame '{frame}' does not exist in {urdf_path}")
        self.q_index = np.array([self.model.joints[self.model.getJointId(j)].idx_q for j in self.cspace])
        self.q_default = np.zeros(self.model.nq)
        self.q_default[self.q_index] = description.default_q
        self.position_tolerance = position_tolerance
        self.orientation_tolerance = orientation_tolerance
        self.max_iterations = max_iterations
        self.restarts = restarts
        self.use_default_seed = use_default_seed
        self.last_iterations = 0
        self._orientation_cost = orientation_cost

        self.configuration = pink.Configuration(self.model, self.data, self.q_default.copy())
        self.frame_task = FrameTask(self.eef_frame, position_cost=1.0, orientation_cost=orientation_cost, lm_damping=1e-3)
        self.posture_task = PostureTask(cost=posture_cost)
        self.posture_task.set_target(self.q_default.copy())
        self.limits = [ConfigurationLimit(self.model)]

    def cspace_to_q(self, cspace_positions) -> np.ndarray:
        q = self.q_default.copy()
        q[self.q_index] = np.asarray(cspace_positions, dtype=np.float64)
        return q

    def q_to_cspace(self, q) -> np.ndarray:
        return np.asarray(q)[self.q_index]

    def forward_kinematics(self, cspace_positions, frame: str | None = None):
        """Return the pose of a frame (by default the end effector) relative to the root."""
        self.configuration.update(self.cspace_to_q(cspace_positions))
        root = self.configuration.get_transform_frame_to_world(self.root_frame)
        target = self.configuration.get_transform_frame_to_world(frame or self.eef_frame)
        return root.inverse() * target

    def solve(self, seed_cspace_positions, target_root_to_eef, use_orientation: bool = True, restarts: int | None = None):
        """Try measured joints first, then optional default and deterministic perturbed seeds.

        Return joint positions, convergence, position error and orientation error.
        """
        seed = np.asarray(seed_cspace_positions, dtype=np.float64)
        self.last_iterations = 0
        best = None
        rng = np.random.default_rng(0)
        seeds = [seed]
        if self.use_default_seed:
            seeds.append(self.q_to_cspace(self.q_default))
        seeds.extend(seed + rng.normal(scale=0.5, size=seed.shape)
                     for _ in range(self.restarts if restarts is None else restarts))
        for candidate in seeds:
            result = self._solve_from(candidate, target_root_to_eef, use_orientation)
            if best is None or (result[2] + result[3]) < (best[2] + best[3]):
                best = result
            if result[1]:
                break
        return best

    def _solve_from(self, seed_cspace_positions, target_root_to_eef, use_orientation: bool):
        import pink
        import qpsolvers
        import scipy.sparse as sp

        self.configuration.update(self.cspace_to_q(seed_cspace_positions))
        base_to_root = self.configuration.get_transform_frame_to_world(self.root_frame)
        target = base_to_root * target_root_to_eef
        if not use_orientation:
            target = target.copy()
            target.rotation = self.configuration.get_transform_frame_to_world(self.eef_frame).rotation
        self.frame_task.set_orientation_cost(self._orientation_cost if use_orientation else 0.0)
        self.frame_task.set_target(target)
        tasks = [self.frame_task, self.posture_task]

        converged = False
        position_error = orientation_error = float('inf')
        for _ in range(self.max_iterations):
            self.last_iterations += 1
            problem = pink.build_ik(self.configuration, tasks, dt=1.0, damping=1e-6, limits=self.limits)
            problem.P = sp.csc_matrix(problem.P)
            if problem.G is not None:
                problem.G = sp.csc_matrix(problem.G)
            if problem.A is not None:
                problem.A = sp.csc_matrix(problem.A)
            result = qpsolvers.solve_problem(problem, solver='osqp')
            if not result.found or result.x is None:
                break
            self.configuration.integrate_inplace(result.x, 1.0)
            error = self.frame_task.compute_error(self.configuration)
            position_error = float(np.linalg.norm(error[:3]))
            orientation_error = float(np.linalg.norm(error[3:])) if use_orientation else 0.0
            if position_error < self.position_tolerance and orientation_error < self.orientation_tolerance:
                converged = True
                break
        return self.q_to_cspace(self.configuration.q), converged, position_error, orientation_error


@BaseController.register('InverseKinematicsController')
class InverseKinematicsController(BaseController):
    """Convert end-effector pose targets to articulation joint actions."""

    def __init__(self, config: InverseKinematicsControllerCfg, robot: BaseRobot, scene: IScene):
        from isaacsim.core.experimental.utils.app import enable_extension

        # The extension puts pinocchio and pink on sys.path after SimulationApp starts.
        enable_extension('isaacsim.robot_motion.pink')
        import isaacsim.robot_motion.pink  # noqa: F401

        super().__init__(config=config, robot=robot, scene=scene)
        self.threshold = 0.01 if config.threshold is None else config.threshold
        self._description = LulaRobotDescription.load(config.robot_description_path)
        self._solver = PinkArmSolver(
            urdf_path=config.robot_urdf_path,
            description=self._description,
            end_effector_frame=config.end_effector_frame_name,
            position_tolerance=min(self.threshold, 1e-3),
            max_iterations=config.max_iterations,
            restarts=config.restarts,
            use_default_seed=config.use_default_seed,
        )
        self.joint_subset = ArticulationSubset(robot.articulation, self._solver.cspace)
        self._reference = config.reference or 'world'
        assert self._reference in ('world', 'robot', 'arm_base'), f'unknown ik controller reference {self._reference}'
        self.success = False
        self.last_action = None
        self._robot_scale = robot.get_robot_scale()
        if self._reference == 'robot':
            self._ik_base_local_pose = robot.get_robot_ik_base().get_local_pose()

    def get_ik_base_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        if self._reference == 'robot':
            return self.robot.get_robot_ik_base().get_local_pose()
        if self._reference == 'arm_base':
            return np.array([0, 0, 0]), np.array([1, 0, 0, 0])
        return self.robot.get_robot_ik_base().get_pose()

    def _ik_base_transform(self):
        position, orientation = self.get_ik_base_world_pose()
        return _se3(np.asarray(position, dtype=np.float64) / self._robot_scale, orientation)

    def _current_cspace_positions(self) -> np.ndarray:
        positions = self.joint_subset.get_joint_positions()
        if positions is None:  # Articulation handles become available after the first reset.
            return np.array(self._description.default_q, dtype=np.float64)
        return np.asarray(positions, dtype=np.float64)

    def forward(self, eef_target_position, eef_target_orientation) -> tuple[ArticulationAction, bool]:
        self.last_action = [eef_target_position, eef_target_orientation]
        subset = self.joint_subset
        if eef_target_position is None:
            return subset.make_articulation_action(
                joint_positions=subset.get_joint_positions(), joint_velocities=subset.get_joint_velocities()
            ), True

        use_orientation = eef_target_orientation is not None
        world_to_target = _se3(
            np.asarray(eef_target_position, dtype=np.float64) / self._robot_scale,
            eef_target_orientation if use_orientation else (1.0, 0.0, 0.0, 0.0),
        )
        root_to_target = self._ik_base_transform().inverse() * world_to_target
        positions, converged, _, _ = self._solver.solve(
            self._current_cspace_positions(), root_to_target, use_orientation=use_orientation
        )
        return subset.make_articulation_action(joint_positions=positions, joint_velocities=None), converged

    def action_to_control(self, action: list | np.ndarray) -> ArticulationAction:
        assert len(action) == 2, 'action must contain 2 elements'
        assert self._solver is not None, 'kinematics solver is not initialized'
        position = None if action[0] is None else np.array(action[0])
        orientation = None if action[1] is None else np.array(action[1])
        result, self.success = self.forward(position, orientation)
        return result

    def get_obs(self):
        """Report the measured end-effector pose and last command status."""
        world_to_eef = self._ik_base_transform() * self._solver.forward_kinematics(self._current_cspace_positions())
        pos = np.asarray(world_to_eef.translation)
        finished = False
        if self.last_action is not None and self.last_action[0] is not None:
            distance = np.linalg.norm(pos - self.last_action[0] / self._robot_scale)
            finished = bool(distance < self.threshold * self.robot.get_robot_scale()[0])
        return self._make_ordered({
            'eef_position': pos * self._robot_scale,
            'eef_orientation': rot_matrix_to_quat(np.asarray(world_to_eef.rotation)),
            'success': self.success,
            'finished': finished,
        })
