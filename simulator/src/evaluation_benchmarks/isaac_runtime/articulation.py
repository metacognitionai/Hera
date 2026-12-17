"""HERA joint commands, named joint subsets and the Isaac Sim articulation adapter."""

from dataclasses import dataclass
from functools import wraps

import numpy as np

from .rigid_body import _PhysicsPrim, _load_prim, _snapshot
from .utils import as_batch, first, log


@dataclass(eq=False, repr=False)
class ArticulationAction:
    """A command in full joint order or in the order specified by joint_indices."""

    joint_positions: list | np.ndarray | None = None
    joint_velocities: list | np.ndarray | None = None
    joint_efforts: list | np.ndarray | None = None
    joint_indices: list | np.ndarray | None = None

    def get_dof_action(self, index: int) -> dict:
        command = {}
        for key, values in (('effort', self.joint_efforts), ('velocity', self.joint_velocities),
                            ('position', self.joint_positions)):
            if values is not None and values[index] is not None:
                command[key] = values[index]
                if key == 'effort':
                    break
        return command

    def get_length(self) -> int | None:
        targets = self.joint_positions, self.joint_velocities, self.joint_efforts
        return max((len(t) for t in targets if t is not None), default=None)

    def get_dict(self) -> dict:
        result = {}
        for name in ('joint_positions', 'joint_velocities', 'joint_efforts'):
            value = getattr(self, name)
            result[name] = value.tolist() if isinstance(value, np.ndarray) else value
        return result

    def __str__(self):
        return str(self.get_dict())


class IArticulation(_PhysicsPrim):
    """One robot, with NumPy joint vectors and scalar-first root quaternions."""

    @classmethod
    def create(
        cls, simulator_type='isaac_sim', usd_path=None, prim_path=None, name=None,
        position=None, orientation=None, scale=None,
    ) -> 'IArticulation':
        if simulator_type != 'isaac_sim':
            raise ValueError(f'Invalid simulator_type: {simulator_type}')
        return IsaacsimArticulation(
            usd_path=usd_path, prim_path=prim_path, name=name,
            position=position, orientation=orientation, scale=scale,
        )

    @property
    def handles_initialized(self) -> bool:
        return self.unwrap().is_physics_tensor_entity_valid()

    @property
    def num_dof(self) -> int:
        return self.unwrap().num_dofs

    @property
    def num_bodies(self) -> int:
        return self.unwrap().num_links

    @property
    def dof_names(self) -> list[str] | None:
        try:
            return list(self.unwrap().dof_names)
        except TypeError:  # Names are unavailable until physics parses the articulation.
            return None

    def get_dof_index(self, dof_name: str) -> int:
        return int(self.unwrap().get_dof_indices(dof_name).numpy()[0])

    def apply_action(self, action: ArticulationAction):
        prim = self.unwrap()
        if action.joint_positions is not None:
            values, indices = self._resolve_targets(action.joint_positions, action.joint_indices)
            if values is not None:
                prim.set_dof_position_targets(values, dof_indices=indices)
        if action.joint_velocities is not None:
            values, indices = self._resolve_targets(action.joint_velocities, action.joint_indices)
            if values is not None:
                prim.set_dof_velocity_targets(values, dof_indices=indices)
        if action.joint_efforts is not None:
            values, indices = self._resolve_targets(action.joint_efforts, action.joint_indices)
            if values is not None:
                prim.set_dof_efforts(values, dof_indices=indices)

    def _resolve_targets(self, values, joint_indices):
        """Leave a joint's current target untouched for None or NaN commands."""
        values = np.asarray(values, dtype=object).reshape(-1)
        if joint_indices is None:
            indices = np.arange(self.num_dof, dtype=np.int32)
        else:
            indices = np.asarray(joint_indices, dtype=np.int32).reshape(-1)
        if len(values) != len(indices):
            raise ValueError(f'action has {len(values)} values for {len(indices)} joints')
        keep = [i for i, v in enumerate(values)
                if v is not None and not (isinstance(v, (float, np.floating)) and np.isnan(v))]
        if not keep:
            return None, None
        return as_batch([float(values[i]) for i in keep]), indices[keep]

    def get_applied_action(self) -> ArticulationAction:
        prim = self.unwrap()
        return ArticulationAction(
            joint_positions=first(prim.get_dof_position_targets()),
            joint_velocities=first(prim.get_dof_velocity_targets()),
            joint_efforts=first(prim.get_dof_efforts()),
        )

    def get_joint_positions(self, joint_indices=None) -> np.ndarray:
        return first(self.unwrap().get_dof_positions(dof_indices=joint_indices))

    def set_joint_positions(self, positions, joint_indices=None):
        # A direct state change must also retarget the PD drives to prevent snap-back.
        positions = as_batch(positions)
        self.unwrap().set_dof_positions(positions, dof_indices=joint_indices)
        self.unwrap().set_dof_position_targets(positions, dof_indices=joint_indices)

    def get_joint_velocities(self, joint_indices=None) -> np.ndarray:
        return first(self.unwrap().get_dof_velocities(dof_indices=joint_indices))

    def set_joint_velocities(self, velocities, joint_indices=None):
        velocities = as_batch(velocities)
        self.unwrap().set_dof_velocities(velocities, dof_indices=joint_indices)
        self.unwrap().set_dof_velocity_targets(velocities, dof_indices=joint_indices)

    def get_joint_efforts(self, joint_indices=None) -> np.ndarray:
        return first(self.unwrap().get_dof_efforts(dof_indices=joint_indices))

    def set_joint_efforts(self, efforts, joint_indices=None):
        self.unwrap().set_dof_efforts(as_batch(efforts), dof_indices=joint_indices)

    def set_enabled_self_collisions(self, flag: bool):
        self.unwrap().set_enabled_self_collisions(bool(flag))

    def set_solver_velocity_iteration_count(self, count: int):
        self.unwrap().set_solver_iteration_counts(velocity_counts=int(count))

    def set_solver_position_iteration_count(self, count: int):
        self.unwrap().set_solver_iteration_counts(position_counts=int(count))

    def set_gains(self, kps=None, kds=None, joint_indices=None):
        self.unwrap().set_dof_gains(as_batch(kps), as_batch(kds), dof_indices=joint_indices)

    def set_angular_velocity(self, velocity):
        self.unwrap().set_velocities(angular_velocities=as_batch(velocity))


class IsaacsimArticulation(IArticulation):
    def __init__(self, usd_path=None, prim_path=None, name=None, position=None, orientation=None, scale=None):
        if prim_path is None:
            raise ValueError("'prim_path' is required.")
        if name is None:
            raise ValueError("'name' is required.")

        from isaacsim.core.experimental.prims import Articulation

        self.prim = _load_prim(prim_path, usd_path)
        # Author the spawn transform on the resolved ArticulationRootAPI. Kit may
        # overwrite transforms on the asset reference when rendering the first frame.
        self._articulation = Articulation(
            prim_path,
            positions=as_batch(position),
            orientations=as_batch(orientation),
            scales=as_batch(scale),
            reset_xform_op_properties=True,
        )
        self.prim_path = prim_path
        self.name = name
        super().__init__()
        self.status = {}

    def unwrap(self):
        return self._articulation

    def save_status(self):
        self.status = get_articulation_status(self)

    def restore_status(self):
        log.info(f'=============== restore info of robot {self.name} ==============')
        if self.status:
            set_articulation_status(self, self.status)

    def post_reset(self):
        self._articulation.reset_to_default_state()


def require_initialized(method):
    """Ignore reads and writes before physics has bound the robot's DOFs."""
    @wraps(method)
    def guarded(subset, *args, **kwargs):
        if subset.is_initialized:
            return method(subset, *args, **kwargs)
        return None

    return guarded


class ArticulationSubset:
    """Access a robot in controller joint order, resolving names once physics is ready."""

    def __init__(self, articulation: IArticulation, joint_names: list[str]):
        self.articulation = articulation
        self.joint_names = joint_names
        self._joint_indices = None

    @property
    def is_initialized(self) -> bool:
        return self.articulation.handles_initialized

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def _get_joint_indices(self) -> list[int] | None:
        if self._joint_indices is None and self.is_initialized:
            self._joint_indices = list(map(self.articulation.get_dof_index, self.joint_names))
        return self._joint_indices

    @property
    def joint_indices(self):
        return self._get_joint_indices()

    def get_joint_subset_indices(self):
        return self.joint_indices

    @require_initialized
    def get_joint_positions(self):
        return np.take(self.articulation.get_joint_positions(), self.joint_indices, axis=0)

    @require_initialized
    def get_joint_velocities(self):
        return np.take(self.articulation.get_joint_velocities(), self.joint_indices, axis=0)

    @require_initialized
    def get_joint_efforts(self):
        return np.take(self.articulation.get_joint_efforts(), self.joint_indices, axis=0)

    @require_initialized
    def set_joint_positions(self, positions):
        self.articulation.set_joint_positions(positions, self.joint_indices)

    @require_initialized
    def set_joint_velocities(self, velocities):
        self.articulation.set_joint_velocities(velocities, self.joint_indices)

    @require_initialized
    def set_joint_efforts(self, efforts):
        self.articulation.set_joint_efforts(efforts, self.joint_indices)

    @require_initialized
    def map_to_articulation_order(self, joint_values) -> np.ndarray:
        """Expand a single command or batch, leaving unaddressed joints unset."""
        values = np.asarray(joint_values)
        result = np.full((*values.shape[:-1], self.articulation.num_dof), None)
        result[..., self.joint_indices] = values
        return result

    @require_initialized
    def make_articulation_action(self, joint_positions, joint_velocities):
        return ArticulationAction(joint_positions, joint_velocities, joint_indices=self.joint_indices)

    @require_initialized
    def apply_action(self, joint_positions=None, joint_velocities=None):
        command = self.make_articulation_action(joint_positions, joint_velocities)
        self.articulation.apply_action(command)

    @require_initialized
    def get_applied_action(self):
        action = self.articulation.get_applied_action()
        for field in ('joint_positions', 'joint_velocities', 'joint_efforts'):
            values = getattr(action, field)
            if values is not None:
                setattr(action, field, np.take(values, self.joint_indices, axis=0))
        action.joint_indices = self.joint_indices
        return action


def get_articulation_status(articulation: IArticulation) -> dict:
    """Retain both drive settings and instantaneous motion across physics rebuilds."""
    prim = articulation.unwrap()
    lower, upper = prim.get_dof_limits()
    stiffness, damping = prim.get_dof_gains()
    static, dynamic, viscous = prim.get_dof_friction_properties()
    positions, orientations = prim.get_world_poses()
    linear, angular = prim.get_velocities()
    com_positions, com_orientations = prim.get_link_coms()
    return {
        'dof_lower_limits': _snapshot(lower),
        'dof_upper_limits': _snapshot(upper),
        'dof_stiffnesses': _snapshot(stiffness),
        'dof_dampings': _snapshot(damping),
        'dof_max_efforts': _snapshot(prim.get_dof_max_efforts()),
        'dof_static_frictions': _snapshot(static),
        'dof_dynamic_frictions': _snapshot(dynamic),
        'dof_viscous_frictions': _snapshot(viscous),
        'dof_max_velocities': _snapshot(prim.get_dof_max_velocities()),
        'dof_armatures': _snapshot(prim.get_dof_armatures()),
        'root_positions': _snapshot(positions),
        'root_orientations': _snapshot(orientations),
        'root_linear_velocities': _snapshot(linear),
        'root_angular_velocities': _snapshot(angular),
        'dof_positions': _snapshot(prim.get_dof_positions()),
        'dof_velocities': _snapshot(prim.get_dof_velocities()),
        'dof_efforts': _snapshot(prim.get_dof_efforts()),
        'dof_position_targets': _snapshot(prim.get_dof_position_targets()),
        'dof_velocity_targets': _snapshot(prim.get_dof_velocity_targets()),
        'link_masses': _snapshot(prim.get_link_masses()),
        'link_com_positions': _snapshot(com_positions),
        'link_com_orientations': _snapshot(com_orientations),
        'link_inertias': _snapshot(prim.get_link_inertias()),
        'link_enabled_gravities': _snapshot(prim.get_link_enabled_gravities()),
    }


def set_articulation_status(articulation: IArticulation, status: dict):
    if not status:
        return
    prim = articulation.unwrap()
    prim.set_dof_limits(status['dof_lower_limits'], status['dof_upper_limits'])
    prim.set_dof_gains(status['dof_stiffnesses'], status['dof_dampings'])
    prim.set_dof_max_efforts(status['dof_max_efforts'])
    prim.set_dof_friction_properties(
        status['dof_static_frictions'], status['dof_dynamic_frictions'], status['dof_viscous_frictions']
    )
    prim.set_dof_max_velocities(status['dof_max_velocities'])
    prim.set_dof_armatures(status['dof_armatures'])
    prim.set_world_poses(status['root_positions'], status['root_orientations'])
    prim.set_velocities(status['root_linear_velocities'], status['root_angular_velocities'])
    prim.set_dof_positions(status['dof_positions'])
    prim.set_dof_velocities(status['dof_velocities'])
    prim.set_dof_efforts(status['dof_efforts'])
    prim.set_dof_position_targets(status['dof_position_targets'])
    prim.set_dof_velocity_targets(status['dof_velocity_targets'])
    prim.set_link_masses(status['link_masses'])
    prim.set_link_coms(status['link_com_positions'], status['link_com_orientations'])
    prim.set_link_inertias(status['link_inertias'])
    prim.set_link_enabled_gravities(status['link_enabled_gravities'])
