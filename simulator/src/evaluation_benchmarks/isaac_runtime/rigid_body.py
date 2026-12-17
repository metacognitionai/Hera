"""Single-prim adapters for Isaac Sim's batched Core Experimental API."""

import os

import numpy as np

from .utils import PoseMixin, as_batch, first


def _snapshot(array) -> np.ndarray:
    # A Warp array's NumPy view can alias memory owned by the old physics view.
    return np.array(array.numpy(), copy=True)


def _load_prim(prim_path, usd_path):
    import omni.usd
    from isaacsim.core.experimental.utils.stage import add_reference_to_stage

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if prim.IsValid():
        if usd_path is not None:
            raise ValueError(f"Prim {prim_path} already exists, 'usd_path' should be None.")
        return prim
    if usd_path is None:
        raise ValueError(f"Prim {prim_path} does not exist, 'usd_path' is required.")
    add_reference_to_stage(os.path.abspath(usd_path), prim_path)
    return stage.GetPrimAtPath(prim_path)


class _PhysicsPrim(PoseMixin):
    """Common operations on one rigid body or the root link of an articulation."""

    def get_linear_velocity(self) -> np.ndarray:
        return first(self.unwrap().get_velocities()[0])

    def set_linear_velocity(self, velocity):
        self.unwrap().set_velocities(linear_velocities=as_batch(velocity))

    def get_angular_velocity(self) -> np.ndarray:
        return first(self.unwrap().get_velocities()[1])

    def destroy(self):
        # SimulationManager retains bound callbacks. Detach the discarded prim so it
        # cannot reattach to a later physics view when the timeline starts again.
        self.unwrap()._deregister_callbacks()
        self.unwrap()._on_timeline_stop(None)

    def is_valid(self) -> bool:
        return self.unwrap().valid


class IRigidBody(_PhysicsPrim):
    """A free rigid body or a link controlled by its parent articulation."""

    @classmethod
    def create(
        cls, simulator_type='isaac_sim', prim_path=None, usd_path=None, name=None,
        position=None, translation=None, orientation=None, scale=None, visible=None,
        mass=None, linear_velocity=None, angular_velocity=None, owner_articulation=None,
    ) -> 'IRigidBody':
        if simulator_type != 'isaac_sim':
            raise ValueError(f'Invalid simulator_type: {simulator_type}')
        if prim_path is None:
            raise ValueError("'prim_path' is required.")
        if name is None:
            raise ValueError("'name' is required.")
        return IsaacsimRigidBody(
            prim_path=prim_path, name=name, usd_path=usd_path,
            position=position, translation=translation, orientation=orientation, scale=scale,
            visible=visible, mass=mass, linear_velocity=linear_velocity,
            angular_velocity=angular_velocity, owner_articulation=owner_articulation,
        )

    def set_linear_velocity(self, velocity):
        if self._is_link:
            raise TypeError('Cannot set linear velocity on a link')
        super().set_linear_velocity(velocity)

    def set_mass(self, mass: float):
        self.unwrap().set_masses(float(mass))

    def get_mass(self) -> float:
        return float(self.unwrap().get_masses().numpy().reshape(-1)[0])


class IsaacsimRigidBody(IRigidBody):
    def __init__(
        self, prim_path: str, name: str, usd_path=None, position=None, translation=None,
        orientation=None, scale=None, visible=None, mass=None, linear_velocity=None,
        angular_velocity=None, owner_articulation=None,
    ):
        from isaacsim.core.experimental.prims import RigidPrim

        self._is_link = owner_articulation is not None
        self.prim = _load_prim(prim_path, usd_path)
        self._rigid_prim = RigidPrim(
            prim_path,
            positions=as_batch(position),
            translations=as_batch(translation),
            orientations=as_batch(orientation),
            scales=as_batch(scale),
            masses=None if mass is None else float(mass),
        )
        if visible is not None:
            self._rigid_prim.set_visibilities([bool(visible)])
        if linear_velocity is not None or angular_velocity is not None:
            self._rigid_prim.set_default_state(
                linear_velocities=as_batch(linear_velocity),
                angular_velocities=as_batch(angular_velocity),
            )
        self.prim_path = prim_path
        self.name = name
        super().__init__()
        self.status = {}

    def unwrap(self):
        return self._rigid_prim

    def save_status(self):
        self.status = get_rigidbody_status(self)

    def restore_status(self):
        # The prim itself automatically reattaches to the new physics view.
        if self.status:
            set_rigidbody_status(self, self.status)
        else:
            self.save_status()

    def post_reset(self):
        return self._rigid_prim.reset_to_default_state()


def get_rigidbody_status(rigid_body: IRigidBody) -> dict:
    prim = rigid_body.unwrap()
    positions, orientations = prim.get_world_poses()
    linear, angular = prim.get_velocities()
    com_positions, com_orientations = prim.get_coms()
    return {
        'positions': _snapshot(positions),
        'orientations': _snapshot(orientations),
        'linear_velocities': _snapshot(linear),
        'angular_velocities': _snapshot(angular),
        'masses': _snapshot(prim.get_masses()),
        'com_positions': _snapshot(com_positions),
        'com_orientations': _snapshot(com_orientations),
        'inertias': _snapshot(prim.get_inertias()),
        'enabled_gravities': _snapshot(prim.get_enabled_gravities()),
        'enabled_rigid_bodies': _snapshot(prim.get_enabled_rigid_bodies()),
    }


def set_rigidbody_status(rigid_body: IRigidBody, status: dict):
    if not status:
        return
    prim = rigid_body.unwrap()
    prim.set_world_poses(status['positions'], status['orientations'])
    prim.set_velocities(status['linear_velocities'], status['angular_velocities'])
    prim.set_masses(status['masses'])
    prim.set_coms(status['com_positions'], status['com_orientations'])
    prim.set_inertias(status['inertias'])
    prim.set_enabled_gravities(status['enabled_gravities'])
    prim.set_enabled_rigid_bodies(status['enabled_rigid_bodies'])
