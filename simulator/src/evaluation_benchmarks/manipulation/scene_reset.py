"""Episode-start poses and velocities of the scene's registered rigid props."""
from dataclasses import dataclass

import numpy as np


def match_boot_physics_step(runner, manager, boot_step):
    """Align the restarted scene before applying start state, presets and policy settling."""
    if manager.get_physics_simulation_view() is None:
        manager.initialize_physics()
    current = int(manager.get_num_physics_steps())
    if current < boot_step:
        runner.warm_up(boot_step - current, render=False, physics=True)
    actual = int(manager.get_num_physics_steps())
    if actual != boot_step:
        raise RuntimeError(f'In-place reset reached physics step {actual}, expected boot step {boot_step}')


@dataclass(frozen=True)
class RigidStart:
    position: np.ndarray
    orientation: np.ndarray
    linear_velocity: np.ndarray | None
    angular_velocity: np.ndarray | None


def _vector(value, size):
    v=np.asarray(value, dtype=float)
    if v.shape!=(size,) or not np.isfinite(v).all():
        raise ValueError('Invalid native rigid-body state at episode start')
    return v.copy()


class RigidObjectStarts:
    def __init__(self, states):
        self.states=states

    @classmethod
    def capture(cls, stage, objects_root, handles):
        from pxr import Usd, UsdPhysics

        states={}
        prefix=objects_root.rstrip('/')+'/'
        # Appliances reset their joints and drives as a unit. PhysX rejects independent
        # pose and velocity writes to the button, door and other connected links.
        connected = set()
        root = stage.GetPrimAtPath(objects_root)
        if root:
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdPhysics.Joint):
                    joint = UsdPhysics.Joint(prim)
                    if joint.GetJointEnabledAttr().Get() is not False:
                        connected.update(str(p) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())
                                         for p in rel.GetForwardedTargets())
        for path,handle in handles.items():
            if not path.startswith(prefix) or path in connected:
                continue
            prim=stage.GetPrimAtPath(path)
            if not prim or not prim.IsActive():
                continue
            api=UsdPhysics.RigidBodyAPI(prim)
            if not api or api.GetRigidBodyEnabledAttr().Get() is False:
                continue
            pos,quat=handle.get_world_pose()
            quat=_vector(quat,4)
            if abs(np.linalg.norm(quat)-1.)>.001:
                raise ValueError(f'Invalid start orientation for {path}')
            dynamic=not api.GetKinematicEnabledAttr().Get()
            states[path]=RigidStart(_vector(pos,3),quat,
                _vector(handle.get_linear_velocity(),3) if dynamic else None,
                _vector(handle.get_angular_velocity(),3) if dynamic else None)
        return cls(states)

    def restore(self, handles):
        missing=self.states.keys()-handles.keys()
        if missing:
            raise RuntimeError(f'Cannot reset missing scene bodies: {sorted(missing)}')
        # All bodies are restored in the same physics interval. Event undo runs first so hidden
        # objects have their original presence, visibility and collision settings before settling.
        for path,state in self.states.items():
            handle=handles[path]
            handle.set_world_pose(state.position.copy(),state.orientation.copy())
            if state.linear_velocity is not None:
                handle.unwrap().set_velocities(linear_velocities=state.linear_velocity[None,:].copy(),
                                               angular_velocities=state.angular_velocity[None,:].copy())
        return len(self.states)
