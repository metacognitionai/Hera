"""Small shared adapters for single-prim Isaac Sim APIs and HERA observations."""

from collections import OrderedDict, deque
import logging
import os

import numpy as np

from ..core.assets import HERA_ASSET_ROOT

log = logging.getLogger(__package__)
log.setLevel(logging.ERROR)


class GlobalMacros:
    ASSET_PATH = str(HERA_ASSET_ROOT)


gm = GlobalMacros()


def has_display() -> bool:
    return bool(os.environ.get('DISPLAY'))


def remove_suffix(name: str) -> str:
    """Map an instance name back to its robot name."""
    base, _, suffix = name.rpartition('_')
    return base if base and suffix.isdigit() else name


def register(registry: dict, name: str):
    def decorator(cls):
        registry[name] = cls
        return cls

    return decorator


class OrderedObservations:
    """Keep the key order of the first observation on subsequent steps."""

    def __init__(self):
        self.obs_keys = []

    def _make_ordered(self, obs=None):
        if obs is None:
            return OrderedDict()
        if not self.obs_keys:
            self.obs_keys = list(obs)
        return OrderedDict((key, obs[key]) for key in self.obs_keys)


def as_batch(values, dtype=np.float32):
    """Isaac's experimental API expects one row per prim."""
    return None if values is None else np.asarray(values, dtype=dtype).reshape(1, -1)


def first(array) -> np.ndarray:
    return array.numpy()[0]


class PoseMixin:
    """Expose a single prim's position and scalar-first quaternion as NumPy vectors."""

    env_offset_map = {}

    def __init__(self):
        self.env_id = self.get_env_id()
        self.offset = self.get_offset()

    def unwrap(self):
        raise NotImplementedError

    def get_env_id(self) -> str:
        if not self.prim_path.startswith('/World/env_'):
            raise RuntimeError(f'cannot find env id in prim path of {self.name}')
        return self.prim_path.split('/')[2].removeprefix('env_')

    def get_offset(self) -> list[float]:
        if self.env_id not in self.env_offset_map:
            raise RuntimeError(f'{self.env_id} is not in env_offset_map')
        return list(self.env_offset_map[self.env_id])

    def get_world_pose(self):
        positions, orientations = self.unwrap().get_world_poses()
        return first(positions), first(orientations)

    def set_world_pose(self, position=None, orientation=None):
        self.unwrap().set_world_poses(as_batch(position), as_batch(orientation))

    def get_local_pose(self):
        translations, orientations = self.unwrap().get_local_poses()
        return first(translations), first(orientations)

    def set_local_pose(self, translation=None, orientation=None):
        self.unwrap().set_local_poses(as_batch(translation), as_batch(orientation))

    def get_pose(self):
        position, orientation = self.get_world_pose()
        # Subtract component-wise to preserve the simulator's NumPy scalar precision.
        return np.array([x - delta for x, delta in zip(position, self.offset)]), orientation

    def set_pose(self, position=None, orientation=None):
        self.set_world_pose(position, orientation)


def clear_stage_by_prim_path(prim_path: str | None = None):
    """Delete editable prims without adding an undo entry or touching Kit's render products."""
    import omni.usd
    from omni.usd.commands import DeletePrimsCommand

    stage = omni.usd.get_context().get_stage()
    root = stage.GetPseudoRoot() if prim_path in (None, '/') else stage.GetPrimAtPath(prim_path)
    if not root or not root.IsValid():
        return

    pending = deque([root])
    paths = []
    while pending:
        prim = pending.popleft()
        if not prim.IsValid():
            continue
        pending.extend(prim.GetChildren())
        path = str(prim.GetPath())
        if (path in ('/', '/World') or path.startswith('/Render') or prim.GetTypeName() == 'PhysicsScene'
                or prim.GetMetadata('no_delete') or prim.GetMetadata('hide_in_stage_window')
                or omni.usd.check_ancestral(prim)):
            continue
        paths.append(path)
    if paths:
        DeletePrimsCommand(paths).do()
