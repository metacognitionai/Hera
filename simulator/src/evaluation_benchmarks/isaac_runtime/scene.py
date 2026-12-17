"""USD scene loading and the named prim registry for Isaac Sim 6."""

import os
from abc import ABC, abstractmethod

from .config import TaskCfg
from .rigid_body import IRigidBody


class IScene(ABC):
    """Keep names for the experimental prim API, which attaches to physics automatically."""

    def __init__(self):
        self._registry = {}
        self.scene_prim = None

    @classmethod
    def create(cls, simulator_type: str = 'isaac_sim') -> 'IScene':
        if simulator_type != 'isaac_sim':
            raise ValueError(f'Invalid simulator_type: {simulator_type}')
        return IsaacsimScene()

    @property
    @abstractmethod
    def stage(self):
        """The simulator's current USD stage."""

    @abstractmethod
    def load(self, task_config: TaskCfg, env_id: int, env_offset: list[float]):
        """Reference the scene asset under the environment root."""

    def add(self, target):
        name = getattr(target, 'name', None)
        if name is None:
            raise TypeError(f'object type {type(target).__name__} has no `name` and cannot be added to the scene')
        if name in self._registry:
            raise ValueError(f'Cannot add the object {name} to the scene since its name is not unique')
        self._registry[name] = target

    def remove(self, target: str, registry_only: bool = False):
        if target not in self._registry:
            raise KeyError(f"Cannot remove object {target} since it doesn't exist in the scene registry")
        if not registry_only:
            self._delete_prims(self._registry[target])
        del self._registry[target]

    def object_exists(self, target: str) -> bool:
        return target in self._registry

    def get(self, target: str) -> IRigidBody:
        obj = self._registry[target]
        if isinstance(obj, IRigidBody):
            return obj
        path = self._prim_paths_of(obj)[0]
        return IRigidBody.create(prim_path=path, name=path)

    def unwrap(self):
        return self

    @staticmethod
    def _prim_paths_of(obj) -> list[str]:
        if hasattr(obj, 'prim_path'):
            return [obj.prim_path]
        if hasattr(obj, 'paths'):
            return list(obj.paths)
        if hasattr(obj, 'prim'):
            return [str(obj.prim.GetPath())]
        raise AttributeError(f'cannot determine the prim path of {type(obj).__name__}')

    @abstractmethod
    def _delete_prims(self, obj):
        """Delete owned prims from the stage."""


class IsaacsimScene(IScene):
    @property
    def stage(self):
        import omni.usd

        return omni.usd.get_context().get_stage()

    def load(self, task_config: TaskCfg, env_id: int, env_offset: list[float]):
        from isaacsim.core.experimental.prims import XformPrim
        from isaacsim.core.experimental.utils.stage import add_reference_to_stage

        source = os.path.abspath(task_config.scene_asset_path)
        if not source.endswith(('usd', 'usda', 'usdc')):
            raise RuntimeError('Env file path needs to end with .usd, .usda or .usdc .')
        if not os.path.exists(source):
            raise FileNotFoundError('File not found: ' + source)

        path = f'/World/env_{env_id}/scene'
        position = [env_offset[i] + value for i, value in enumerate(task_config.scene_position)]
        prim = add_reference_to_stage(source, path)
        XformPrim(path, translations=[position], scales=[list(task_config.scene_scale)],
                  reset_xform_op_properties=True)
        self.scene_prim = prim

    def _delete_prims(self, obj):
        """Only walk out of a reference through single-child parents, preserving siblings."""
        import omni.kit.app
        import omni.usd
        from omni.usd.commands import DeletePrimsCommand

        stage = self.stage
        paths = []
        for path in self._prim_paths_of(obj):
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                continue
            while str(prim.GetPath()) != '/' and omni.usd.check_ancestral(prim):
                parent = prim.GetParent()
                if len(parent.GetChildren()) > 1:
                    break
                prim = parent
            if prim.IsValid() and str(prim.GetPath()) != '/' and not omni.usd.check_ancestral(prim):
                paths.append(str(prim.GetPath()))
        if paths:
            DeletePrimsCommand(paths).do()
            omni.kit.app.get_app().update()
