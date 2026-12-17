"""Single-environment task lifecycle and USD rigid-body discovery."""

from .config import TaskCfg
from .rigid_body import IRigidBody
from .robot import BaseRobot, init_robots
from .scene import IScene
from .utils import PoseMixin, log, register


class BaseTask:
    tasks = {}

    @classmethod
    def register(cls, name: str):
        return register(cls.tasks, name)

    def __init__(self, config: TaskCfg, scene: IScene):
        self.config = config
        self._scene = scene
        self.name = None
        self.env_id = 0
        self.env_offset = []
        self.root_path = None
        self.robots: dict[str, BaseRobot] = {}
        self.scene_rigid_bodies: dict[str, IRigidBody] = {}
        self.steps = 0
        self.work = True
        self.loaded = False

    def set_up_runtime(self, task_name, env_id, env_offset):
        self.name = task_name
        self.env_id = env_id
        self.env_offset = env_offset
        self.root_path = f'/World/env_{env_id}'
        PoseMixin.env_offset_map[str(env_id)] = env_offset

    def set_up_scene(self, scene: IScene):
        self._scene = scene
        if not self.loaded:
            self.load()

    def load(self):
        """Load the referenced scene before creating any robot prims."""
        if self.config.scene_asset_path is not None:
            from pxr import Usd, UsdPhysics

            self._scene.load(self.config, self.env_id, self.env_offset)
            for prim in Usd.PrimRange.AllPrims(self._scene.scene_prim):
                # Inactive overrides can retain the enabled flag without a PhysX actor.
                # Kinematic bodies with the API are still valid handles for HERA.
                if not (prim.IsActive() and prim.IsDefined() and prim.HasAPI(UsdPhysics.RigidBodyAPI)):
                    continue
                if not prim.GetAttribute('physics:rigidBodyEnabled').Get():
                    continue
                path = str(prim.GetPath())
                log.debug(f'[BaseTask.load] found rigid body at path: {path}')
                try:
                    self.scene_rigid_bodies[path] = IRigidBody.create(prim_path=path, name=path)
                except Exception as exc:
                    log.error(f'Fail to create IRigidBody at {path}: {exc}')

        self.robots = init_robots(self.config, self._scene)
        self.loaded = True

    def get_observations(self) -> dict:
        observations = {}
        if not self.work:
            return observations
        for name, robot in self.robots.items():
            try:
                obs = robot.get_obs()
                if obs:
                    observations[name] = obs
            except Exception as exc:
                log.error(f'{self.name}: {exc}')
                raise RuntimeError(f'Observation failed for robot {name!r} in task {self.name!r}') from exc
        return observations

    def pre_step(self, time_step_index: int, simulation_time: float):
        self.steps += 1

    def save_robot_info(self):
        for robot in self.robots.values():
            robot.save_robot_info()

    def save_info(self):
        self.save_robot_info()
        for name, body in self.scene_rigid_bodies.items():
            if self._scene.object_exists(name):
                body.save_status()
            else:
                log.error(f'[cache_info] {name} does not exist.')

    def restore_info(self):
        for name, body in self.scene_rigid_bodies.items():
            if body.status is not None and self._scene.object_exists(name):
                body.restore_status()
        for robot in self.robots.values():
            robot.restore_robot_info()

    def post_reset(self):
        self.steps = 0
        for robot in self.robots.values():
            robot.post_reset()

    def clear_rigid_bodies(self):
        for name in self.scene_rigid_bodies:
            if self._scene.object_exists(name):
                self._scene.remove(name)

    def cleanup(self):
        for robot in self.robots.values():
            name = robot.articulation.name
            robot.cleanup()
            self._scene.remove(name, registry_only=True)
        # Scene handles live outside the named robot registry. Detach their
        # callbacks before the next episode reuses these USD paths.
        for body in self.scene_rigid_bodies.values():
            body.destroy()
        self.scene_rigid_bodies.clear()

    def calculate_metrics(self) -> dict | None:
        return {}

    def is_done(self) -> bool:
        raise NotImplementedError


@BaseTask.register('SingleInferenceTask')
class SingleInferenceTask(BaseTask):
    """HERA controls termination and scoring outside the simulator."""

    def calculate_metrics(self):
        return None

    def is_done(self) -> bool:
        return False


def create_task(config: TaskCfg, scene: IScene) -> BaseTask:
    return BaseTask.tasks[config.type](config, scene)
