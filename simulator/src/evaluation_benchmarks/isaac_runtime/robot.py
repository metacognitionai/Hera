"""Robot construction, controller dispatch and link handles for a single world."""

from __future__ import annotations

import weakref
from abc import ABC, abstractmethod
from collections import OrderedDict

from .articulation import ArticulationAction, ArticulationSubset, IArticulation
from .config import ControllerCfg, RobotCfg, TaskCfg
from .rigid_body import IRigidBody
from .scene import IScene
from .sensors import create_sensors
from .utils import OrderedObservations, log, register, remove_suffix


class BaseController(OrderedObservations, ABC):
    controllers = {}

    @classmethod
    def register(cls, name: str):
        return register(cls.controllers, name)

    def __init__(self, config: ControllerCfg, robot: BaseRobot, scene: IScene):
        super().__init__()
        if config.name is None:
            raise ValueError('must specify controller name.')
        self.config = config
        self.robot_ref = weakref.ref(robot)
        self.scene = scene
        self.sub_controllers = None
        self._obs = {}

    @property
    def robot(self) -> BaseRobot:
        return self.robot_ref()

    @abstractmethod
    def action_to_control(self, action) -> ArticulationAction:
        """Convert one controller command to joint targets."""

    def get_obs(self) -> OrderedDict:
        return OrderedDict()

    def get_joint_subset(self) -> ArticulationSubset | None:
        if hasattr(self, 'joint_subset'):
            return self.joint_subset
        if self.sub_controllers:
            return self.sub_controllers[0].get_joint_subset()
        return None

    def cleanup(self):
        pass


def create_controllers(robot_cfg: RobotCfg, robot: BaseRobot, scene: IScene) -> OrderedDict[str, BaseController]:
    def build(config):
        controller = BaseController.controllers[config.type](config=config, robot=robot, scene=scene)
        if config.sub_controllers:
            controller.sub_controllers = [build(child) for child in config.sub_controllers]
        return controller

    return OrderedDict((cfg.name, build(cfg)) for cfg in robot_cfg.controllers or ())


class BaseRobot(OrderedObservations):
    """A robot owns one articulation, its link handles, controllers and sensors."""

    robots = {}

    @classmethod
    def register(cls, name: str):
        return register(cls.robots, name)

    def __init__(self, config: RobotCfg, scene: IScene):
        super().__init__()
        self.name = config.name
        self.config = config
        self.articulation: IArticulation | None = None
        self.controllers = {}
        self.sensors = {}
        self._scene = scene
        self._rigid_body_map: dict[str, IRigidBody] = {}

    def set_up_to_scene(self, scene: IScene):
        if self.articulation is None:
            raise RuntimeError('Robot must initialize its articulation before scene setup')
        self._scene = scene
        self.create_rigid_bodies()
        scene.add(self.articulation)
        for body in self.get_rigid_bodies():
            scene.add(body)
        self.controllers = create_controllers(self.config, self, scene)
        self.sensors = create_sensors(self.config, self, scene)

    def create_rigid_bodies(self):
        from pxr import Usd

        root = self.articulation.prim
        schemas = root.GetAppliedSchemas()
        if 'PhysicsArticulationRootAPI' in schemas and 'PhysicsRigidBodyAPI' in schemas:
            # The root link can have sibling links under the asset's parent prim.
            root = self._scene.stage.GetPrimAtPath(str(root.GetPath()).rsplit('/', 1)[0])
        for prim in Usd.PrimRange.AllPrims(root):
            if prim.GetAttribute('physics:rigidBodyEnabled'):
                path = str(prim.GetPath())
                self._rigid_body_map[path] = IRigidBody.create(prim_path=path, name=path)

    def clean_stale_rigid_bodies(self):
        for body in self.get_rigid_bodies():
            if self._scene.object_exists(body.name):
                self._scene.remove(body.name)
            body.destroy()
        self._rigid_body_map.clear()

    def save_robot_info(self):
        self.articulation.save_status()

    def restore_robot_info(self):
        # The articulation reattaches on physics-ready. Recreate link handles
        # and initialize sensor/drive state before restoring live joint targets.
        self.clean_stale_rigid_bodies()
        self.create_rigid_bodies()
        self.post_reset()
        self.articulation.restore_status()

    def post_reset(self):
        for sensor in self.sensors.values():
            sensor.post_reset()

    def cleanup(self):
        for controller in self.controllers.values():
            controller.cleanup()
        for sensor in self.sensors.values():
            sensor.cleanup()
        for body in self.get_rigid_bodies():
            try:
                if self._scene.object_exists(body.name):
                    self._scene.remove(body.name, registry_only=True)
            except RuntimeError as error:
                log.error(error)
            # A registry removal alone leaves the link subscribed to physics-ready.
            body.destroy()
        self._rigid_body_map.clear()
        self.articulation.destroy()

    def apply_action(self, action: dict):
        raise NotImplementedError

    def get_obs(self) -> OrderedDict:
        raise NotImplementedError

    def _get_controllers_and_sensors_obs(self) -> tuple[OrderedDict, OrderedDict]:
        controllers = OrderedDict((name, c.get_obs()) for name, c in self.controllers.items())
        sensors = OrderedDict((name, sensor.get_data()) for name, sensor in self.sensors.items())
        return controllers, sensors

    def get_robot_base(self) -> IRigidBody:
        raise NotImplementedError

    def get_robot_scale(self):
        raise NotImplementedError

    def get_robot_articulation(self) -> IArticulation:
        return self.articulation

    def get_controllers(self):
        return self.controllers

    def get_rigid_bodies(self):
        return self._rigid_body_map.values()


def init_robots(task_config: TaskCfg, scene: IScene) -> OrderedDict[str, BaseRobot]:
    robots = OrderedDict()
    for cfg in task_config.robots or ():
        if cfg.type not in BaseRobot.robots:
            raise KeyError(f'unknown robot type "{cfg.type}"')
        robot = BaseRobot.robots[cfg.type](cfg, scene)
        robots[remove_suffix(cfg.name)] = robot
        robot.set_up_to_scene(scene)
    return robots
