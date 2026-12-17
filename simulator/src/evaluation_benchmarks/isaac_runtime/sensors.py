"""Robot sensor lifecycle and Replicator cameras. Isaac imports require a running app."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import TYPE_CHECKING

from .config import RobotCfg, SensorCfg
from .scene import IScene
from .utils import OrderedObservations, PoseMixin, register

if TYPE_CHECKING:
    from .robot import BaseRobot


class BaseSensor(OrderedObservations, ABC):
    sensors = {}

    @classmethod
    def register(cls, name: str):
        return register(cls.sensors, name)

    def __init__(self, config: SensorCfg, robot: BaseRobot, scene: IScene):
        super().__init__()
        if config.name is None:
            raise ValueError('must specify sensor name.')
        self.name = config.name
        self.config = config
        self._scene = scene
        self._robot = robot

    @abstractmethod
    def get_data(self) -> OrderedDict:
        """Read the current sensor observation."""

    def post_reset(self):
        pass

    def restore_sensor_info(self):
        pass

    def cleanup(self):
        pass


def create_sensors(robot_cfg: RobotCfg, robot: BaseRobot, scene: IScene) -> OrderedDict[str, BaseSensor]:
    return OrderedDict(
        (cfg.name, BaseSensor.sensors[cfg.type](cfg, robot=robot, scene=scene))
        for cfg in robot_cfg.sensors or ()
    )


class ICamera(PoseMixin):
    """Camera pose and optional streams from a single render product."""

    @classmethod
    def create(
        cls, simulator_type='isaac_sim', name='camera', prim_path=None, rgba=True,
        distance_to_image_plane=False, bounding_box_2d_tight=False, camera_params=False,
        resolution=None, position=None, translation=None, orientation=None,
    ) -> ICamera:
        if simulator_type != 'isaac_sim':
            raise ValueError(f'Invalid simulator_type: {simulator_type}')
        return IsaacsimCamera(
            name=name, prim_path=prim_path, rgba=rgba,
            distance_to_image_plane=distance_to_image_plane,
            bounding_box_2d_tight=bounding_box_2d_tight,
            camera_params=camera_params, resolution=resolution,
            position=position, translation=translation, orientation=orientation,
        )

    def get_rgba(self):
        if self.rgba:
            return self.rp_annotators['rgba'].get_data()

    def get_distance_to_image_plane(self):
        if self.distance_to_image_plane:
            return self.rp_annotators['distance_to_image_plane'].get_data()

    def get_bounding_box_2d_tight(self):
        if self.bounding_box_2d_tight:
            return self.rp_annotators['bounding_box_2d_tight'].get_data()

    def get_camera_params(self):
        if self.camera_params:
            return self.rp_annotators['camera_params'].get_data()

    def cleanup(self):
        if self.rp is not None:
            for annotator in self.rp_annotators.values():
                annotator.detach(self.rp)
            self.rp_annotators.clear()
            self.rp = None


class IsaacsimCamera(ICamera):
    def __init__(
        self, name='camera', prim_path=None, rgba=True, distance_to_image_plane=False,
        bounding_box_2d_tight=False, camera_params=False, resolution=None,
        position=None, translation=None, orientation=None,
    ):
        import omni.replicator.core as rep
        from isaacsim.core.experimental.prims import XformPrim

        self.name = name
        self.prim_path = prim_path
        self.rgba = rgba
        self.distance_to_image_plane = distance_to_image_plane
        self.bounding_box_2d_tight = bounding_box_2d_tight
        self.camera_params = camera_params
        self.rp_annotators = {}
        self.rp = rep.create.render_product(prim_path, resolution)
        # Normalize non-standard asset transform ops while preserving the current world pose.
        self.prim = XformPrim(prim_path, reset_xform_op_properties=True)
        super().__init__()
        if position is not None:
            self.set_world_pose(position, orientation)
        if translation is not None:
            self.set_local_pose(translation, orientation)
        self.init_rp_annotators()

    def init_rp_annotators(self):
        import omni.replicator.core as rep

        for key in ('rgba', 'distance_to_image_plane', 'bounding_box_2d_tight', 'camera_params'):
            if getattr(self, key):
                annotator = rep.AnnotatorRegistry.get_annotator('LdrColor' if key == 'rgba' else key)
                self.rp_annotators[key] = annotator
                annotator.attach(self.rp)

    def unwrap(self):
        return self.prim
