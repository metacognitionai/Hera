"""Validated settings for a HERA episode and its Isaac Sim adapters."""

from pydantic import BaseModel, ConfigDict, Field

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


class BaseCfg(BaseModel):
    def update(self, **kwargs):
        return self.model_copy(update=kwargs, deep=True)


class SensorCfg(BaseCfg):
    name: str
    prim_path: str | None = None
    type: str


class ControllerCfg(BaseCfg):
    model_config = ConfigDict(extra='allow')

    name: str
    type: str
    sub_controllers: list['ControllerCfg'] | None = None


class InverseKinematicsControllerCfg(ControllerCfg):
    type: str | None = 'InverseKinematicsController'
    robot_description_path: str
    robot_urdf_path: str
    end_effector_frame_name: str
    threshold: float
    reference: str | None = None
    max_iterations: int = Field(default=50, gt=0)
    restarts: int = Field(default=2, ge=0)
    use_default_seed: bool = True


class RobotCfg(BaseCfg):
    name: str
    type: str
    prim_path: str
    usd_path: str | None = None
    position: Vec3 | None = (0.0, 0.0, 0.0)
    orientation: Quat | None = None
    scale: Vec3 | None = None
    controllers: list[ControllerCfg] | None = None
    sensors: list[SensorCfg] | None = None


class TaskCfg(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: str | None = None
    scene_root_path: str | None = '/scene'
    robots_root_path: str | None = '/robots'
    scene_asset_path: str | None = None
    scene_scale: Vec3 | None = (1.0, 1.0, 1.0)
    scene_position: Vec3 | None = (0, 0, 0)
    scene_orientation: Quat | None = (1.0, 0, 0, 0)
    robots: list[RobotCfg] | None = Field(default_factory=list)


class SingleInferenceTaskCfg(TaskCfg):
    type: str | None = 'SingleInferenceTask'


class SimConfig(BaseModel):
    physics_dt: float | str | None = 1 / 60
    rendering_dt: float | str | None = 1 / 60
    rendering_interval: int | None = None
    use_fabric: bool | None = False
    headless: bool | None = True
    webrtc: bool | None = False
    native: bool | None = False  # Legacy spelling for WebRTC streaming.


class Config(BaseModel):
    simulator: SimConfig | None = Field(default_factory=SimConfig)
    env_num: int | None = 1
    env_offset_size: float | None = 5.0
    metrics_save_path: str | None = 'console'
    task_configs: list[TaskCfg]
