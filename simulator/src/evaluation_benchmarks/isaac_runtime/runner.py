"""Kit application, timeline and physics lifecycle for one HERA environment."""

from contextlib import contextmanager
from itertools import count
import json
from pathlib import Path

from .config import Config, TaskCfg
from .scene import IScene
from .task import BaseTask, create_task
from .utils import clear_stage_by_prim_path, log


class LocalTaskConfigManager:
    """Keep configs editable until reset, when the episode's stage paths become concrete."""

    _task_ids = count()

    def __init__(self, config: Config):
        if config.env_num != 1:
            raise ValueError('HERA requires exactly one environment')
        self.task_configs = config.task_configs
        if not self.task_configs:
            raise ValueError('At least one task config is required')
        types = [robot.type for robot in self.task_configs[0].robots or ()]
        if len(types) > 1:
            raise ValueError('Only one robot is supported')
        for task in self.task_configs[1:]:
            if [robot.type for robot in task.robots or ()] != types:
                raise ValueError('robot types must be identical across all episodes')
        self._episodes = iter(self.task_configs)
        self.active_task_configs: dict[int, TaskCfg] = {}

    def get_active_task_configs(self):
        return self.active_task_configs

    def get_next(self, env_id=None):
        self.active_task_configs.clear()
        episode = next(self._episodes, None)
        if episode is None:
            return '', env_id, None, None

        task = episode.model_copy(deep=True)
        for robot in task.robots or ():
            robot.name += '_0'
            robot.prim_path = '/World/env_0' + task.robots_root_path + robot.prim_path
        self.active_task_configs[0] = task
        return str(next(self._task_ids)), 0, [0.0, 0.0, 0], task


def _seconds(value: float | str) -> float:
    """Accept numeric seconds and ratios such as '1 / 120' without executing code."""
    if isinstance(value, str) and '/' in value:
        numerator, denominator = value.split('/')
        return float(numerator) / float(denominator)
    return float(value)


class SimulatorRunner:
    def __init__(self, config: Config, task_config_manager=None):
        self.config = config
        self.env_num = config.env_num
        self.task_config_manager = task_config_manager or LocalTaskConfigManager(config)
        self.setup_isaacsim()
        self.metrics_save_path = config.metrics_save_path
        if self.metrics_save_path not in (None, 'none', 'console'):
            Path(self.metrics_save_path).write_text('')
        self.create_world()
        self._scene = IScene.create()
        self._current_tasks: dict[str, BaseTask] = {}
        self.task_name_to_env_id_map = {}
        self.env_id_to_task_name_map = {}
        self.finished_tasks = set()
        self.before_physics_initialize = []
        interval = config.simulator.rendering_interval
        self.render_interval = 5 if interval is None else interval
        self.render_trigger = 0
        self._render = False
        self.last_step_advanced = False

    def setup_isaacsim(self):
        from isaacsim import SimulationApp

        sim = self.config.simulator
        self._simulation_app = SimulationApp(
            {'headless': sim.headless, 'anti_aliasing': 0, 'hide_ui': False, 'multi_gpu': False}
        )
        self._simulation_app._carb_settings.set('/physics/cooking/ujitsoCollisionCooking', False)
        self.setup_streaming(sim.native or sim.webrtc)

    def setup_streaming(self, webrtc: bool):
        if not webrtc:
            return
        from isaacsim.core.experimental.utils.app import enable_extension

        set_setting = self.simulation_app.set_setting
        set_setting('/app/window/drawMouse', True)
        set_setting('/app/livestream/allowResize', True)
        stream = '/exts/omni.kit.livestream.app/primaryStream'
        set_setting(f'{stream}/streamType', 'webrtc')
        set_setting(f'{stream}/signalPort', 49100)
        set_setting(f'{stream}/streamPort', 47998)
        set_setting(f'{stream}/allowDynamicResize', True)
        enable_extension('omni.kit.livestream.app')

    @property
    def simulation_app(self):
        return self._simulation_app

    @property
    def stage(self):
        import omni.usd

        return omni.usd.get_context().get_stage()

    @property
    def current_tasks(self) -> dict[str, BaseTask]:
        return self._current_tasks

    @property
    def simulation_state(self) -> str:
        if self._timeline.is_playing():
            return 'playing'
        return 'stopped' if self._timeline.is_stopped() else 'paused'

    def create_world(self):
        """Set up a meter-scale, Z-up CPU physics scene with the Isaac Sim 6 managers."""
        import carb
        import isaacsim.core.experimental.utils.stage as stage_utils
        import omni.kit.app
        import omni.timeline
        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import PhysxSchema, UsdPhysics

        sim = self.config.simulator
        self.dt = _seconds(sim.physics_dt)
        rendering_dt = _seconds(sim.rendering_dt)
        self._app = omni.kit.app.get_app()
        self._timeline = omni.timeline.get_timeline_interface()
        self._timeline.set_auto_update(True)
        self._simulation_manager = SimulationManager
        self._rendering_manager = RenderingManager

        stage_utils.set_stage_up_axis('Z')
        stage_utils.set_stage_units(meters_per_unit=1.0)
        path = '/physicsScene'
        stage = self.stage
        if not stage.GetPrimAtPath(path).IsValid():
            UsdPhysics.Scene.Define(stage, path)
        PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath(path))
        SimulationManager.set_default_physics_scene(path)
        SimulationManager.set_physics_dt(self.dt)
        SimulationManager.set_broadphase_type('MBP')
        SimulationManager.enable_gpu_dynamics(False)
        # Explicitly override Kit's persistent Fabric setting. Magic grasp needs USD sync.
        SimulationManager.enable_fabric(bool(sim.use_fabric))
        substeps = max(int(rendering_dt / self.dt), 1) if self.dt > 0 else 1
        min_rate = int(int(1.0 / self.dt) / substeps) if self.dt > 0 else 0
        carb.settings.get_settings().set_int('/persistent/simulation/minFrameRate', min_rate)
        RenderingManager.set_dt(rendering_dt)

    def get_current_time_step_index(self) -> int:
        return self._simulation_manager.get_num_physics_steps()

    def _play_timeline(self):
        self._timeline.play()
        self._timeline.commit()
        self._rendering_manager.render()  # Process Play without stepping physics.

    def _stop_timeline(self):
        self._timeline.stop()
        self._rendering_manager.render()

    def _reset_simulation(self):
        if not self._timeline.is_stopped():
            self._stop_timeline()
        self._play_timeline()
        if self._simulation_manager.get_physics_simulation_view() is None:
            self._simulation_manager.initialize_physics()

    def reset(self, env_ids: list[int] | None = None):
        """Start or replace the episode. Keep the runner's single-element list API."""
        old_name = self.env_id_to_task_name_map.get(0)
        if env_ids is not None and (env_ids != [0] or old_name is None):
            return [None] * len(env_ids), [None] * len(env_ids)
        if old_name is None:
            self._reset_simulation()
        else:
            self.clear_single_task(old_name)

        self._simulation_manager.invalidate_physics()
        name, env_id, offset, config = self.task_config_manager.get_next(None if old_name is None else 0)
        if config is not None:
            task = create_task(config, self._scene)
            task.set_up_runtime(name, env_id, offset)
            self._current_tasks[name] = task
            task.set_up_scene(self._scene)
            self.task_name_to_env_id_map[name] = env_id
            self.env_id_to_task_name_map[env_id] = name

        # Allow USD edits after loading assets but before PhysX parses them.
        for callback in self.before_physics_initialize:
            callback(self.stage)
        self._simulation_manager.initialize_physics()
        if config is not None:
            task.post_reset()
        return self.get_obs(), [config]

    def clear_single_task(self, task_name: str):
        if task_name not in self.current_tasks:
            return
        self.current_tasks[task_name].cleanup()
        del self.current_tasks[task_name]
        env_id = self.task_name_to_env_id_map.pop(task_name)
        self.env_id_to_task_name_map.pop(env_id)
        self.finished_tasks.discard(task_name)
        clear_stage_by_prim_path(f'/World/env_{env_id}')

    def world_clear(self):
        for task in self.current_tasks.values():
            task.cleanup()
        self._current_tasks.clear()
        self.task_name_to_env_id_map.clear()
        self.env_id_to_task_name_map.clear()
        self.task_config_manager.get_active_task_configs().clear()
        self.finished_tasks.clear()
        self._scene = IScene.create()
        clear_stage_by_prim_path()

    @contextmanager
    def physics_edit(self):
        """Capture drive gains, targets and velocities before a structural USD edit invalidates tensors."""
        for task in self.current_tasks.values():
            task.save_robot_info()
        try:
            yield
        finally:
            self._simulation_manager.invalidate_physics()
            self._simulation_manager.initialize_physics()
            for task in self.current_tasks.values():
                for robot in task.robots.values():
                    robot.restore_robot_info()

    def rebuild_physics_views(self):
        view = self._simulation_manager.get_physics_simulation_view()
        if view is None or not view.is_valid:
            raise RuntimeError(
                'the physics simulation view is already invalid. Wrap structural physics edits in '
                '`runner.physics_edit()` so the robot state is captured before the edit'
            )
        with self.physics_edit():
            pass

    def _step_simulation(self, render: bool):
        if render:
            self._app.update()
        elif self._timeline.is_playing():
            self._simulation_manager.step()

    def warm_up(self, steps: int = 10, render: bool = True, physics: bool = True):
        if not render and not physics:
            raise ValueError('both `render` and `physics` are set to False')
        if steps <= 0:
            raise ValueError('steps must be positive')
        for _ in range(steps):
            if physics:
                self._step_simulation(render=render)
            else:
                self._rendering_manager.render()

    def step(self, actions: list[dict] | None = None, render: bool = True):
        self.last_step_advanced = False
        if not self._timeline.is_playing():
            # Service Play/camera/UI events without reading stopped tensors.
            self._app.update()
            return [{}], [False], [-1]

        name = self.env_id_to_task_name_map.get(0)
        task = self.current_tasks.get(name)
        if actions and task is not None and name not in self.finished_tasks:
            for robot_name, action in actions[0].items():
                if robot_name in task.robots:
                    try:
                        task.robots[robot_name].apply_action(action)
                    except Exception:
                        log.error('Action failed for robot %r in task %r', robot_name, name)
                        raise

        self.render_trigger += 1
        self._render = render and self.render_trigger > self.render_interval
        if self.render_trigger > self.render_interval:
            self.render_trigger = 0
        self._step_simulation(render=self._render)

        # Stop inside Kit's update destroys tensor entities before observation collection.
        if not self._timeline.is_playing():
            return [{}], [False], [-1]
        self.last_step_advanced = True
        obs = self.get_obs()
        if task is not None and task.is_done() and name not in self.finished_tasks:
            self.finished_tasks.add(name)
            results = task.calculate_metrics()
            path = self.metrics_save_path
            if path == 'console':
                print(json.dumps(results, indent=4))
            elif path and path != 'none':
                with open(path, 'a') as output:
                    print(json.dumps(results), file=output)
        return obs, [task is None or name in self.finished_tasks], [-1]

    def get_obs(self) -> list[dict | None]:
        name = self.env_id_to_task_name_map.get(0)
        if name is None:
            return [None]
        obs = self.current_tasks[name].get_observations()
        for robot_obs in obs.values():
            robot_obs['render'] = self._render
        return [obs]

    def get_obj(self, name: str):
        return self._scene.get(name + '_0')

    def remove_collider(self, prim_path: str):
        from omni.physx.scripts import utils

        prim = self.stage.GetPrimAtPath(prim_path)
        if prim.IsValid():
            utils.removeCollider(prim)

    def add_collider(self, prim_path: str):
        from omni.physx.scripts import utils

        prim = self.stage.GetPrimAtPath(prim_path)
        if prim.IsValid():
            utils.setCollider(prim, approximationShape=None)

    def stop(self):
        self._stop_timeline()
        self.world_clear()

    def close(self):
        self.simulation_app.close()
