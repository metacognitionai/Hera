"""Single-robot interface used by the episode driver and interactive demo."""

from collections import OrderedDict

from .config import Config
from .runner import SimulatorRunner
from .utils import remove_suffix


class Env:
    RESET_INFO_TASK_CONFIG = 'task_config'

    def __init__(self, config: Config):
        self._config = config
        self.env_num = config.env_num
        self._robot_name = None
        self._current_task_name = None
        self._runner = SimulatorRunner(config)

    @property
    def runner(self):
        return self._runner

    @property
    def simulation_app(self):
        return self.runner.simulation_app

    @property
    def active_task_configs(self):
        return self.runner.task_config_manager.get_active_task_configs()

    @property
    def is_render(self):
        return self.runner._render

    def get_dt(self):
        return self.runner.dt

    def reset(self, *, seed=None, options=None):
        observations, configs = self.runner.reset(None if self._current_task_name is None else [0])
        task = configs[0]
        self._current_task_name = self.runner.env_id_to_task_name_map.get(0)
        if task is None:
            return None, None
        self._robot_name = remove_suffix(task.robots[0].name) if task.robots else None
        obs = observations[0][self._robot_name] if self._robot_name else OrderedDict()
        return obs, {self.RESET_INFO_TASK_CONFIG: task}

    def warm_up(self, steps: int = 10, render: bool = True, physics: bool = True):
        self.runner.warm_up(steps, render, physics)

    def step(self, action):
        if self._current_task_name is None:
            return {}, 0.0, False, False, None
        observations, terminated, rewards = self.runner.step([{self._robot_name: action}])
        if not self.runner.last_step_advanced:
            return {}, 0.0, False, False, {'simulation_state': self.runner.simulation_state, 'physics_step': False}

        obs = observations[0][self._robot_name] if self._robot_name else {}
        return obs, 0.0 if rewards[0] == -1 else rewards[0], terminated[0], False, None

    def get_observations(self):
        if self._current_task_name is None or self._robot_name is None:
            return {}
        return self.runner.get_obs()[0][self._robot_name]

    def finished(self) -> bool:
        return not self.runner.current_tasks

    def close(self):
        self.runner.close()
