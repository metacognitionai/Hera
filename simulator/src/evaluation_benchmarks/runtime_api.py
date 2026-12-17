"""The simulator's stable facade: the one module `hera_eval` imports from `evaluation_benchmarks`.

    from evaluation_benchmarks.runtime_api import EpisodeRuntimeFacade, SessionConfig

    config = SessionConfig.magic_defaults()                 # what a PlanningSession needs
    runtime = EpisodeRuntimeFacade.open_episode(episode_json, out_dir, run_name=run, config=config)
    obs, info = runtime.reset()                             # boots Isaac Sim on the first call
    ...
    runtime.close()

* `SessionConfig` - every setting a planning session gives the simulator, typed, in one frozen dataclass,
  instead of loose ``HERA_*`` environment variables. `SessionConfig.to_environment_settings` is exactly
  `hera_eval.interface.session.environment_settings()` for the magic defaults; `to_environ` is the ``HERA_*``
  dictionary the simulator internals still read, and `from_env` parses one back.
* `EpisodeRuntimeFacade` - a headless episode: `reset` / `step` / `close` / `world_snapshot`, plus its
  manipulation backend (`manipulation.backend.ManipulationBackend`). `open_episode` boots a `HeraEnv` with
  the config's overrides and its ``HERA_*`` variables, scoped to the episode (restored on `close`).
* The manipulation strategy layer, re-exported: `ManipulationBackend`, `BackendActionResult`, `BACKENDS`,
  `MagicManipulationBackend`.
* Lazy loaders for the simulator modules `hera_eval` reads directly (`operable_area`, `maps`, `hera_scoring`,
  `texture_localization`, `evidence`, `scene_lighting`): each imports its module on first call.

Importing this module needs neither Isaac Sim, ``omni.usd`` nor gymnasium: `HeraEnv` and everything Isaac
are imported inside `open_episode`. It also does not import `manipulation.operable_area`, which reads
``HERA_REACH_M`` once, when it is first imported: `open_episode` sets the variable before anything imports it
(and refuses to open an episode whose reach differs from an already-imported `operable_area`'s).
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterator, Mapping, MutableMapping, Optional, Sequence, Tuple

from .manipulation.backend import (
    BACKENDS, BackendActionResult, BackendRegistry, ManipulationBackend, ALL_MAGIC,
)
from .manipulation.magic_backend import MagicManipulationBackend

# ==================================================================================================
# session configuration
# ==================================================================================================

# Learned policies use the same assisted runtime with a different action interface.
MANIPULATION_MODES = (ALL_MAGIC,)
#: `vla.adapters.ACTION_MODES`
ACTION_MODES = ('joint', 'joint_delta', 'ee_delta')
PLACEMENT_MODES = ('magic_direct_state', 'strict')
#: ``end_mode``: the agent ends the episode (or its budget runs out), or the episode runtime's own end rules
END_MODES = ('agent_or_budget', 'runtime')
#: ``base_motion``: kinematic glide along the planned path, or the simulator's base controller
BASE_MOTIONS = ('path', 'controller')
#: `hera_eval.interface.session.REACH_M`
DEFAULT_REACH_M = 1.15
DEFAULT_CAMERAS = ('head_rgbd', 'gripper_rgbd')

#: The process variables a `SessionConfig` owns.
ENVIRON_KEYS = ('HERA_PLACEMENT_MODE', 'HERA_END_MODE', 'HERA_BLIND_ENTITIES', 'HERA_KNOWN_FIXTURES',
                'HERA_REACH_M', 'HERA_BASE_MOTION', 'HERA_ACCESS_PAST_OBJECTS', 'HERA_LOCAL_TEXTURES')


def _blind_from(environ: Mapping[str, str]) -> bool:
    """`hera_eval.interface.session._blind_from_environment`: blind unless explicitly switched off."""
    return environ.get('HERA_BLIND_ENTITIES', '1') not in ('0', 'false', 'False')


def _flag(value: bool) -> str:
    return '1' if value else '0'


@dataclass(frozen=True)
class SessionConfig:
    """Everything a planning session sets in the simulator (module docstring). Construct with the classmethods
    or directly; `validate` checks a configuration (`with_overrides` and `from_env` validate for you)."""

    manipulation_mode: str = ALL_MAGIC
    action_mode: str = 'joint'
    placement_mode: str = 'magic_direct_state'
    end_mode: str = 'agent_or_budget'
    blind_entities: bool = True
    known_fixtures: bool = False
    reach_m: float = DEFAULT_REACH_M
    base_motion: str = 'path'
    access_past_objects: bool = True
    local_textures: bool = True
    cameras: Tuple[str, ...] = DEFAULT_CAMERAS

    def __post_init__(self) -> None:
        if isinstance(self.cameras, (list, tuple)):
            object.__setattr__(self, 'cameras', tuple(self.cameras))

    # -- constructors ---------------------------------------------------------------------------
    @classmethod
    def magic_defaults(cls, blind: Optional[bool] = None) -> 'SessionConfig':
        """The planning session's settings (`hera_eval.interface.session.environment_settings`). `blind` None
        reads ``HERA_BLIND_ENTITIES`` as the session does; a sighted session knows the fixtures."""
        blind = _blind_from(os.environ) if blind is None else bool(blind)
        return cls(blind_entities=blind, known_fixtures=not blind)

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None, *,
                 base: Optional['SessionConfig'] = None) -> 'SessionConfig':
        """The configuration a ``HERA_*`` environment describes (default: `os.environ`), validated.

        Variables that are not set keep `base`'s values (default: `magic_defaults` for the environment's
        blindness), so ``from_env(config.to_environ(), base=config) == config``. Flags are read the way their
        readers read them: ``HERA_BLIND_ENTITIES`` as the session (on unless ``0`` / ``false``),
        ``HERA_KNOWN_FIXTURES`` and ``HERA_ACCESS_PAST_OBJECTS`` as the simulator (on only for ``1``),
        ``HERA_LOCAL_TEXTURES`` as the launcher (off for ``0`` / ``false`` / ``no``).
        """
        env = os.environ if environ is None else environ
        blind = _blind_from(env)
        if base is None:
            base = cls.magic_defaults(blind)
        changes: Dict[str, Any] = {}
        if 'HERA_BLIND_ENTITIES' in env:
            changes['blind_entities'] = blind
            if 'HERA_KNOWN_FIXTURES' not in env and base.known_fixtures == (not base.blind_entities):
                changes['known_fixtures'] = not blind      # the session couples them
        if 'HERA_KNOWN_FIXTURES' in env:
            changes['known_fixtures'] = env['HERA_KNOWN_FIXTURES'] == '1'
        if 'HERA_ACCESS_PAST_OBJECTS' in env:
            changes['access_past_objects'] = env['HERA_ACCESS_PAST_OBJECTS'] == '1'
        if 'HERA_LOCAL_TEXTURES' in env:
            changes['local_textures'] = env['HERA_LOCAL_TEXTURES'].lower() not in ('0', 'false', 'no')
        if 'HERA_PLACEMENT_MODE' in env:
            changes['placement_mode'] = env['HERA_PLACEMENT_MODE']
        if 'HERA_END_MODE' in env:
            changes['end_mode'] = env['HERA_END_MODE']
        if 'HERA_BASE_MOTION' in env:
            changes['base_motion'] = env['HERA_BASE_MOTION']
        if 'HERA_REACH_M' in env:
            try:
                changes['reach_m'] = float(env['HERA_REACH_M'])
            except ValueError:
                raise ValueError(f'HERA_REACH_M must be a number, got {env["HERA_REACH_M"]!r}') from None
        return base.with_overrides(**changes)

    def with_overrides(self, **changes: Any) -> 'SessionConfig':
        """A copy with `changes`, validated."""
        config = dataclasses.replace(self, **changes)
        config.validate()
        return config

    # -- views ----------------------------------------------------------------------------------
    @property
    def simulator_manipulation_mode(self) -> str:
        return self.manipulation_mode

    def to_env_config(self) -> Dict[str, Any]:
        """The `HeraEnvConfig` overrides (``environment_settings()['config']``)."""
        return {'manipulation_mode': self.simulator_manipulation_mode, 'action_mode': self.action_mode}

    def to_environ(self) -> Dict[str, str]:
        """The ``HERA_*`` variables the simulator internals read (``environment_settings()['environ']``).
        ``HERA_LOCAL_TEXTURES`` appears only when textures are not localized (unset means on)."""
        environ = {
            'HERA_PLACEMENT_MODE': self.placement_mode,
            'HERA_END_MODE': self.end_mode,
            'HERA_BLIND_ENTITIES': _flag(self.blind_entities),
            'HERA_KNOWN_FIXTURES': _flag(self.known_fixtures),
            'HERA_REACH_M': str(float(self.reach_m)),
            'HERA_BASE_MOTION': self.base_motion,
            'HERA_ACCESS_PAST_OBJECTS': _flag(self.access_past_objects),
        }
        if not self.local_textures:
            environ['HERA_LOCAL_TEXTURES'] = '0'
        return environ

    def to_environment_settings(self) -> Dict[str, Dict[str, Any]]:
        """``{'config': to_env_config(), 'environ': to_environ()}``: the shape (and, for `magic_defaults`, the
        exact value) of `hera_eval.interface.session.environment_settings()`."""
        return {'config': self.to_env_config(), 'environ': self.to_environ()}

    def validate(self) -> None:
        """Raise `ValueError` naming every problem of this configuration."""
        problems = []

        def choice(name: str, allowed: Sequence[str]) -> None:
            value = getattr(self, name)
            if value not in allowed:
                problems.append(f'{name} must be one of {tuple(allowed)}, got {value!r}')

        choice('manipulation_mode', MANIPULATION_MODES)
        choice('action_mode', ACTION_MODES)
        choice('placement_mode', PLACEMENT_MODES)
        choice('end_mode', END_MODES)
        choice('base_motion', BASE_MOTIONS)
        for name in ('blind_entities', 'known_fixtures', 'access_past_objects', 'local_textures'):
            if not isinstance(getattr(self, name), bool):
                problems.append(f'{name} must be a bool, got {getattr(self, name)!r}')
        reach = self.reach_m
        if not isinstance(reach, (int, float)) or isinstance(reach, bool) or not math.isfinite(reach) or reach <= 0:
            problems.append(f'reach_m must be a positive finite number, got {reach!r}')
        cameras = self.cameras
        if (not isinstance(cameras, tuple) or not cameras
                or not all(isinstance(c, str) and c.strip() for c in cameras)):
            problems.append(f'cameras must be a non-empty tuple of camera names, got {cameras!r}')
        elif len(set(cameras)) != len(cameras):
            problems.append(f'cameras must not repeat, got {cameras!r}')
        if problems:
            raise ValueError('invalid SessionConfig: ' + '; '.join(problems))


# ==================================================================================================
# scoped process environment
# ==================================================================================================

class EnvironScope:
    """Sets variables in a process environment and puts the previous values back on `restore`."""

    def __init__(self, overrides: Mapping[str, str], environ: Optional[MutableMapping[str, str]] = None) -> None:
        self.environ = os.environ if environ is None else environ
        self.overrides = dict(overrides)
        self._previous: Optional[Dict[str, Optional[str]]] = None

    @property
    def active(self) -> bool:
        return self._previous is not None

    def apply(self) -> 'EnvironScope':
        if self._previous is not None:
            raise RuntimeError('this environment scope is already applied')
        self._previous = {k: self.environ.get(k) for k in self.overrides}
        self.environ.update(self.overrides)
        return self

    def restore(self) -> None:
        if self._previous is None:
            return
        for key, value in self._previous.items():
            if value is None:
                self.environ.pop(key, None)
            else:
                self.environ[key] = value
        self._previous = None


@contextlib.contextmanager
def scoped_environ(overrides: Mapping[str, str],
                   environ: Optional[MutableMapping[str, str]] = None) -> Iterator[MutableMapping[str, str]]:
    """``with scoped_environ(config.to_environ()): ...``: the variables set inside, restored after."""
    scope = EnvironScope(overrides, environ).apply()
    try:
        yield scope.environ
    finally:
        scope.restore()


# ==================================================================================================
# the episode facade
# ==================================================================================================

OPERABLE_AREA_MODULE = 'evaluation_benchmarks.manipulation.operable_area'


def _check_frozen_reach(config: SessionConfig) -> None:
    """`operable_area` reads ``HERA_REACH_M`` on import; an earlier import with another reach would gate every
    skill with the wrong reach."""
    module = sys.modules.get(OPERABLE_AREA_MODULE)
    frozen = getattr(module, 'HORIZONTAL_M', None) if module is not None else None
    if frozen is not None and not math.isclose(float(frozen), float(config.reach_m), abs_tol=1e-9):
        raise RuntimeError(f'operable_area was imported with HERA_REACH_M={frozen} before this episode, which '
                           f'needs reach_m={config.reach_m}; open the episode before anything imports '
                           'evaluation_benchmarks.manipulation.operable_area')


def _episode_name(episode_json: Path) -> str:
    """``<episode>@<scene_id>``, as `hera_eval.episode.launch.episode` names a `HeraEnv` episode."""
    from .core import assets
    from .scenario.manager import load_episode_config

    return f'{load_episode_config(str(episode_json))["episode"]}@{assets.episode_scene_id(episode_json)}'


class EpisodeRuntimeFacade:
    """One headless episode over a `HeraEnv` (or anything with its ``reset`` / ``step`` / ``close``).

    `reset` and `step` return what the environment returns (gymnasium ``(obs, info)`` and
    ``(obs, reward, terminated, truncated, info)``); the facade keeps the last observation for
    `world_snapshot`. In all-magic mode it wraps the context's managers in a `MagicManipulationBackend` after
    the first reset unless a backend was given.
    """

    def __init__(self, env: Any, config: Optional[SessionConfig] = None, *,
                 backend: Optional[ManipulationBackend] = None, environ_scope: Optional[EnvironScope] = None,
                 registry: Optional[BackendRegistry] = None) -> None:
        config = SessionConfig.magic_defaults() if config is None else config
        config.validate()
        if backend is not None and not isinstance(backend, ManipulationBackend):
            raise TypeError(f'{type(backend).__name__} does not satisfy ManipulationBackend')
        self.env = env
        self.config = config
        self.backend: Optional[ManipulationBackend] = backend
        self.registry = BACKENDS if registry is None else registry
        self._scope = environ_scope
        self._last_obs: Optional[Mapping[str, Any]] = None
        self._done = False
        self.closed = False
        # set by `open_episode`
        self.episode_json: Optional[Path] = None
        self.out_dir: Optional[Path] = None
        self.episode_name: Optional[str] = None
        self.run_name: Optional[str] = None

    # -- opening an episode ---------------------------------------------------------------------
    @classmethod
    def open_episode(cls, episode_json: str | Path, out_dir: str | Path, *, run_name: str,
                     config: Optional[SessionConfig] = None, extra_demo_args: Sequence[str] = (),
                     backend: Optional[ManipulationBackend] = None, episode_name: Optional[str] = None,
                     env_factory: Optional[Callable[..., Any]] = None,
                     environ: Optional[MutableMapping[str, str]] = None) -> 'EpisodeRuntimeFacade':
        """A facade over a new, not yet reset `HeraEnv` for `episode_json`, writing to `out_dir`.

        The config's ``HERA_*`` variables are set in `environ` (default `os.environ`) before anything of the
        simulator is imported and restored on `close` (or if opening fails). The `HeraEnv` gets
        ``config.to_env_config()``, ``config.cameras``, ``run_name``, ``out_dir/events.jsonl`` as its log and
        `extra_demo_args`. `episode_name` (``<episode>@<scene_id>``) skips reading it from the JSON;
        `env_factory(**hera_env_config_kwargs)` replaces ``HeraEnv(HeraEnvConfig(...))`` (tests, wrappers). The
        launcher check of the calling script stays the caller's (`evidence.require_launcher`).
        """
        config = SessionConfig.magic_defaults() if config is None else config
        config.validate()
        if not isinstance(run_name, str) or not run_name:
            raise ValueError('run_name must be a non-empty string')
        scope = EnvironScope(config.to_environ(), environ).apply()
        try:
            _check_frozen_reach(config)
            episode_json = Path(episode_json).resolve()
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            name = episode_name if episode_name is not None else _episode_name(episode_json)
            kwargs = dict(episode=name, run_name=run_name, cameras=tuple(config.cameras),
                          log_file=str(out / 'events.jsonl'), demo_args=tuple(extra_demo_args),
                          **config.to_env_config())
            if env_factory is None:
                from .vla import HeraEnv, HeraEnvConfig

                env = HeraEnv(HeraEnvConfig(**kwargs))
            else:
                env = env_factory(**kwargs)
            facade = cls(env, config, backend=backend, environ_scope=scope)
        except BaseException:
            scope.restore()
            raise
        facade.episode_json = episode_json
        facade.out_dir = out
        facade.episode_name = name
        facade.run_name = run_name
        return facade

    # -- lifecycle ------------------------------------------------------------------------------
    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError('the episode runtime is closed')

    def reset(self, **kwargs: Any) -> Any:
        """``env.reset(**kwargs)`` (the first call boots the simulator), then bind the backend."""
        self._require_open()
        result = self.env.reset(**kwargs)
        obs = result[0] if isinstance(result, tuple) and result else result
        self._last_obs = obs if isinstance(obs, Mapping) else None
        self._done = False
        self._bind_backend()
        return result

    def step(self, action: Any, **kwargs: Any) -> Any:
        """``env.step(action, **kwargs)``."""
        self._require_open()
        result = self.env.step(action, **kwargs)
        if isinstance(result, tuple) and len(result) == 5:
            obs, _reward, terminated, truncated, _info = result
            self._done = bool(terminated) or bool(truncated)
        else:
            obs = result[0] if isinstance(result, tuple) and result else result
        if isinstance(obs, Mapping):
            self._last_obs = obs
        return result

    def close(self, exit_code: int = 0) -> None:
        """Close the environment (idempotent; Isaac Sim's fast shutdown may end the process here) and restore
        the process environment `open_episode` changed."""
        if self.closed:
            return
        self.closed = True
        try:
            close = getattr(self.env, 'close', None)
            if callable(close):
                close(int(exit_code))
        finally:
            if self._scope is not None:
                self._scope.restore()

    def __enter__(self) -> 'EpisodeRuntimeFacade':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(0 if exc_type is None else 1)

    # -- state ----------------------------------------------------------------------------------
    @property
    def ctx(self) -> Any:
        """The live `DemoContext` (None before the first reset / for an environment without one)."""
        return getattr(self.env, 'ctx', None)

    def _bind_backend(self) -> None:
        if self.backend is not None:
            return
        ctx = self.ctx
        mode = self.config.manipulation_mode
        if ctx is None or not self.registry.is_registered(mode):
            return
        self.backend = self.registry.create(mode, ctx=ctx)

    def world_snapshot(self) -> Dict[str, Any]:
        """A read-only copy of what the episode looks like now: ``sim_time`` (s), ``held_object``,
        ``manipulation_mode``, ``known_objects`` and ``done``. Read from the last observation, falling back to the
        environment / backend for what it lacks."""
        obs = self._last_obs or {}
        sim_time = obs.get('sim_time')
        if sim_time is None:
            sim_time = getattr(self.env, 'elapsed_s', None)
        state = self.backend.get_state() if self.backend is not None else None
        if 'held_object' in obs:
            held = obs['held_object']
        elif state is not None:
            held = state.get('held_object')
        else:
            held = getattr(getattr(self.ctx, 'grasp', None), 'held_object_id', None)
        mode = self.config.manipulation_mode if state is None else state.get('manipulation_mode',
                                                                              self.config.manipulation_mode)
        done = self._done or getattr(self.env, 'episode_over', None) is not None
        return {
            'sim_time': None if sim_time is None else float(sim_time),
            'held_object': None if held is None else str(held),
            'manipulation_mode': mode,
            'known_objects': copy.deepcopy(obs.get('known_objects', [])),
            'done': bool(done),
        }

    def __repr__(self) -> str:
        return (f'EpisodeRuntimeFacade(mode={self.config.manipulation_mode!r}, '
                f'backend={type(self.backend).__name__ if self.backend else None}, closed={self.closed})')


# ==================================================================================================
# lazy loaders: the simulator modules hera_eval reads directly
# ==================================================================================================

#: loader name -> module (imported on first use)
LAZY_MODULES: Dict[str, str] = {
    'operable_area': 'evaluation_benchmarks.manipulation.operable_area',
    'maps': 'evaluation_benchmarks.navigation_benchmark.maps',
    'hera_scoring': 'evaluation_benchmarks.hera_scoring',
    'texture_localization': 'evaluation_benchmarks.core.texture_localization',
    'evidence': 'evaluation_benchmarks.core.evidence',
    'scene_lighting': 'evaluation_benchmarks.core.scene_lighting',
}


def load(name: str) -> ModuleType:
    """The simulator module `LAZY_MODULES[name]`, imported now if it was not yet."""
    try:
        module = LAZY_MODULES[name]
    except KeyError:
        raise KeyError(f'no lazy simulator module {name!r}; one of {sorted(LAZY_MODULES)}') from None
    return importlib.import_module(module)


def operable_area() -> ModuleType:
    """`manipulation.operable_area` (reads ``HERA_REACH_M`` on first import: set the session's first)."""
    return load('operable_area')


def maps() -> ModuleType:
    """`navigation_benchmark.maps`."""
    return load('maps')


def hera_scoring() -> ModuleType:
    """`hera_scoring` (the official scorer package)."""
    return load('hera_scoring')


def texture_localization() -> ModuleType:
    """`texture_localization`."""
    return load('texture_localization')


def evidence() -> ModuleType:
    """`evidence` (launcher checks, audit reports)."""
    return load('evidence')


def scene_lighting() -> ModuleType:
    """`scene_lighting` (needs ``pxr`` when its functions run)."""
    return load('scene_lighting')


__all__ = [
    'ACTION_MODES', 'BACKENDS', 'BASE_MOTIONS', 'BackendActionResult', 'BackendRegistry', 'DEFAULT_CAMERAS',
    'DEFAULT_REACH_M', 'END_MODES', 'ENVIRON_KEYS', 'EnvironScope', 'EpisodeRuntimeFacade', 'LAZY_MODULES',
    'MANIPULATION_MODES', 'MagicManipulationBackend', 'ManipulationBackend', 'PLACEMENT_MODES',
    'ALL_MAGIC', 'SessionConfig',
    'evidence', 'hera_scoring', 'load', 'maps', 'operable_area', 'scene_lighting', 'scoped_environ',
    'texture_localization',
]
