"""Command-line plumbing shared by scripts/serve_hera_env.py and scripts/run_vla_policy.py.

`add_env_arguments(parser)` adds the HeraEnv flags; `env_config_kwargs(args)` turns them into
`vla.env.HeraEnvConfig` keyword arguments (a flag left unset is left out, so the config default, or a
mapping's env block, applies); `make_env(kwargs)` imports `vla.env` lazily (Isaac Sim boots on the
env's first ``reset``, never at import) and builds the env. Keyword arguments the config does not
declare are reported and dropped (a renamed field shows up as a warning, not a crash);
``--env-option KEY=VALUE`` reaches any other config field (VALUE parsed as JSON when possible).

``--plugin MODULE`` (repeatable; a dotted module or a .py file) is imported before the env is built:
it can register an episode (``evaluation_benchmarks.scenario.episode_registry.EPISODES[name] = 'pkg.module'``, a module
with ``build_case(**kwargs)``) and an action adapter (``vla.adapters.register_adapter(name, cls)``).
The episode names in the help come from ``scenario.episode_registry.EPISODES``.

Nothing here imports Isaac or gymnasium.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import logging
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

ACTION_MODES = ('joint', 'joint_delta', 'ee_delta')
DEFAULT_EPISODE = 'E08_thick_book@kujiale_0075'   # HeraEnvConfig.episode's default
REWARDS = ('none', 'task_progress')
DEFAULT_CAMERAS = ('head_rgbd', 'gripper_rgbd')


def parse_image_size(text: Optional[str]) -> Optional[Tuple[int, int]]:
    """'224x224' / '224,224' / '224' -> (H, W); '' / 'none' / None -> None."""
    if text is None or str(text).strip().lower() in ('', 'none', 'native'):
        return None
    parts = [p for p in str(text).lower().replace(',', 'x').split('x') if p]
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f'image size must be HxW, got {text!r}')
    height, width = (int(p) for p in parts)
    if height <= 0 or width <= 0:
        raise argparse.ArgumentTypeError(f'image size must be positive, got {text!r}')
    return height, width


def registered_episodes() -> Tuple[str, ...]:
    """The episode names of ``evaluation_benchmarks.scenario.episode_registry.EPISODES`` (a light, simulator-free import)."""
    try:
        from ..scenario.episode_registry import EPISODES
    except ImportError:  # pragma: no cover
        return ()
    return tuple(sorted(EPISODES))


def __getattr__(name):  # `cli.EPISODES`: the live registry (plugins may add episodes after import)
    if name == 'EPISODES':
        return registered_episodes()
    raise AttributeError(name)


def load_plugins(names: Optional[Sequence[str]]) -> List[str]:
    """Import each plugin (a dotted module name or a path to a .py file); returns the module names."""
    import importlib
    import importlib.util
    from pathlib import Path

    loaded = []
    for name in names or ():
        name = str(name)
        if name.endswith('.py') or '/' in name:
            path = Path(name).expanduser().resolve()
            spec = importlib.util.spec_from_file_location(f'hera_plugin_{path.stem}', path)
            if spec is None or spec.loader is None:
                raise ImportError(f'cannot load plugin {name!r}')
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            loaded.append(spec.name)
        else:
            importlib.import_module(name)
            loaded.append(name)
        logger.info('loaded plugin %s', name)
    return loaded


def parse_rotations(text: Optional[str]):
    """'90' (every camera) or 'head_rgbd=90,nav_rgb=180' -> 90 / {'head_rgbd': 90, ...}; None -> None."""
    if text is None or str(text).strip() == '':
        return None
    items = [p.strip() for p in str(text).split(',') if p.strip()]
    if len(items) == 1 and '=' not in items[0]:
        return int(items[0])
    out = {}
    for item in items:
        cam, sep, value = item.partition('=')
        if not sep:
            raise argparse.ArgumentTypeError(f'expected CAMERA=DEGREES, got {item!r}')
        out[cam.strip()] = int(value)
    return out


def parse_list(text: Optional[str]) -> Optional[Tuple[str, ...]]:
    if text is None:
        return None
    return tuple(p.strip() for p in str(text).split(',') if p.strip())


def parse_key_values(items: Optional[Sequence[str]]) -> Dict[str, Any]:
    """['a=1', 'b=[1,2]', 'c=text'] -> {'a': 1, 'b': [1, 2], 'c': 'text'} (JSON values when they parse)."""
    out: Dict[str, Any] = {}
    for item in items or ():
        key, sep, value = str(item).partition('=')
        if not sep or not key.strip():
            raise argparse.ArgumentTypeError(f'expected KEY=VALUE, got {item!r}')
        try:
            out[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            out[key.strip()] = value
    return out


def add_env_arguments(parser: argparse.ArgumentParser, *, action_mode_default: Optional[str] = None,
                      cameras_default: Optional[str] = ','.join(DEFAULT_CAMERAS),
                      action_mode_help: str = "joint | joint_delta | ee_delta (default: the env's, joint)",
                      cameras_help: Optional[str] = None) -> argparse.ArgumentParser:
    group = parser.add_argument_group('HERA env (vla.env.HeraEnvConfig)')
    group.add_argument('--plugin', action='append', default=[], metavar='MODULE',
                       help='import a module / .py file first (registers episodes or action adapters; repeatable)')
    group.add_argument('--episode', default=None,
                       help=f'registered episode (default: {DEFAULT_EPISODE}; now: {", ".join(registered_episodes())})')
    group.add_argument('--profile', default=None,
                       help="arrival profile when supported by the episode (never sent to the client)")
    group.add_argument('--headless', action=argparse.BooleanOptionalAction, default=None,
                       help='run Isaac Sim without a window (default: yes)')
    group.add_argument('--control-hz', type=float, default=None, help='policy steps per simulated second (default 10)')
    group.add_argument('--physics-hz', type=float, default=None, help="physics rate (default: the env's, 120)")
    group.add_argument('--action-mode', choices=ACTION_MODES, default=action_mode_default,
                       help=action_mode_help)
    from ..manipulation.hand_profile_evidence import HAND_PROFILES
    group.add_argument('--hand-profile',choices=HAND_PROFILES,default=None,help='RFranka physical finger coupling version')
    from ..robots.head_optics import HEAD_OPTICS
    group.add_argument('--head-optics',choices=HEAD_OPTICS,default=None,help='Existing head RGB-D sensor mount version')
    from .camera_capture_alignment import CAMERA_SYNC
    group.add_argument('--camera-sync',choices=CAMERA_SYNC,default=None,
                       help='Render synchronization; current_native_pinhole_v1 verifies both physical cameras on each returned step')
    group.add_argument('--cameras', default=cameras_default,
                       help=cameras_help or f'comma-separated cameras: head_rgbd, gripper_rgbd, nav_rgb (default: '
                                            f'{cameras_default})')
    group.add_argument('--image-size', default=None, help='resize camera images to HxW (default: native)')
    group.add_argument('--image-resize', choices=('pad', 'stretch'), default=None,
                       help='how --image-size resizes: pad (letterbox, aspect kept; default) or stretch')
    group.add_argument('--image-rotate', default=None, metavar='DEG|CAM=DEG,...',
                       help='rotate native frames counter-clockwise before resizing (0/90/180/270), e.g. head_rgbd=90')
    group.add_argument('--depth', dest='include_depth', action=argparse.BooleanOptionalAction, default=None,
                       help="include depth images (default: the env's)")
    group.add_argument('--lidar', dest='include_lidar', action=argparse.BooleanOptionalAction, default=None)
    group.add_argument('--imu', dest='include_imu', action=argparse.BooleanOptionalAction, default=None)
    group.add_argument('--proprio', dest='include_proprio', action=argparse.BooleanOptionalAction, default=None)
    group.add_argument('--max-episode-s', type=float, default=None, help='truncate an episode after this sim time')
    group.add_argument('--reward', choices=REWARDS, default=None, help='none | task_progress (evaluator-derived)')
    group.add_argument('--gripper-grasp', dest='gripper_grasp', action=argparse.BooleanOptionalAction, default=None,
                       help='closing the gripper across the threshold grasps, opening releases (default: off)')
    group.add_argument('--gripper-grasp-threshold', type=float, default=None,
                       help='gripper value (0 closed .. 1 open) of the grasp trigger (default 0.5)')
    group.add_argument('--run-name', default=None,
                       help='names the run: the episode runtime\'s outbox / summary / event-log files and the '
                            'default output folder')
    group.add_argument('--privileged-info', action='store_true',
                       help='put privileged state into info (debugging only; never for evaluation)')
    group.add_argument('--skill', default=None,
                       help="run a preset when supported by the episode (default: full episode)")
    group.add_argument('--social-mode', default=None, metavar='MODE',
                       help='social-action modes: command | gesture | either | knock=gesture,present=either,... '
                            "(default: the episode JSON's, command)")
    group.add_argument('--auto-ack', default=None, metavar='SECONDS|on|off',
                       help='acknowledge replies SECONDS after delivery (on = 10 s; off; default: the JSON\'s)')
    group.add_argument('--agent-profile', choices=('pure_vla', 'hierarchical', 'scripted'), default=None,
                       help='defaults for social_mode / gripper_grasp / auto_ack / instruction_kinds (explicit flags win)')
    from ..manipulation.manipulation_mode import MANIPULATION_MODES
    group.add_argument('--manipulation-mode', choices=MANIPULATION_MODES, default=None,
                       help='Assisted manipulation (magic grasp / place / deliver, one-action operate, follow handover)')
    group.add_argument('--env-option', action='append', default=[], metavar='KEY=VALUE',
                       help='any other HeraEnvConfig field (repeatable; VALUE parsed as JSON when possible)')
    return parser


def parse_auto_ack(text: Optional[str]):
    """'10' -> 10.0, 'on' / 'true' -> True, 'off' / 'false' / 'none' -> False, None -> None (the JSON's)."""
    if text is None:
        return None
    value = str(text).strip().lower()
    if value in ('on', 'true', 'yes'):
        return True
    if value in ('off', 'false', 'no', 'none'):
        return False
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f'--auto-ack takes SECONDS, on or off, got {text!r}') from None


def env_config_kwargs(args: argparse.Namespace, **overrides) -> Dict[str, Any]:
    """HeraEnvConfig keyword arguments from `add_env_arguments` flags (None = keep the config default)."""
    kwargs: Dict[str, Any] = {
        'episode': args.episode,
        'profile': args.profile,
        'headless': args.headless,
        'control_hz': args.control_hz,
        'physics_hz': args.physics_hz,'head_optics':getattr(args,'head_optics',None),'hand_profile':getattr(args,'hand_profile',None),
        'action_mode': args.action_mode,
        'cameras': parse_list(args.cameras),
        'camera_sync':getattr(args,'camera_sync',None),
        'image_size': parse_image_size(args.image_size),
        'image_resize': args.image_resize,
        'image_rotate': parse_rotations(getattr(args, 'image_rotate', None)),
        'gripper_grasp': getattr(args, 'gripper_grasp', None),
        'gripper_grasp_threshold': getattr(args, 'gripper_grasp_threshold', None),
        'run_name': args.run_name,
        'include_depth': args.include_depth,
        'include_lidar': args.include_lidar,
        'include_imu': args.include_imu,
        'include_proprio': args.include_proprio,
        'max_episode_s': args.max_episode_s,
        'reward': args.reward,
        'privileged_info': True if args.privileged_info else None,
        'skill': getattr(args, 'skill', None),
        'social_mode': getattr(args, 'social_mode', None),
        'auto_ack': parse_auto_ack(getattr(args, 'auto_ack', None)),
        'agent_profile': getattr(args, 'agent_profile', None),
        'manipulation_mode': getattr(args, 'manipulation_mode', None),
    }
    kwargs.update(overrides)
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    kwargs.update(parse_key_values(args.env_option))
    return kwargs


def config_fields(config_cls) -> Optional[List[str]]:
    """Declared fields of a (dataclass or plain) config class; None when they cannot be determined."""
    if dataclasses.is_dataclass(config_cls):
        return [f.name for f in dataclasses.fields(config_cls)]
    try:
        params = inspect.signature(config_cls).parameters
    except (TypeError, ValueError):
        return None
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return None
    return list(params)


def filter_config_kwargs(config_cls, kwargs: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """(accepted kwargs, dropped names) for `config_cls`."""
    fields = config_fields(config_cls)
    if fields is None:
        return dict(kwargs), []
    accepted = {k: v for k, v in kwargs.items() if k in fields}
    return accepted, sorted(set(kwargs) - set(accepted))


def apply_env_defaults(kwargs: Dict[str, Any], defaults: Mapping[str, Any], fields: Optional[Sequence[str]] = None,
                       source: str = 'the mapping') -> Tuple[Dict[str, Any], List[str]]:
    """`kwargs` plus every `defaults` entry that is a config field and not already set (explicit flags win);
    returns (kwargs, unknown keys). Lists become tuples for the tuple-typed fields (cameras, image_size)."""
    if fields is None:
        from evaluation_benchmarks.vla.env import HeraEnvConfig

        fields = HeraEnvConfig.field_names()
    out = dict(kwargs)
    unknown = []
    for key, value in (defaults or {}).items():
        if key not in fields:
            unknown.append(key)
            continue
        if key in out:
            continue
        if key in ('cameras', 'instruction_kinds', 'time_limit_reasons', 'demo_args') and isinstance(value, list):
            value = tuple(value)
        elif key == 'image_size' and isinstance(value, list):
            value = tuple(value)
        out[key] = value
    for key in unknown:
        logger.warning('%s: env setting %r is not a HeraEnvConfig field: ignored', source, key)
        print(f'[vla] warning: {source}: env setting {key!r} is not a HeraEnvConfig field; ignored',
              file=sys.stderr, flush=True)
    return out, unknown


def make_env(kwargs: Mapping[str, Any]):
    """`vla.env.HeraEnv(HeraEnvConfig(**kwargs))`, importing vla.env lazily; returns (env, config)."""
    from evaluation_benchmarks.vla.env import HeraEnv, HeraEnvConfig

    accepted, dropped = filter_config_kwargs(HeraEnvConfig, kwargs)
    for name in dropped:
        logger.warning('HeraEnvConfig has no field %r: ignored (value %r)', name, kwargs[name])
        print(f'[vla] warning: HeraEnvConfig has no field {name!r}; ignored', file=sys.stderr, flush=True)
    config = HeraEnvConfig(**accepted)
    return HeraEnv(config), config


# HeraEnvConfig fields a policy may know (sent to clients in the server metadata). Everything else stays
# server-side: notably `profile`, which encodes the future arrival order of the requests (MECH §1, §4),
# and the run / log file names derived from it.
PUBLIC_CONFIG_KEYS = ('hand_profile','head_optics','camera_sync','episode', 'embodiment', 'headless', 'physics_hz', 'control_hz', 'action_mode', 'cameras',
                      'image_size', 'image_resize', 'image_rotate', 'include_depth', 'include_lidar', 'include_imu',
                      'include_proprio', 'max_episode_s', 'reward', 'privileged_info', 'gripper_grasp',
                      'gripper_grasp_threshold', 'delta_reference', 'ee_forward', 'stop_chunk_on_done',
                      'time_limit_reasons', 'social_mode', 'auto_ack', 'agent_profile', 'manipulation_mode')
# not public: `skill` (a skill's name announces its twist, eval-modes review R4b; the policy sees its instruction)


def public_config(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """The policy-facing subset of a `config_summary` (`PUBLIC_CONFIG_KEYS`)."""
    return {k: summary[k] for k in PUBLIC_CONFIG_KEYS if k in summary}


def config_summary(config) -> Dict[str, Any]:
    """JSON-friendly view of a config object (for metadata / result files)."""
    if config is None:
        return {}
    if dataclasses.is_dataclass(config):
        out = {}
        for f in dataclasses.fields(config):
            value = getattr(config, f.name)
            simple = isinstance(value, (str, int, float, bool, type(None), list, tuple, dict))
            out[f.name] = value if simple else repr(value)
        return out
    if isinstance(config, Mapping):
        return dict(config)
    return {k: v for k, v in vars(config).items() if not k.startswith('_')} if hasattr(config, '__dict__') else {}
