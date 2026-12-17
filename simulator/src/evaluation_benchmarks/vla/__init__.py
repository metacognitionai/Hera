"""HERA for VLA / learned-policy evaluation: episodes as gymnasium environments plus a policy bridge.

* `env` - `HeraEnv(HeraEnvConfig(...))` / `make_env(name, **config)`: any HERA `CaseDefinition` with an
  episode runtime as a `gymnasium.Env` (images, depth, proprioception, the instruction text, messages and
  action acknowledgements in; base + joint / joint-delta / end-effector-delta actions, a gripper and
  discrete social commands out; action chunks; in-place resets). `HeraEnv.spec()` describes both spaces
  as JSON.
* `adapters` - the `ActionAdapter` interface, `RidgebackFrankaActionAdapter` and the `COMMANDS` enum.
  Use `register_adapter` to add a robot.
* `spaces` - the JSON-able gymnasium spaces the environment uses; `imaging` - the shared resize (OpenPI's
  ``resize_with_pad``) / rotation helpers and their camera intrinsics.
* The websocket bridge, wire-compatible with OpenPI's ``openpi-client`` (msgpack + numpy):

  - `protocol` - the codec (`packb` / `unpackb`, OpenPI's bytes) and the env request / reply format;
  - `server` - `HeraEnvServer(env).serve(host, port)`: the MODEL process connects and drives the loop;
  - `client` - `HeraEnvClient(uri)`, the model side of that server; a standalone file (websockets +
    msgpack + numpy only) meant to be copied into the model's environment;
  - `policy_client` - `WebsocketPolicyClient(uri)` (HERA connects to an OpenPI-style policy server),
    `ObsActionMapping` (obs -> policy keys, action chunk -> HeraEnv actions) and `run_policy_episodes`;
  - `results` - the per-episode result writers (evaluator summary, outbox, steps, frames, video);
  - `cli` - the HeraEnv flags shared by scripts/serve_hera_env.py and scripts/run_vla_policy.py.

Imports are lazy: ``import evaluation_benchmarks.vla`` needs neither Isaac Sim nor gymnasium nor websockets.
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    'HeraEnv': 'env', 'HeraEnvConfig': 'env', 'make_env': 'env', 'IsaacBackend': 'env', 'timeline_reset': 'env',
    'EpisodeOverError': 'env',
    'ActionAdapter': 'adapters', 'RidgebackFrankaActionAdapter': 'adapters',
    'COMMANDS': 'adapters', 'COMMAND_IDS': 'adapters', 'register_adapter': 'adapters', 'make_adapter': 'adapters',
    # bridge
    'packb': 'protocol', 'unpackb': 'protocol', 'PROTOCOL': 'protocol', 'PROTOCOL_VERSION': 'protocol',
    'DEFAULT_ENV_PORT': 'protocol', 'DEFAULT_POLICY_PORT': 'protocol',
    'HeraEnvServer': 'server',
    'HeraEnvClient': 'client', 'HeraEnvError': 'client', 'HeraEnvConnectionError': 'client',
    'HeraEnvBusyError': 'client',
    'WebsocketPolicyClient': 'policy_client', 'ObsActionMapping': 'policy_client',
    'run_policy_episodes': 'policy_client', 'DEFAULT_MAPPING': 'policy_client', 'DEFAULT_MAPPING_PATH': 'policy_client',
    'MappingError': 'policy_client', 'PolicyServerError': 'policy_client', 'PolicyConnectionError': 'policy_client',
    'EpisodeRecorder': 'results', 'ServerEpisodeWriter': 'results',
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(importlib.import_module(f'{__name__}.{module}'), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(list(globals()) + list(_EXPORTS))
