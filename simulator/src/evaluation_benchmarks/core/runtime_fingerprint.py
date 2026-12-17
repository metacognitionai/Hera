"""Execution-time inputs for strict request-clock comparison; no Isaac imports.

Capture uses an already booted context's loaded USD layers. It never opens or
reloads a layer. File hashes stream in bounded chunks, with duplicate paths
read once per capture/check. Hashes are not reused across calls: filesystem
timestamps can remain unchanged after a same-size edit.
Anonymous/session layers are runtime-generated state, not independently loaded
assets: their generation is bound by source/config and effective physics fields.
"""
from functools import lru_cache
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import time

from .asset_provenance import display, resolve, robot_inputs
from .assets import REPO_ROOT as ROOT

VERSION = 'hera-runtime-fingerprint-1'
PACKAGES = ('isaacsim', 'isaacsim-kernel', 'isaacsim-core', 'isaacsim-simulation-app',
            'numpy', 'scipy', 'torch', 'usd-core')
CONTROL_ARGS = ('threshold', 'base_speed', 'turn_speed', 'arm_speed', 'arm_rotation_speed',
                'gripper_speed', 'object_ccd', 'stabilize_bodies')
ROBOT_FILE_KEYS = {'usd_path', 'robot_description_path', 'robot_urdf_path'}
RUN_METADATA_KEYS = {'run_name', 'run_id', 'output_dir', 'output_path', 'outbox_path',
                     'summary_path', 'case_log_path', 'log_file', 'log_path', 'recording_dir'}
POLICY_METADATA_KEYS = {'policy', 'policy_name', 'policy_id', 'action_mode', 'control_hz',
                        'inference_server', 'delta_reference', 'ee_forward', 'delta_goal_lead_steps',
                        'gripper_grasp', 'gripper_grasp_threshold'}


def builtin_mdl_paths():
    """Read Kit's declared MDL module roots only after simulator startup.

    omni.usd.config deliberately bypasses USD resolution for the exact module
    names in OMNI_USD_RESOLVER_MDL_BUILTIN_PATHS. These are real SDK files, not
    missing textures. Bind a unique file among the actual configured roots.
    """
    names = set(filter(None, os.environ.get('OMNI_USD_RESOLVER_MDL_BUILTIN_PATHS', '').split(',')))
    if not names:
        return {}, {}
    import carb.settings
    import carb.tokens
    settings, tokens = carb.settings.get_settings(), carb.tokens.get_tokens_interface()
    keys = ('/renderer/mdl/searchPaths/required', '/renderer/mdl/searchPaths/templates',
            '/renderer/mdl/searchPaths/custom', '/app/mdl/additionalSystemPaths', '/app/mdl/additionalUserPaths')
    configured = {key: _plain(settings.get(key)) for key in keys}
    roots = []
    for value in configured.values():
        for entry in value.split(';') if isinstance(value, str) else value or ():
            if entry:
                roots.append(Path(tokens.resolve(str(entry).strip())))
    for key in ('MDL_SYSTEM_PATH', 'MDL_USER_PATH'):
        value = os.environ.get(key)
        if value:
            configured[key] = value
            roots.extend(Path(entry) for entry in value.split(os.pathsep) if entry)
    return {name: sorted({str((root / name).resolve()) for root in roots if (root / name).is_file()})
            for name in names}, configured


def runtime_source_paths(root=ROOT):
    return sorted(p for p in (root / 'src/evaluation_benchmarks').rglob('*.py')
                  if 'hera_scoring' not in p.parts and '__pycache__' not in p.parts)


def _hash_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path):
    path = Path(path).resolve()
    stat = path.stat()
    signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    digest = _hash_file(path)
    after = path.stat()
    if signature != (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError(f'input changed while fingerprinting: {path}')
    return {'sha256': digest, 'bytes': stat.st_size}


def _records_for_call():
    # Shared textures may appear on many prims. Deduplicate within this one
    # operation, but always read their bytes again on the next capture/check.
    record = lru_cache(maxsize=None)(file_record)
    return lambda path: record(Path(path).resolve())


def software_versions():
    result = {'python': platform.python_version()}
    for name in PACKAGES:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def _plain(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, 'tolist'):
        return _plain(value.tolist())
    if isinstance(value, Path):
        return str(value)
    # USD vector/token values have stable text; object repr addresses do not.
    text = str(value)
    if ' object at 0x' in text:
        raise TypeError(f'no stable serialization for {type(value).__name__}')
    return text


def _robot_config(ctx):
    cfg = ctx.cfg
    if hasattr(cfg, 'model_dump'):
        value = cfg.model_dump(mode='json')
    elif hasattr(cfg, 'dict'):
        value = cfg.dict()
    elif isinstance(cfg, dict):
        value = cfg
    else:
        raise TypeError('robot config does not expose structured values')
    return _plain(value)


def _config_files(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ROBOT_FILE_KEYS and item:
                yield Path(item)
            else:
                yield from _config_files(item)
    elif isinstance(value, list):
        for item in value:
            yield from _config_files(item)


def comparison_identity(inputs):
    """Physical identity, separate from the manifest's run-specific locations.

    Preserve raw evidence and check it against disk. Only content-identical
    asset relocation and explicit output/policy metadata are normalization
    cases; different authored layer bytes are conservatively different.
    """
    assets = {}
    groups = ('robot_inputs', 'robot_config_assets', 'loaded_asset_layers', 'asset_values')
    for group in groups:
        for name, value in inputs.get(group, {}).items():
            content = {'sha256': value['sha256'], 'bytes': value['bytes']}
            assets[name] = assets[str(resolve(name))] = content
    robot = inputs.get('physics_control', {}).get('robot_config', {})
    root_path = robot.get('prim_path') if isinstance(robot, dict) else None
    if root_path:
        root_path = re.sub(r'/World/(?:envs/)?env_\d+(?=/|$)', '/World/$ENV', root_path)

    def normalized(value, path=()):
        if isinstance(value, dict):
            return {normalize_text(str(key)): normalized(item, path+(key,)) for key, item in value.items()
                    if key not in RUN_METADATA_KEYS
                    and not (path == ('robot_config',) and key in POLICY_METADATA_KEYS | {'name'})}
        if isinstance(value, list):
            return [normalized(item, path) for item in value]
        if isinstance(value, str):
            if value in assets:
                return {'asset_content': assets[value]}
            return normalize_text(value)
        return value

    def normalize_text(value):
        value = re.sub(r'/World/(?:envs/)?env_\d+(?=/|$)', '/World/$ENV', value)
        if root_path and value == root_path:
            return '$ROBOT'
        if root_path and value.startswith(root_path + '/'):
            return '$ROBOT' + value[len(root_path):]
        return value

    value = {'version': inputs['version'], 'identity_version': 1,
             'sources': inputs.get('sources'), 'software': inputs.get('software'),
             'physics_control': normalized(inputs.get('physics_control')),
             'physics_scenes': normalized(inputs.get('physics_scenes'))}
    for group in groups:
        value[group] = sorted((item['sha256'], item['bytes']) for item in inputs.get(group, {}).values())
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()



def _process_start_clock():
    """Conservative wall-clock bounds for Linux process start, without integer btime.

    /proc starttime is a CLOCK_BOOTTIME tick count. psutil's Linux create_time
    adds it to integer-second /proc/stat btime, losing the boot epoch fraction.
    Bracket the precise boottime/realtime mapping instead. The lower bound
    intentionally includes tick quantization: uncertain recent edits still fail.
    """
    fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    ticks = int(fields[19])  # field 22; fields begins with state (field 3)
    hz = int(os.sysconf('SC_CLK_TCK'))
    before = time.time_ns()
    boot = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    after = time.time_ns()
    if ticks < 0 or hz <= 0 or after < before:
        raise ValueError('invalid process-start clock sample')
    lower = before - boot + ticks * 1_000_000_000 // hz
    upper = after - boot + ((ticks + 1) * 1_000_000_000 + hz - 1) // hz
    if lower < 0 or lower > before:
        raise ValueError('process-start clock is outside the sampled interval')
    return {'method': 'linux-proc-startticks-bracketed-realtime-boottime/v1',
            'lower_epoch_ns': lower, 'upper_epoch_ns': upper,
            'uncertainty_ns': upper - lower, 'sample_interval_ns': after - before,
            'start_ticks': ticks, 'clock_ticks_per_second': hz}


def _newer_than_process(paths, clock):
    """Report exact offending paths rather than discard timestamp evidence."""
    newer = []
    for path in sorted(set(map(Path, paths))):
        mtime = path.stat().st_mtime_ns
        if mtime > clock['lower_epoch_ns']:
            newer.append({'path': display(path), 'mtime_ns': mtime})
    return newer


def capture(ctx, config):
    """Capture observed runtime inputs. Missing context is explicit, never a legacy upgrade."""
    errors, inputs = [], {'version': VERSION}
    if ctx is None or getattr(ctx, 'stage', None) is None:
        return encode({'version': VERSION, 'complete': False, 'errors': ['no live runtime context']})
    try:
        record = _records_for_call()
        paths = runtime_source_paths()
        inputs['sources'] = {display(p): record(p) for p in paths}
        # Files edited after this interpreter started may differ from modules
        # already imported in memory. Never label that mixed process exact.
        inputs['process_start_clock'] = clock = _process_start_clock()
        changed_sources = _newer_than_process(paths, clock)
        if changed_sources:
            inputs.setdefault('post_start_modifications', {})['sources'] = changed_sources
            errors.append('runtime sources changed after this interpreter started; start a fresh process')
        inputs['software'] = software_versions()
        if not inputs['software'].get('isaacsim'):
            errors.append('Isaac Sim package version unavailable')
        dt = float(ctx.dt)
        if not 0 < dt < 1:
            raise ValueError('invalid physics dt')
        inputs['physics_control'] = {
            'physics_dt_s': dt, 'embodiment': getattr(getattr(ctx, 'embodiment', None), 'name', None),
            'robot_config': _robot_config(ctx),
            'demo_control_limits': {key: _plain(getattr(ctx.args, key, None)) for key in CONTROL_ARGS},
            'grasp_options': _plain(config.get('grasp_options', {})),
            'carry_overrides': _plain(config.get('carry_overrides', {})),
            'object_ccd': _plain(getattr(ctx, 'ccd', None)),
            'body_damping': _plain(getattr(ctx, 'body_damping', None)),
        }
        _, robot_files = robot_inputs()
        inputs['robot_inputs'] = {display(path): record(path) for path in robot_files.values()}
        inputs['robot_config_assets'] = {display(path): record(path)
                                        for path in _config_files(inputs['physics_control']['robot_config'])}
        # GetUsedLayers reads the already composed stage; Reload/FindOrOpen here
        # would disturb a running simulation and is deliberately avoided.
        layers = {}
        for layer in ctx.stage.GetUsedLayers():
            if getattr(layer, 'anonymous', False):
                continue
            if getattr(layer, 'dirty', False):
                errors.append(f'loaded file layer has unsaved runtime edits: {layer.GetDisplayName()}')
            path = getattr(layer, 'realPath', '') or getattr(layer, 'resolvedPath', '')
            if not path:
                raise ValueError('loaded asset layer lacks a resolved filesystem path')
            layers[display(path)] = record(path)
        if not layers:
            errors.append('no loaded asset layers captured')
        inputs['loaded_asset_layers'] = dict(sorted(layers.items()))
        inputs['anonymous_layer_scope'] = 'Runtime-generated state is bound by source, robot/episode config and effective physics fields.'
        # Actual scene-level PhysX options can override software defaults.
        scenes, asset_values, non_file_metadata = {}, {}, []
        mdl_paths = None
        builtin_bindings = {}
        for prim in ctx.stage.Traverse():
            attributes = prim.GetAttributes()
            if prim.GetTypeName() == 'PhysicsScene':
                scenes[str(prim.GetPath())] = {a.GetName(): _plain(a.Get()) for a in attributes
                    if a.GetName().startswith(('physics:', 'physxScene:', 'physx:'))}
            # Texture/material dependencies are asset-valued attributes, not
            # composed USD layers. Ask the already loaded stage's resolver;
            # do not guess search paths or reopen layers during a simulation.
            for attr in attributes:
                kind = str(attr.GetTypeName())
                if kind not in ('asset', 'asset[]'):
                    continue
                value = attr.Get()
                for asset in (value or ()) if kind == 'asset[]' else (value,):
                    if asset is None or not getattr(asset, 'path', ''):
                        continue
                    if prim.GetTypeName() == 'Shader' and attr.GetName() == 'info:unreal:sourceAsset':
                        # Unreal renderer-context identifiers are /Engine or
                        # /Game package names, not Isaac's MDL file inputs.
                        # Their authored bytes remain bound by the USD layer.
                        non_file_metadata.append({'prim': str(prim.GetPath()), 'attribute': attr.GetName(),
                            'asset': asset.path, 'reason': 'Unreal renderer-context package identifier'})
                        continue
                    path = getattr(asset, 'resolvedPath', '')
                    if not path and Path(asset.path).is_absolute():
                        path = asset.path
                    if not path and prim.GetTypeName() == 'Shader' and attr.GetName() == 'info:mdl:sourceAsset':
                        if mdl_paths is None:
                            mdl_paths, inputs['mdl_search_configuration'] = builtin_mdl_paths()
                        candidates = mdl_paths.get(asset.path, [])
                        if len(candidates) == 1:
                            path = candidates[0]
                            builtin_bindings[asset.path] = display(path)
                        elif len(candidates) > 1:
                            errors.append(f'ambiguous MDL builtin module: {asset.path}')
                    if not path:
                        errors.append(f'unresolved asset dependency: {prim.GetPath()}.{attr.GetName()}')
                        continue
                    asset_values[display(path)] = record(path)
        inputs['asset_values'] = dict(sorted(asset_values.items()))
        inputs['non_file_metadata'] = non_file_metadata
        inputs['mdl_builtin_bindings'] = builtin_bindings
        inputs['physics_scenes'] = scenes
        if not scenes:
            errors.append('effective physics scene settings unavailable')
        bound_files = {name for group in ('robot_inputs', 'robot_config_assets', 'loaded_asset_layers', 'asset_values')
                       for name in inputs.get(group, {})}
        changed_dependencies = _newer_than_process((resolve(name) for name in bound_files), clock)
        if changed_dependencies:
            inputs.setdefault('post_start_modifications', {})['dependencies'] = changed_dependencies
            errors.append('runtime dependencies changed after this interpreter started; start a fresh process')
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError, ImportError, IndexError) as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
    inputs['complete'], inputs['errors'] = not errors, errors
    try:
        return encode(inputs)
    except (TypeError, ValueError) as exc:
        # Diagnostics must never prevent a model from starting its episode.
        return encode({'version': VERSION, 'complete': False,
                       'errors': [f'fingerprint serialization unavailable: {exc}']})


def encode(inputs):
    inputs = dict(inputs)
    if inputs.get('complete') is True:
        inputs['comparison_identity_sha256'] = comparison_identity(inputs)
    text = json.dumps(inputs, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return {'runtime_fingerprint_json': text,
            'runtime_fingerprint_sha256': hashlib.sha256(text.encode()).hexdigest()}


def recorded(start):
    text = (start or {}).get('runtime_fingerprint_json')
    if text is None:
        return None
    if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != start.get('runtime_fingerprint_sha256'):
        raise ValueError('runtime fingerprint digest mismatch')
    value = json.loads(text)
    if value.get('version') != VERSION:
        raise ValueError('unsupported runtime fingerprint version')
    if value.get('complete') is True and value.get('comparison_identity_sha256') != comparison_identity(value):
        raise ValueError('runtime physical comparison identity mismatch')
    return value


def current_matches(value):
    """Read-only offline check; no USD/Isaac imports and no retroactive stamp."""
    if not value or value.get('complete') is not True:
        return False, 'execution-time runtime fingerprint missing or incomplete'
    try:
        record = _records_for_call()
        expected = {display(p) for p in runtime_source_paths()}
        if set(value['sources']) != expected:
            return False, 'runtime source set changed'
        if value['software'] != software_versions():
            return False, 'runtime software versions changed'
        for group in ('sources', 'loaded_asset_layers', 'asset_values', 'robot_config_assets'):
            if group in ('sources', 'loaded_asset_layers') and not value[group]:
                return False, f'empty {group} binding'
            for name, artifact in value[group].items():
                if record(resolve(name)) != artifact:
                    return False, f'runtime input changed: {name}'
        _, expected_robot = robot_inputs()
        if set(value['robot_inputs']) != {display(p) for p in expected_robot.values()}:
            return False, 'robot input set changed'
        for name, artifact in value['robot_inputs'].items():
            if record(resolve(name)) != artifact:
                return False, f'robot input changed: {name}'
        return True, None
    except (OSError, ValueError, TypeError, KeyError):
        return False, 'captured runtime input unavailable'
