"""Current audit-time asset bindings; offline verification needs no USD runtime.

The capture helper walks authored USD composition using Sdf. Admission only reads
file bytes: changing a root layer, a composed layer, or robot collision inputs
invalidates the certificate. These are audit-time bindings, never retroactive
claims about unlogged historical execution-time resources.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path

from . import assets

ROOT = assets.REPO_ROOT


def resolve(path):
    path = str(path)
    prefix = '$HERA_ASSET_ROOT/'
    if path.startswith(prefix):
        return assets.HERA_ASSET_ROOT / path[len(prefix):]
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def display(path):
    path = Path(path).resolve()
    try:
        return '$HERA_ASSET_ROOT/' + str(path.relative_to(assets.HERA_ASSET_ROOT.resolve()))
    except ValueError:
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)


def robot_inputs():
    """Resolve robot geometry from the current config bytes, without runtime caches."""
    from ..robots import rfranka_paths
    import yaml

    robot = yaml.safe_load(Path(rfranka_paths.CONFIG_PATH).read_text())
    urdf, descriptor = rfranka_paths.ik_files(robot)
    return [rfranka_paths.usd(robot)], {
        'robot_config': rfranka_paths.CONFIG_PATH, 'arm_urdf': urdf,
        'collision_descriptor': descriptor,
        'kinematic_geometry_code': ROOT / 'src/evaluation_benchmarks/robots/franka_kinematics.py'}


def expected_inputs(cfg):
    roots = []
    for oid, placed in cfg.get('placements', {}).items():
        if str(oid).startswith('_'):
            continue
        if placed.get('asset'):
            roots.append(assets.object_dir(placed['asset']) / placed['file'] if placed.get('file')
                         else assets.object_usd(placed['asset']))
        elif placed.get('path'):
            roots.append(assets.hera_scene_dir(cfg['layout']) / placed['path'])
    robot_roots, files = robot_inputs()
    roots.extend(robot_roots)
    return roots, files


def capture_current_geometry(cfg):
    # Authoring/audit callers run from the repository and have Sdf available.
    # The offline verifier below never imports this tool or pxr.
    from scripts.export_gesture_fixtures import usd_dependency_fingerprint

    roots, files = expected_inputs(cfg)
    observed = {}
    for role, path in files.items():
        data = Path(path).read_bytes()
        observed[role] = {'path': display(path), 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    return {'schema_version': 1, 'audited_at': datetime.now(timezone.utc).isoformat(),
            'scope': 'Current audit-time object/robot USD and collision inputs; not historical execution-time hashes.',
            'usd_dependencies': usd_dependency_fingerprint(roots, root=ROOT), 'files': observed}


def current_geometry_matches(binding, cfg):
    """Require the same resolved roots and all captured bytes, without loading USD."""
    try:
        if not isinstance(binding, dict) or binding.get('schema_version') != 1 or not binding.get('audited_at'):
            return False
        roots, files = expected_inputs(cfg)
        graph = binding['usd_dependencies']; layers = graph['layers']
        if {resolve(path).resolve() for path in graph['roots']} != {Path(path).resolve() for path in roots}:
            return False
        if not layers or not set(graph['roots']) <= set(layers):
            return False
        for path, item in layers.items():
            data = resolve(path).read_bytes()
            if hashlib.sha256(data).hexdigest() != item['sha256'] or len(data) != item['bytes']:
                return False
            if not set(item['composition_dependencies']) <= set(layers):
                return False
        if set(binding['files']) != set(files):
            return False
        for role, expected in files.items():
            item = binding['files'][role]
            if resolve(item['path']).resolve() != Path(expected).resolve():
                return False
            data = Path(expected).read_bytes()
            if hashlib.sha256(data).hexdigest() != item['sha256'] or len(data) != item['bytes']:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
