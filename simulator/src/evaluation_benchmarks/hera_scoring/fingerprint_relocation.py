"""Verify execution-time runtime fingerprints captured under another asset root.

`runtime_fingerprint.comparison_identity` replaces an asset path string by the
asset's recorded content only when the string equals the asset's *local*
resolved path. Robot configuration keeps the absolute USD path it was launched
with, so a fingerprint captured with HERA_ASSET_ROOT at, e.g.,
/machine_a/assets fails its own identity check on a machine whose root is
/machine_b/assets, although every bound file is content-identical.

This module lives in hera_scoring, which the runtime source set excludes, so it
changes no reference's recorded or current runtime identity. The raw recorded
value is returned unchanged; only the identity check maps foreign absolute
asset paths onto their recorded `$HERA_ASSET_ROOT/...` bindings. Bytes are still
checked by `runtime_fingerprint.current_matches`; `current_matches` here also
maps Kit's built-in MDL files from the capturing interpreter's site-packages.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from .. import runtime_fingerprint as fp

PREFIX = '$HERA_ASSET_ROOT/'
GROUPS = ('robot_inputs', 'robot_config_assets', 'loaded_asset_layers', 'asset_values')
IDENTITY_MISMATCH = 'runtime physical comparison identity mismatch'


def relocated(value):
    """(copy of value with foreign asset-root paths made local, set of foreign roots)."""
    names = [name for group in GROUPS for name in value.get(group, {}) if name.startswith(PREFIX)]
    local = {name: str(fp.resolve(name)) for name in names}
    roots = set()

    def fix(item):
        if isinstance(item, dict):
            return {key: fix(sub) for key, sub in item.items()}
        if isinstance(item, list):
            return [fix(sub) for sub in item]
        if isinstance(item, str) and os.path.isabs(item) and item not in local.values():
            matches = [name for name in names if item.endswith('/' + name[len(PREFIX):])]
            if matches:
                name = max(matches, key=len)
                roots.add(item[:len(item) - len(name) + len(PREFIX) - 1])
                return local[name]
        return item

    out = copy.deepcopy(value)
    for key in ('physics_control', 'physics_scenes'):
        if key in value:
            out[key] = fix(value[key])
    return out, roots


def _site_packages():
    from importlib.util import find_spec

    spec = find_spec('isaacsim')
    locations = list(spec.submodule_search_locations or ()) if spec else []
    return Path(locations[0]).parent if locations else None


def local_inputs(value):
    """Copy of value whose foreign Kit/SDK file bindings name this interpreter's site-packages.

    Built-in MDL modules (OmniPBR, OmniGlass, ...) are bound by absolute path
    inside the capturing interpreter's site-packages. A name is rewritten only
    when it does not exist here and the same relative file does; its recorded
    sha256/bytes are kept, so current_matches still compares content.
    """
    site = _site_packages()
    out = copy.deepcopy(value)
    if site is None:
        return out
    for group in GROUPS:
        entries = {}
        for name, artifact in value.get(group, {}).items():
            if os.path.isabs(name) and '/site-packages/' in name and not os.path.exists(name):
                candidate = site / name.split('/site-packages/', 1)[1]
                if candidate.is_file():
                    name = str(candidate)
            entries[name] = artifact
        if group in value:
            out[group] = entries
    return out


def current_matches(value):
    """runtime_fingerprint.current_matches after mapping foreign site-packages bindings."""
    return fp.current_matches(local_inputs(value) if value else value)


def recorded(start):
    """Like runtime_fingerprint.recorded, accepting a content-identical asset-root relocation."""
    try:
        return fp.recorded(start)
    except ValueError as exc:
        if str(exc) != IDENTITY_MISMATCH:
            raise
    # recorded() verified the digest and version before the identity check failed.
    value = json.loads(start['runtime_fingerprint_json'])
    moved, roots = relocated(value)
    if len(roots) != 1 or fp.comparison_identity(moved) != value.get('comparison_identity_sha256'):
        raise ValueError(IDENTITY_MISMATCH)
    return value
