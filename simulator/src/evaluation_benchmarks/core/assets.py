"""Where HERA's assets live. This is the one place asset paths are defined.

Binary assets (USD, meshes, textures, generated URDFs, character clips) live on the asset disk. Text
configs (episode JSON, robot YAML) stay in git. The layout under ``HERA_ASSET_ROOT`` defaults to
``data/assets`` at the top of the checkout.

    Objects/<object_id>/<object_id>.usd[a]         reusable object library (props, people, appliances)
    Robots/<name>/                                 robot assets (Robots/rfranka/)
    VLNVerse/VLNVerse_scenes/<scene_id>/           RAW VLNVerse scenes: read-only, never modified
    VLNVerse/HERA_scenes/<scene_id>/               HERA's modified scenes, "thin": only HERA's own files;
                                                   Meshes/ and Materials/ are referenced from the raw scene
    VLNVerse/scene_summary/<scene_id>/             {category,object,room}_dict.json (read-only, scene audits)
    VLNVerse/VLNVerse_annotations/*.json           read-only annotations (scene audits)

In the repository (``REPO_ROOT``):

    scenes/<scene_id>/episodes/                    episode JSON (``episode_dir``)
    robots/<name>/config/                          robot config YAML (``robot_config_dir``)

A HERA scene reads raw metadata (``occupancy.*``, ``rooms.json``, ``room_in_images.json``) from the
raw scene folder, unless it keeps its own modified copy (``scene_file``). A raw mesh that ever needs
editing is copied into the HERA scene first; the raw folder is never written.

Episode JSON (``<repo>/scenes/<scene_id>/episodes/<name>.json``): its relative ``scene``, ``base_scene``
and ``characters.<id>.asset`` keys resolve against ``hera_scene_dir(<scene_id>)``
(``episode_scene_dir``); ``script`` stays relative to the JSON's own folder. A HERA scene folder keeps
its manifests at fixed places (``scene_manifest_paths``: ``objects/characters/manifest.json``, whose
folder is also the clip root, ``objects/props_manifest.json``, ``objects/articulated_manifest.json``).

Records and reports name files with ``display_path`` (repository-relative, ``$HERA_ASSET_ROOT/...`` or
``$HERA_BACKUP_ROOT/...``, so they do not depend on the host); ``expand_path`` reads such a name back.

Environment overrides are read once at import. ``HERA_ASSET_ROOT`` selects the asset view and defaults
to the base release. ``HERA_BACKUP_ROOT`` selects the read-only backup folder (default ``data/backup``).
``HERA_PATCHES_DIR`` and ``HERA_ASSETS_DIR`` select the published patch store and base release
respectively, with ``HERA_PATCH_STORE`` and ``HERA_ASSET_BASE`` as fallbacks. Standard library only, so any
tool can import this module without pxr or Isaac. Print the layout check with
``PYTHONPATH=src python -m evaluation_benchmarks.core.assets``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ASSET_ROOT = REPO_ROOT.parent / 'data' / 'assets'
DEFAULT_BACKUP_ROOT = REPO_ROOT.parent / 'data' / 'backup'


def _env_path(*names: str, default: Path) -> Path:
    for name in names:
        value = os.environ.get(name, '').strip()
        if value:
            return Path(os.path.expanduser(value))
    return default


HERA_ASSET_ROOT = _env_path('HERA_ASSET_ROOT', 'HERA_ASSETS_DIR', 'HERA_ASSET_BASE', default=DEFAULT_ASSET_ROOT)
OBJECTS_ROOT = HERA_ASSET_ROOT / 'Objects'
ROBOTS_ROOT = HERA_ASSET_ROOT / 'Robots'
VLNVERSE_ROOT = HERA_ASSET_ROOT / 'VLNVerse'
RAW_SCENES_ROOT = VLNVERSE_ROOT / 'VLNVerse_scenes'
HERA_SCENES_ROOT = VLNVERSE_ROOT / 'HERA_scenes'
SCENE_SUMMARY_ROOT = VLNVERSE_ROOT / 'scene_summary'
ANNOTATIONS_ROOT = VLNVERSE_ROOT / 'VLNVerse_annotations'
BACKUP_ROOT = _env_path('HERA_BACKUP_ROOT', default=DEFAULT_BACKUP_ROOT)

# The asset store (cluster/assets.py): published patches over the base release. A GPU run's HERA_ASSET_ROOT is
# a read-only view of both; these two are the store and the base release themselves, for tools and tests.
PATCH_STORE = _env_path('HERA_PATCHES_DIR', 'HERA_PATCH_STORE', default=REPO_ROOT.parent / 'data' / 'asset-patches')
BASE_RELEASE = _env_path('HERA_ASSETS_DIR', 'HERA_ASSET_BASE', default=DEFAULT_ASSET_ROOT)

REPO_SCENES_ROOT = REPO_ROOT / 'scenes'
REPO_ROBOTS_ROOT = REPO_ROOT / 'robots'

# Roots HERA must never write into (raw data, read-only metadata, backups).
READ_ONLY_ROOTS = (RAW_SCENES_ROOT, SCENE_SUMMARY_ROOT, ANNOTATIONS_ROOT, BACKUP_ROOT)

# Representative scene and robot for the default layout check.
KNOWN_SCENES = ('kujiale_0058',)
KNOWN_ROBOTS = ('rfranka',)


def _name(kind: str, value: str) -> str:
    """A single path component: no separators, no '.', '..' or empty names (keeps ids inside their root)."""
    value = str(value)
    if not value or value in ('.', '..') or '/' in value or '\\' in value or '\0' in value:
        raise ValueError(f'invalid {kind}: {value!r} (expected a single folder name)')
    return value


def raw_scene_dir(scene_id: str) -> Path:
    """The untouched VLNVerse scene: ``VLNVerse/VLNVerse_scenes/<scene_id>`` (read-only)."""
    return RAW_SCENES_ROOT / _name('scene_id', scene_id)


def hera_scene_dir(scene_id: str) -> Path:
    """HERA's modified (thin) scene: ``VLNVerse/HERA_scenes/<scene_id>``."""
    return HERA_SCENES_ROOT / _name('scene_id', scene_id)


def episode_dir(scene_id: str) -> Path:
    """The scene's episode JSON folder, in git: ``<repo>/scenes/<scene_id>/episodes``."""
    return REPO_SCENES_ROOT / _name('scene_id', scene_id) / 'episodes'


def object_dir(object_id: str) -> Path:
    """A library object: ``Objects/<object_id>`` (holds ``<object_id>.usd`` or ``<object_id>.usda``)."""
    return OBJECTS_ROOT / _name('object_id', object_id)


def object_usd(object_id: str) -> Path:
    """The object's root layer, ``Objects/<id>/<id>.usda`` or ``<id>.usd`` (whichever exists; .usda first).

    Returns the ``.usda`` path when neither exists, so callers get a clear missing-file error."""
    folder = object_dir(object_id)
    for ext in ('.usda', '.usd'):
        candidate = folder / f'{object_id}{ext}'
        if candidate.is_file():
            return candidate
    return folder / f'{object_id}.usda'


def robot_dir(name: str) -> Path:
    """Robot assets on the asset disk: ``Robots/<name>``."""
    return ROBOTS_ROOT / _name('robot', name)


def robot_config_dir(name: str) -> Path:
    """Robot config, in git: ``<repo>/robots/<name>/config``."""
    return REPO_ROBOTS_ROOT / _name('robot', name) / 'config'


def scene_summary_dir(scene_id: str) -> Path:
    """VLNVerse scene summary: ``VLNVerse/scene_summary/<scene_id>`` (read-only)."""
    return SCENE_SUMMARY_ROOT / _name('scene_id', scene_id)


def scene_file(scene_id: str, name: str) -> Path:
    """A scene metadata file (``rooms.json``, ``occupancy.json`` ...): the HERA scene's own (modified) copy
    when it keeps one, else the raw scene's. ``name`` is relative to the scene folder (no '..')."""
    rel = Path(str(name))
    if rel.is_absolute() or not rel.parts or '..' in rel.parts:
        raise ValueError(f'invalid scene file name: {name!r} (expected a path inside the scene folder)')
    own = hera_scene_dir(scene_id) / rel
    return own if own.exists() else raw_scene_dir(scene_id) / rel


# The manifests of a HERA scene folder (relative to it): what the runtime and the case compiler read.
SCENE_MANIFESTS = {'characters': 'objects/characters/manifest.json',
                   'props': 'objects/props_manifest.json',
                   'articulated': 'objects/articulated_manifest.json'}


def scene_manifest_paths(scene_dir) -> Dict[str, Path]:
    """{'characters', 'props', 'articulated'}: the manifest files of the scene folder ``scene_dir`` (a
    ``hera_scene_dir``, or a test's stand-in). The characters manifest's folder is the clip root."""
    base = Path(scene_dir)
    return {key: base / rel for key, rel in SCENE_MANIFESTS.items()}


def episode_scene_id(episode_json) -> str:
    """The scene an episode JSON belongs to: the name of the folder holding its ``episodes/`` folder
    (``<repo>/scenes/<scene_id>/episodes/<name>.json``, or a copy laid out the same way)."""
    p = Path(os.path.abspath(os.path.expanduser(str(episode_json))))
    if p.parent.name != 'episodes':
        raise ValueError(f'{p}: an episode JSON lives in <scene_id>/episodes/ (it names its scene by that folder); '
                         'pass the scene folder explicitly for a JSON elsewhere')
    return _name('scene_id', p.parent.parent.name)


def episode_scene_dir(episode_json) -> Path:
    """The folder an episode JSON's relative ``scene``, ``base_scene`` and ``characters.<id>.asset`` keys
    resolve against: ``hera_scene_dir(episode_scene_id(episode_json))``. (``script`` is relative to the
    JSON's own folder.)"""
    return hera_scene_dir(episode_scene_id(episode_json))


def _abs_forms(path) -> List[Path]:
    p = os.path.expanduser(str(path))
    return list(dict.fromkeys((Path(os.path.abspath(p)), Path(os.path.realpath(p)))))


def _display_roots() -> List[tuple]:
    return [('', REPO_ROOT), ('$HERA_ASSET_ROOT/', HERA_ASSET_ROOT), ('$HERA_BACKUP_ROOT/', BACKUP_ROOT)]


def display_path(path) -> str:
    """``path`` for records and messages: repository-relative, ``$HERA_ASSET_ROOT/<rel>``,
    ``$HERA_BACKUP_ROOT/<rel>``, else absolute (posix separators). ``expand_path`` inverts it."""
    forms = _abs_forms(path)
    for prefix, root in _display_roots():
        for r in _abs_forms(root):
            for p in forms:
                if p == r or r in p.parents:
                    rel = p.relative_to(r).as_posix()
                    if prefix:
                        return prefix + rel if rel != '.' else prefix.rstrip('/')
                    return rel
    return forms[0].as_posix()


def expand_path(text) -> Path:
    """The file a ``display_path`` name stands for: ``$HERA_ASSET_ROOT/...`` / ``$HERA_BACKUP_ROOT/...``
    under the current roots, an absolute path as it is, anything else relative to the repository."""
    s = str(text)
    for prefix, root in _display_roots()[1:]:
        name = prefix.rstrip('/')
        if s == name:
            return Path(root)
        if s.startswith(prefix):
            return Path(root) / s[len(prefix):]
    p = Path(os.path.expanduser(s))
    return p if p.is_absolute() else REPO_ROOT / p


def is_read_only(path) -> bool:
    """True when ``path`` lies inside a root HERA must never write (raw scenes, summaries, annotations, backup)."""
    p = Path(os.path.abspath(os.path.expanduser(str(path))))
    for root in READ_ONLY_ROOTS:
        r = Path(os.path.abspath(str(root)))
        if p == r or r in p.parents:
            return True
    return False


def check_layout(scenes: Optional[Iterable[str]] = None, robots: Optional[Iterable[str]] = None,
                 objects: Iterable[str] = ()) -> Dict:
    """Report which expected folders exist.

    ``scenes`` / ``robots`` default to ``KNOWN_SCENES`` / ``KNOWN_ROBOTS``; ``objects`` lists library
    objects to look for (default none). Returns ``{'asset_root', 'repo_root', 'ok', 'entries', 'missing'}``
    where each entry is ``{'name', 'path', 'exists'}`` and ``ok`` means nothing is missing.
    """
    scenes = KNOWN_SCENES if scenes is None else tuple(scenes)
    robots = KNOWN_ROBOTS if robots is None else tuple(robots)
    expected: List[tuple] = [
        ('HERA_ASSET_ROOT', HERA_ASSET_ROOT), ('OBJECTS_ROOT', OBJECTS_ROOT), ('ROBOTS_ROOT', ROBOTS_ROOT),
        ('VLNVERSE_ROOT', VLNVERSE_ROOT), ('RAW_SCENES_ROOT', RAW_SCENES_ROOT),
        ('HERA_SCENES_ROOT', HERA_SCENES_ROOT), ('SCENE_SUMMARY_ROOT', SCENE_SUMMARY_ROOT),
        ('ANNOTATIONS_ROOT', ANNOTATIONS_ROOT), ('BACKUP_ROOT', BACKUP_ROOT),
    ]
    for sid in scenes:
        expected += [(f'raw_scene_dir({sid})', raw_scene_dir(sid)), (f'hera_scene_dir({sid})', hera_scene_dir(sid)),
                     (f'episode_dir({sid})', episode_dir(sid)), (f'scene_summary_dir({sid})', scene_summary_dir(sid))]
    for name in robots:
        expected += [(f'robot_dir({name})', robot_dir(name)), (f'robot_config_dir({name})', robot_config_dir(name))]
    for oid in objects:
        expected.append((f'object_dir({oid})', object_dir(oid)))
    entries = [{'name': n, 'path': str(p), 'exists': p.is_dir()} for n, p in expected]
    missing = [e['name'] for e in entries if not e['exists']]
    return {'asset_root': str(HERA_ASSET_ROOT), 'repo_root': str(REPO_ROOT), 'ok': not missing,
            'entries': entries, 'missing': missing}


if __name__ == '__main__':
    import json
    import sys

    report = check_layout(scenes=sys.argv[1:] or None)
    print(json.dumps(report, indent=1))
    sys.exit(0 if report['ok'] else 1)


def patch_file(folder: str, rel) -> Path:
    """A file of the git patch folder ``asset_patches/<folder>/``: the git copy if it is still there, else where its
    ``STORE.json`` says it went (a published patch in the asset store, or the base release). Generated USD, USDC and
    NPZ files left git for the store on 2026-11-03; scripts, manifests and receipts stayed."""
    import json
    rel = str(rel)
    package = REPO_ROOT / 'asset_patches' / _name('patch folder', folder)
    local = package / rel
    if local.exists():
        return local
    pointer = package / 'STORE.json'
    entry = json.loads(pointer.read_text())['files'].get(rel) if pointer.is_file() else None
    if entry is None:
        raise FileNotFoundError(f'{local} is neither in git nor listed in {pointer}')
    if entry.get('patch'):
        return PATCH_STORE / _name('patch id', entry['patch']) / 'files' / entry['path']
    return BASE_RELEASE / entry['base']


def patch_root(folder: str) -> Path:
    """The folder that holds ``asset_patches/<folder>/``'s asset files at their asset-relative paths (``Objects/...``):
    the git folder while they are still in git, else the published patch's ``files/`` (or the base release, for a
    patch the base already contains). Only for patches whose moved files all keep their paths in one place."""
    import json
    package = REPO_ROOT / 'asset_patches' / _name('patch folder', folder)
    pointer = package / 'STORE.json'
    if not pointer.is_file():
        return package
    files = json.loads(pointer.read_text())['files']
    roots = {(PATCH_STORE / e['patch'] / 'files') if e.get('patch') else BASE_RELEASE
             for rel, e in files.items() if (e.get('path') or e.get('base')) == rel}
    if len(roots) != 1 or len(files) != sum(1 for rel, e in files.items() if (e.get('path') or e.get('base')) == rel):
        raise ValueError(f'{folder}: its files moved to more than one place; use patch_file({folder!r}, <path>)')
    return roots.pop()


def patch_asset(folder, *parts) -> Path:
    """``Path(folder, *parts)`` for a patch folder given as a path (a script's ``--source``): the file itself if it
    exists, else, for a folder under ``asset_patches/``, where its ``STORE.json`` says it went (``patch_file``)."""
    folder = Path(folder)
    local = folder.joinpath(*map(str, parts))
    if local.exists():
        return local
    try:
        folder.resolve().relative_to((REPO_ROOT / 'asset_patches').resolve())
    except ValueError:
        return local
    return patch_file(folder.resolve().name, Path(*map(str, parts)).as_posix())
