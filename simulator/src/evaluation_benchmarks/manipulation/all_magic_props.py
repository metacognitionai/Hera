"""All-magic mode: HERA's original rigid props in place of their later soft (deformable) conversions.

The original manipulation that ``manipulation_mode='all_magic'`` restores (`manipulation_mode`) holds an object on a
fixed joint and moves it by its rigid body; it had no soft objects. Its throw pillows and towel were rigid library
props: ``Objects/throw_pillow`` and ``throw_pillow_b`` (E03, M04, M07; batch-1 props, 0.30 kg, one convex hull) and
``Objects/towel_white`` (M15; batch-3 prop, 0.30 kg, one convex hull). The physical-fidelity work later replaced those
library roots in the base asset release by PhysX deformables (profiles ``hera_soft_pillows_v1`` and
``hera_soft_towel_v1``, `asset_patches/soft_pillows_v1` and `asset_patches/soft_towel_v1`): same ids, same visual
layers, only the root layer changed, and each soft root records the root it was converted from
(``customLayerData.source_root_sha256``). Those original rigid roots are kept here byte for byte
(``rigid_originals/<id>.usda``, `RIGID_ORIGINALS`).

`rigid_prop_scene` runs in all-magic mode only, before the scene loads. It finds the case scene's placements whose
library root is the soft conversion of a kept original and writes a run scene: a layer that sublayers the case scene
unchanged and, on each of those placements, replaces the reference to the soft root by one to the original rigid root
(an explicit reference list, stronger in the same layer stack). Whatever the case scene authors on the placement
(pose, scale, label) still applies, so the ids, poses and everything the episode, the story and the scorer name stay
as they are. The original root is written beside links to the library folder's other files, so its own
``./<id>_visual.usdc`` reference reaches the very visual layer the soft root used (checked against the soft root's
``source_visual_sha256``). A soft object without a kept original stays soft (its grasp keeps the typed refusal
`manipulation_mode.SOFT_OBJECT_UNSUPPORTED`).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..core import assets
from .semantics import DEFORMABLE_BODY_API, applied_schemas

ORIGINALS_DIR = Path(__file__).resolve().parent / 'rigid_originals'

#: library id -> its original rigid root, kept as ``rigid_originals/<id>.usda``: the SHA-256 (what the soft root records
#: as ``source_root_sha256``), the visual layer it references (``./<visual>``, unchanged by the conversion), the soft
#: profile that replaced it, and its relative source path in the pre-conversion asset tree.
#: The layer's ``customLayerData.generator`` identifies the original prop builder.
RIGID_ORIGINALS: Dict[str, Dict[str, str]] = {
    'throw_pillow': {
        'sha256': '6d70b3cb1bee9fb42f5564ee5f44eec852d9db8ccc49bcf989a072b11ba7856b',
        'visual': 'throw_pillow_visual.usdc', 'soft_profile': 'hera_soft_pillows_v1',
        'source': 'HERA-physical-online-eval/outputs/physical-online-m04/assets/throw_pillow/throw_pillow.usda',
    },
    'throw_pillow_b': {
        'sha256': '6724c2abdfc8c01d1fed16a5d8e317c953a92368cca530c6e3bf316b9eab7a3e',
        'visual': 'throw_pillow_b_visual.usdc', 'soft_profile': 'hera_soft_pillows_v1',
        'source': 'HERA-physical-online-eval/outputs/physical-online-m04/assets/throw_pillow_b/throw_pillow_b.usda',
    },
    'towel_white': {
        'sha256': '3578f345148103a5a41f23adb72463db3d8a497b494e131ecf78e2367aac1494',
        'visual': 'towel_white_visual.usdc', 'soft_profile': 'hera_soft_towel_v1',
        'source': 'HERA-franka-soft-objects/outputs/soft-evaluation/sources/towel_white/towel_white.usda',
    },
}
#: the default folder of run scenes (under the temp directory; content-addressed, shared by identical runs)
SCENE_ROOT_NAME = 'hera-all-magic-scenes'
#: the case scene's stage metrics the run scene repeats (the scene is referenced through the run scene's root layer)
STAGE_METRICS = ('metersPerUnit', 'upAxis', 'kilogramsPerUnit')


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def original_root(asset_id: str) -> Path:
    """The kept original rigid root of library object `asset_id`, verified against `RIGID_ORIGINALS`."""
    path = ORIGINALS_DIR / f'{asset_id}.usda'
    if sha256_file(path) != RIGID_ORIGINALS[asset_id]['sha256']:
        raise ValueError(f'{path}: not the original rigid root of {asset_id}')
    return path


def soft_placements(scene_file, objects_root: str) -> Dict[str, Dict[str, Any]]:
    """{placement name: what replaces it} for the case scene's placements whose referenced library root is the soft
    conversion of a kept original (its ``source_root_sha256`` names one). Raises when such a placement cannot be
    swapped exactly: more than its one library reference, or a visual layer other than the one converted."""
    from pxr import Sdf, Usd

    layer = Sdf.Layer.FindOrOpen(str(scene_file))
    if not layer:
        raise ValueError(f'Cannot open episode scene {scene_file}')
    # Limit the lookup to the task objects under the referenced scene root.
    roots = [layer.defaultPrim] if layer.defaultPrim else [p.name for p in layer.rootPrims]
    mask = Usd.StagePopulationMask()
    for root in roots:
        mask.Add(f'/{root}/{objects_root.strip("/")}')
    stage = Usd.Stage.OpenMasked(layer, mask)
    originals = {spec['sha256']: asset_id for asset_id, spec in RIGID_ORIGINALS.items()}
    found = {}
    for root in roots:
        parent = stage.GetPrimAtPath(f'/{root}/{objects_root.strip("/")}')
        for placement in (parent.GetChildren() if parent else ()):
            if DEFORMABLE_BODY_API not in applied_schemas(placement):
                continue
            arcs = Usd.PrimCompositionQuery.GetDirectReferences(placement).GetCompositionArcs()
            soft = [arc.GetTargetNode().layerStack.identifier.rootLayer for arc in arcs]
            kept = [(dict(lay.customLayerData or {}), lay) for lay in soft
                    if dict(lay.customLayerData or {}).get('source_root_sha256') in originals]
            if not kept:
                continue  # a soft object HERA never had as a rigid prop: it stays soft
            if len(arcs) != 1:
                raise ValueError(f'{placement.GetPath()}: {len(arcs)} references; only a lone library reference can '
                                 f'be swapped for the original rigid root')
            data, soft_root = kept[0]
            asset_id = originals[data['source_root_sha256']]
            folder = Path(soft_root.realPath).parent
            visual = folder / RIGID_ORIGINALS[asset_id]['visual']
            if not visual.is_file() or sha256_file(visual) != data.get('source_visual_sha256'):
                raise ValueError(f'{placement.GetPath()}: {visual} is not the visual layer {soft_root.identifier} was '
                                 f'converted with')
            found[placement.GetName()] = {
                'path': str(placement.GetPath()), 'asset': asset_id, 'folder': str(folder),
                'soft_root': str(soft_root.realPath), 'soft_profile': data.get('profile'),
                'visual': str(visual), 'visual_sha256': data['source_visual_sha256'],
            }
    return found


def _write(out: Path, scene: str, found: Dict[str, Dict[str, Any]], name: str) -> None:
    """The run scene ``out/<name>`` and the original roots ``out/Objects/<id>/<id>.usda``, each beside links to its
    library folder's other files."""
    from pxr import Sdf

    source = Sdf.Layer.FindOrOpen(scene)
    layer = Sdf.Layer.CreateAnonymous('.usda')
    for key in STAGE_METRICS:
        if source.pseudoRoot.HasInfo(key):
            layer.pseudoRoot.SetInfo(key, source.pseudoRoot.GetInfo(key))
    if source.defaultPrim:
        layer.defaultPrim = source.defaultPrim
    layer.customLayerData = {'generator': 'evaluation_benchmarks.manipulation.all_magic_props',
                             'hera_all_magic': 'the original rigid props in place of their soft conversions'}
    layer.subLayerPaths.append(scene)
    inputs = [os.stat(scene).st_mtime_ns]
    for prop in sorted(found.values(), key=lambda p: p['path']):
        asset_id = prop['asset']
        folder = out / 'Objects' / asset_id
        if not folder.is_dir():
            folder.mkdir(parents=True)
            # copy2: the kept bytes keep their own time (`runtime_fingerprint` flags inputs newer than the process)
            shutil.copy2(original_root(asset_id), folder / f'{asset_id}.usda')
            inputs.append(os.stat(folder / f'{asset_id}.usda').st_mtime_ns)
            for entry in sorted(os.listdir(prop['folder'])):
                if entry != f'{asset_id}.usda':
                    os.symlink(os.path.join(prop['folder'], entry), folder / entry)
        spec = Sdf.CreatePrimInLayer(layer, prop['path'])
        spec.referenceList.ClearEditsAndMakeExplicit()
        spec.referenceList.explicitItems.append(Sdf.Reference(f'./Objects/{asset_id}/{asset_id}.usda'))
    if not layer.Export(str(out / name)):
        raise OSError(f'could not write {out / name}')
    os.utime(out / name, ns=(max(inputs), max(inputs)))  # derived from its inputs only: as old as the newest of them


def rigid_prop_scene(scene_file, objects_root: str, out_root=None) -> Tuple[str, Optional[Dict[str, Any]]]:
    """(scene file to load, record): the case scene itself (record None) when none of its placements is the soft
    conversion of a kept original; else the run scene (module docstring) and what it swapped. Run scenes are
    content-addressed under `out_root` (default ``<tempdir>/hera-all-magic-scenes``) and written atomically, so
    identical runs share one."""
    scene = os.path.abspath(str(scene_file))  # as the simulator opens it (`IsaacSimScene.load`): links not resolved
    found = soft_placements(scene, objects_root)
    if not found:
        return str(scene_file), None
    key = json.dumps({'scene': scene, 'props': {name: [p['path'], p['asset'], RIGID_ORIGINALS[p['asset']]['sha256'],
                                                       p['folder']] for name, p in found.items()}}, sort_keys=True)
    base = Path(out_root) if out_root is not None else Path(tempfile.gettempdir()) / SCENE_ROOT_NAME
    final = base / hashlib.sha256(key.encode()).hexdigest()[:20]
    path = final / Path(scene).name
    if not path.is_file():
        base.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f'.{final.name}.', dir=base))
        try:
            _write(work, scene, found, path.name)
            try:
                os.rename(work, final)
            except OSError:
                if not path.is_file():  # unless an identical run got there first
                    raise
        finally:
            shutil.rmtree(work, ignore_errors=True)
    props = {}
    for name, prop in sorted(found.items()):
        asset_id = prop['asset']
        root = final / 'Objects' / asset_id / f'{asset_id}.usda'
        if sha256_file(root) != RIGID_ORIGINALS[asset_id]['sha256']:
            raise ValueError(f'{root}: not the original rigid root of {asset_id}')
        props[name] = {'asset': asset_id, 'rigid_root': assets.display_path(root),
                       'rigid_root_sha256': RIGID_ORIGINALS[asset_id]['sha256'],
                       'replaced_soft_root': assets.display_path(prop['soft_root']),
                       'soft_profile': prop['soft_profile'], 'visual': assets.display_path(prop['visual']),
                       'visual_sha256': prop['visual_sha256']}
    return str(path), {'scene': assets.display_path(path), 'case_scene': assets.display_path(scene), 'props': props}
