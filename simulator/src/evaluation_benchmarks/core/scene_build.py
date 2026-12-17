"""Reusable helpers for building HERA scene overlays and repairing delivered 4.5-era scenes.

`scripts/build_case_scenes.py` (rooms 0003/0004) grew these steps inline and hard-coded; the
kujiale_0228 episode needs the same steps on a scene with different prim names, plus a few that
are new (legacy class labels, the missing dome HDR, per-episode markers and character colliders).
CLAUDE.md rule 2 asks for mechanisms that become infrastructure, so they live here and the
episode builder (`scripts/build_kujiale0228_scene.py`) only supplies data; the rooms 0003/0004
builder's `verify` delegates to `verify_overlay` (its scene outputs are byte-identical).

Two kinds of edits, kept apart on purpose:

* **Compatibility repairs of a delivered scene** (CLAUDE.md rule 3: "modify the scene in place").
  They are authored with the stage's edit target on the delivered root layer and must not move a
  single mesh: `mesh_world_bounds` + `compare_bounds` prove it against the pristine backup.
  `upgrade_legacy_class_labels` works on the `Sdf.Layer` directly, because the prims it labels
  include deactivated subtrees (the interior doors) that a composed stage does not expose.
* **Episode content** (OBJ.md §6: "author episode changes in an override layer"): an overlay
  that sublayers the scene (`create_overlay`), places assets, markers and character colliders,
  and records every change it made.

Every function returns what it changed, so the build record can list it. All pxr imports are
deferred: the module imports before SimulationApp starts (`manipulation.*` convention).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# legacy (Isaac 4.5) semantics -> UsdSemantics class labels
# ----------------------------------------------------------------------

# Isaac 4.5 exports wrote `semantic:<instance>:params:semanticType = "class"` with
# `semanticData = "<name>_NNNN/<name>_NNNN"`: an instance id, not a class. The class is the
# dataset name without the running number. A few dataset names are replaced by the word a person
# (or a policy's vocabulary) would use.
LEGACY_SEMANTIC_DATA_RE = re.compile(r'^semantic:(?P<instance>.+):params:semanticData$')
LEGACY_NAME_RE = re.compile(r'^(?P<base>[A-Za-z][A-Za-z0-9_]*?)_(?P<index>\d+)$')
DEFAULT_CLASS_ALIASES = {
    'closestool': 'toilet',      # kujiale dataset word for a WC
    'entrance': 'door',          # the front door asset (entrance_0000 references door_0006.usd)
}
LABELS_API_SCHEMA = 'SemanticsLabelsAPI'
LABELS_ATTR_PREFIX = 'semantics:labels:'


def class_from_legacy_name(value: str, aliases: Mapping[str, str] = DEFAULT_CLASS_ALIASES) -> Optional[str]:
    """'sofa_0001/sofa_0001' or 'sofa_0001' -> 'sofa'; 'bathroom_product_0001' -> 'bathroom_product'.

    Returns None for strings that do not follow the `<name>_<digits>` pattern (they are already a
    class, or something this function should not guess about)."""
    if not value:
        return None
    head = str(value).split('/')[0].strip()
    match = LEGACY_NAME_RE.match(head)
    if not match:
        return None
    base = match.group('base').lower()
    return aliases.get(base, base)


def _prefix_lookup(path: str, overrides: Mapping[str, str]) -> Optional[str]:
    """Longest prefix match (prim-path boundary aware)."""
    best, best_len = None, -1
    for prefix, label in overrides.items():
        if (path == prefix or path.startswith(prefix.rstrip('/') + '/')) and len(prefix) > best_len:
            best, best_len = label, len(prefix)
    return best


def _walk_specs(spec, out):
    for child in spec.nameChildren:
        out.append(child)
        _walk_specs(child, out)
    return out


def _legacy_class_data(spec, taxonomy: str) -> Optional[str]:
    for prop in spec.properties:
        match = LEGACY_SEMANTIC_DATA_RE.match(prop.name)
        if not match:
            continue
        type_prop = spec.properties.get(f'semantic:{match.group("instance")}:params:semanticType')
        if type_prop is not None and type_prop.default == taxonomy and prop.default:
            return str(prop.default)
    return None


def _author_label_spec(spec, label: str, taxonomy: str) -> bool:
    """Apply `SemanticsLabelsAPI:<taxonomy>` and set `semantics:labels:<taxonomy> = [label]` on a
    prim spec. Returns True when something changed (idempotent)."""
    from pxr import Sdf, Vt

    token = f'{LABELS_API_SCHEMA}:{taxonomy}'
    changed = False
    listop = spec.GetInfo('apiSchemas') if spec.HasInfo('apiSchemas') else Sdf.TokenListOp()
    present = set(listop.explicitItems) | set(listop.prependedItems) | set(listop.appendedItems)
    if token not in present:
        if listop.isExplicit:
            listop.explicitItems = list(listop.explicitItems) + [token]
        else:
            listop.prependedItems = list(listop.prependedItems) + [token]
        spec.SetInfo('apiSchemas', listop)
        changed = True
    name = LABELS_ATTR_PREFIX + taxonomy
    attr = spec.properties.get(name)
    if attr is None:
        attr = Sdf.AttributeSpec(spec, name, Sdf.ValueTypeNames.TokenArray)
        changed = True
    current = list(attr.default) if attr.default is not None else None
    if current != [label]:
        attr.default = Vt.TokenArray([label])
        changed = True
    return changed


def upgrade_legacy_class_labels(layer, overrides: Optional[Mapping[str, str]] = None,
                                aliases: Mapping[str, str] = DEFAULT_CLASS_ALIASES, taxonomy: str = 'class',
                                placement_root: str = '/Root/Meshes', placement_depth: int = 2) -> dict:
    """Author current-encoding (`UsdSemantics`) class labels next to the Isaac 4.5 ones, in `layer`.

    * Every prim spec that carries a legacy `semanticType == taxonomy` label gets
      `semantics:labels:<taxonomy> = [<class>]`, the class derived with `class_from_legacy_name`.
      The legacy attributes stay (other tools, and HERA's `read_semantic_class`, still read them;
      the current encoding wins on the same prim).
    * Every placement prim (`<placement_root>/<scope>/<name>` for `placement_depth` 2) gets the
      class of the first legacy label in its subtree, or of its own name when there is none (the
      interior doors carry no legacy label at all).
    * `overrides` maps prim-path prefixes to a class that replaces the derived one for the prefix
      and everything below it (e.g. a bathroom `cabinet_0004` is a `vanity`).

    Works on the `Sdf.Layer` so it also reaches specs inside deactivated subtrees. Idempotent.
    Returns counts per class and how many specs were written.
    """
    from pxr import Sdf

    overrides = dict(overrides or {})
    specs = _walk_specs(layer.pseudoRoot, [])
    by_path = {str(s.path): s for s in specs}
    counts: Counter = Counter()
    written = 0
    labelled = 0
    first_label_under: Dict[str, str] = {}
    for spec in specs:
        data = _legacy_class_data(spec, taxonomy)
        if data is None:
            continue
        path = str(spec.path)
        label = _prefix_lookup(path, overrides) or class_from_legacy_name(data, aliases)
        if label is None:
            continue
        labelled += 1
        counts[label] += 1
        written += int(_author_label_spec(spec, label, taxonomy))
        # remember for the placement pass (first label in document order)
        parts = path.split('/')
        root_parts = placement_root.rstrip('/').split('/')
        if len(parts) >= len(root_parts) + placement_depth and parts[:len(root_parts)] == root_parts:
            placement = '/'.join(parts[:len(root_parts) + placement_depth])
            first_label_under.setdefault(placement, label)
    placements = 0
    root_parts = placement_root.rstrip('/').split('/')
    for path, spec in by_path.items():
        parts = path.split('/')
        if len(parts) != len(root_parts) + placement_depth or parts[:len(root_parts)] != root_parts:
            continue
        if spec.specifier != Sdf.SpecifierDef:
            continue
        label = (_prefix_lookup(path, overrides) or first_label_under.get(path)
                 or class_from_legacy_name(parts[-1], aliases))
        if label is None:
            continue
        placements += 1
        written += int(_author_label_spec(spec, label, taxonomy))
    return {'legacy_labelled_specs': labelled, 'placements_labelled': placements, 'specs_changed': written,
            'classes': dict(sorted(counts.items()))}


# ----------------------------------------------------------------------
# compatibility repairs on a composed stage (edit target decides where they land)
# ----------------------------------------------------------------------

def deactivate_physics_scenes(stage) -> List[str]:
    """Deactivate every active `UsdPhysics.Scene` (any name, any depth).

    The runner creates `/physicsScene`. A second scene inside the referenced scene makes PhysX
    step two scenes (NEW_COMPAT.md 2026-09-29: kujiale's is `/Root/physicsScene`, rooms 3/4 had
    `/Root/PhysicsScene`, so no hard-coded path)."""
    from pxr import UsdPhysics

    changed = []
    for prim in list(stage.TraverseAll()):
        if prim.IsA(UsdPhysics.Scene) and prim.IsActive():
            stage.OverridePrim(prim.GetPath()).SetActive(False)
            changed.append(str(prim.GetPath()))
    return changed


def active_physics_scenes(stage) -> List[str]:
    from pxr import UsdPhysics

    return [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]


def _asset_resolves(attr, value) -> bool:
    from pxr import Sdf

    if value is None or not value.path:
        return True
    if value.resolvedPath:
        return True
    # value.resolvedPath is only filled by Usd for resolvable paths; try the anchoring layer too.
    for spec in attr.GetPropertyStack():
        anchored = spec.layer.ComputeAbsolutePath(value.path)
        if anchored and Path(anchored).exists():
            return True
    return False


def clear_missing_light_textures(stage, attribute_names: Sequence[str] = ('inputs:texture:file',)) -> List[dict]:
    """Clear light texture paths that do not resolve (the light itself stays, untextured).

    kujiale_0228's DomeLight points at `./limpopo_golf_course_4k.hdr`, which was never shipped;
    RTX logs `[Error][rtx.scenedb] Failed to upload DomeLight texture` on every load and renders
    the dome untextured anyway. Clearing the value keeps the rendering and removes the error."""
    from pxr import UsdLux

    changed = []
    for prim in stage.TraverseAll():
        if not prim.HasAPI(UsdLux.LightAPI) and not prim.GetTypeName().endswith('Light'):
            continue
        for name in attribute_names:
            attr = prim.GetAttribute(name)
            if not attr or not attr.HasAuthoredValue():
                continue
            value = attr.Get()
            if value is None or not str(value.path) or _asset_resolves(attr, value):
                continue
            stage.OverridePrim(prim.GetPath())
            attr.Clear()
            changed.append({'prim': str(prim.GetPath()), 'attribute': name, 'removed': str(value.path)})
    return changed


def fix_single_element_primvars(stage, names: Sequence[str] = ('displayColor', 'displayOpacity')) -> dict:
    """Author `interpolation = "constant"` on primvars that hold exactly one element but claim a
    per-face/per-vertex interpolation.

    The kujiale meshes (`Meshes/*.usd`) author displayColor/displayOpacity as faceVarying with one
    element: RTX logs `corrupted data in primvar` for each (4,980 warnings per load). One element
    *is* a constant, so the override states what the data already means; the meshes are
    material-bound, so displayColor does not reach the image. Only interpolation metadata is
    written (no values), and only where the element count proves it safe."""
    from pxr import UsdGeom

    counts: Counter = Counter()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        api = UsdGeom.PrimvarsAPI(prim)
        for name in names:
            primvar = api.GetPrimvar(name)
            if not primvar or not primvar.HasAuthoredValue():
                continue
            interpolation = primvar.GetInterpolation()
            if interpolation == UsdGeom.Tokens.constant:
                counts[f'{name}:already_constant'] += 1
                continue
            value = primvar.Get()
            if value is None or len(value) != 1 or primvar.IsIndexed():
                counts[f'{name}:left_{interpolation}'] += 1
                continue
            primvar.SetInterpolation(UsdGeom.Tokens.constant)
            counts[f'{name}:{interpolation}->constant'] += 1
    return dict(counts)


def mesh_world_bounds(stage, purposes: Sequence[str] = ('default', 'render', 'proxy', 'guide')) -> Dict[str, Tuple[tuple, tuple]]:
    """World-aligned bounds of every active Mesh (all purposes), keyed by prim path."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), list(purposes), useExtentsHint=False)
    out = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            out[str(prim.GetPath())] = (None, None)
        else:
            out[str(prim.GetPath())] = (tuple(box.GetMin()), tuple(box.GetMax()))
    return out


def compare_bounds(before: Mapping[str, tuple], after: Mapping[str, tuple]) -> dict:
    """Max absolute corner difference over the meshes both stages have, plus the set differences."""
    common = sorted(set(before) & set(after))
    worst, worst_path = 0.0, None
    for path in common:
        a, b = before[path], after[path]
        if a[0] is None or b[0] is None:
            if (a[0] is None) != (b[0] is None):
                worst, worst_path = math.inf, path
            continue
        diff = max(abs(x - y) for x, y in zip(a[0] + a[1], b[0] + b[1]))
        if diff > worst:
            worst, worst_path = diff, path
    return {'meshes_compared': len(common), 'max_abs_diff_m': worst, 'worst_mesh': worst_path,
            'only_before': sorted(set(before) - set(after))[:20], 'only_after': sorted(set(after) - set(before))[:20],
            'n_only_before': len(set(before) - set(after)), 'n_only_after': len(set(after) - set(before))}


def open_text_copy(copy_path, anchor_path):
    """Open a text (usda) copy of a layer as if it lived at `anchor_path`, without writing a file.

    The pristine backup in `.backup/` cannot resolve its `./Meshes/*.usd` references from there;
    an in-memory layer whose identifier is the original location anchors them correctly."""
    from pxr import Sdf, Usd

    layer = Sdf.Layer.New(Sdf.FileFormat.FindById('usda'), str(Path(anchor_path).with_name('__hera_backup_view__.usda')))
    layer.ImportFromString(Path(copy_path).read_text())
    return Usd.Stage.Open(layer)


def repairs_vs_backup(before, after, primvar_names: Sequence[str] = ('displayColor', 'displayOpacity'),
                      taxonomy: str = 'class') -> dict:
    """What the in-place compatibility repairs changed, derived from the pristine backup.

    `before` / `after` are composed stages (the backup through `open_text_copy`, the repaired file).
    The repair functions above are idempotent, so a second build run reports that it changed
    nothing; this diff is the durable evidence (NEW_COMPAT.md cites it) and is the same on every
    run. Keys mirror the repair functions: `physics_scenes_deactivated`, `light_textures_cleared`,
    `single_element_primvars` (`<name>:<before>-><after>` counts) and `class_labels` (specs of the
    root layers whose `semantics:labels:<taxonomy>` value is new or different, per class)."""
    from pxr import UsdGeom, UsdLux, UsdPhysics

    out: Dict[str, Any] = {}
    out['physics_scenes_deactivated'] = [
        str(p.GetPath()) for p in before.TraverseAll()
        if p.IsA(UsdPhysics.Scene) and p.IsActive() and not after.GetPrimAtPath(p.GetPath()).IsActive()]
    cleared = []
    for prim in before.TraverseAll():
        if not prim.HasAPI(UsdLux.LightAPI) and not prim.GetTypeName().endswith('Light'):
            continue
        attr = prim.GetAttribute('inputs:texture:file')
        value = attr.Get() if attr and attr.HasAuthoredValue() else None
        if value is None or not str(value.path):
            continue
        now_attr = after.GetPrimAtPath(prim.GetPath()).GetAttribute('inputs:texture:file')
        now = now_attr.Get() if now_attr and now_attr.HasAuthoredValue() else None
        if now is None or not str(now.path):
            cleared.append({'prim': str(prim.GetPath()), 'attribute': 'inputs:texture:file', 'removed': str(value.path)})
    out['light_textures_cleared'] = cleared
    primvars: Counter = Counter()
    for prim in before.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        now_prim = after.GetPrimAtPath(prim.GetPath())
        if not now_prim or not now_prim.IsA(UsdGeom.Mesh):
            continue
        for name in primvar_names:
            old = UsdGeom.PrimvarsAPI(prim).GetPrimvar(name)
            new = UsdGeom.PrimvarsAPI(now_prim).GetPrimvar(name)
            if old and new and old.HasAuthoredValue() and old.GetInterpolation() != new.GetInterpolation():
                primvars[f'{name}:{old.GetInterpolation()}->{new.GetInterpolation()}'] += 1
    out['single_element_primvars'] = dict(sorted(primvars.items()))
    name = LABELS_ATTR_PREFIX + taxonomy
    old_layer, new_layer = before.GetRootLayer(), after.GetRootLayer()
    classes: Counter = Counter()
    legacy = 0
    for spec in _walk_specs(new_layer.pseudoRoot, []):
        attr = spec.properties.get(name)
        if attr is None or attr.default is None:
            continue
        old_spec = old_layer.GetPrimAtPath(spec.path)
        old_attr = old_spec.properties.get(name) if old_spec else None
        if old_attr is not None and old_attr.default is not None and list(old_attr.default) == list(attr.default):
            continue
        for label in attr.default:
            classes[str(label)] += 1
        legacy += int(_legacy_class_data(spec, taxonomy) is not None)
    out['class_labels'] = {'specs_labelled': int(sum(classes.values())), 'of_which_legacy_labelled': legacy,
                           'of_which_placements_or_unlabelled': int(sum(classes.values())) - legacy,
                           'classes': dict(sorted(classes.items()))}
    return out


# ----------------------------------------------------------------------
# overlay authoring
# ----------------------------------------------------------------------

def create_overlay(output, sublayers: Sequence[str], default_prim: str = '/Root', description: str = '',
                   generator: str = '', layout_version: str = ''):
    """New overlay stage at `output` (an existing file is replaced) sublayering `sublayers`
    (relative paths recommended, e.g. './start_result_navigation.usd'); metres, Z up."""
    from pxr import Usd, UsdGeom

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    stage = Usd.Stage.CreateNew(str(output))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [str(s) for s in sublayers]
    data = {'generator': generator} if generator else {}
    if description:
        data['description'] = description
    if layout_version:
        data['layoutVersion'] = layout_version
    layer.customLayerData = data
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, 'Z')
    root = stage.GetPrimAtPath(default_prim)
    if not root.IsValid():
        root = stage.OverridePrim(default_prim)
    stage.SetDefaultPrim(root)
    return stage


def dangling_rigid_bodies(stage) -> List[str]:
    """Prims whose composed `physics:rigidBodyEnabled` reads true without `PhysicsRigidBodyAPI`
    (the `delete apiSchemas` leftovers of rooms 3/4)."""
    from pxr import UsdPhysics

    out = []
    for prim in stage.Traverse():
        attr = prim.GetAttribute('physics:rigidBodyEnabled')
        if attr and attr.HasAuthoredValue() and attr.Get() and not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            out.append(str(prim.GetPath()))
    return out


def disable_stale_rigid_body_flags(stage) -> List[str]:
    from pxr import Sdf

    fixed = dangling_rigid_bodies(stage)
    for path in fixed:
        stage.OverridePrim(path).CreateAttribute('physics:rigidBodyEnabled', Sdf.ValueTypeNames.Bool).Set(False)
    return fixed


def author_label(stage, path: str, label: str, taxonomy: str = 'class') -> None:
    """Current-encoding (`UsdSemantics`) label, authored as an override in the edit target
    (same as `scripts/build_case_scenes.author_label`)."""
    from pxr import UsdSemantics

    prim = stage.OverridePrim(path)
    UsdSemantics.LabelsAPI.Apply(prim, taxonomy).CreateLabelsAttr([label])


def prepare_contact_filters(stage, roots: Optional[Sequence[str]] = None) -> List[str]:
    """Empty `PhysicsFilteredPairsAPI` on every rigid body (under `roots` when given).

    Magic grasp filters robot<->object contacts by setting targets; applying the schema while
    simulating rebuilds the actor from its USD pose (`compatibility.md`, 2026-09-14)."""
    from pxr import UsdPhysics

    prepared = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        path = str(prim.GetPath())
        if roots and not any(path == r or path.startswith(r.rstrip('/') + '/') for r in roots):
            continue
        if not prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            UsdPhysics.FilteredPairsAPI.Apply(stage.OverridePrim(prim.GetPath())).CreateFilteredPairsRel().SetTargets([])
            prepared.append(path)
    return prepared


def relative_asset_path(target, layer_path) -> str:
    """`target` relative to the directory of `layer_path`, './'-prefixed, POSIX separators."""
    import os

    rel = os.path.relpath(str(Path(target).resolve()), str(Path(layer_path).resolve().parent))
    rel = rel.replace(os.sep, '/')
    return rel if rel.startswith('.') else './' + rel


def _yaw_quat(yaw_deg: float):
    from pxr import Gf

    half = math.radians(float(yaw_deg)) / 2.0
    return Gf.Quatd(math.cos(half), 0.0, 0.0, math.sin(half))


def author_pose(prim, xyz: Sequence[float], yaw_deg: float = 0.0, style: str = 'orient') -> None:
    """(Re)author `translate` plus a yaw op as the prim's only ops: `style` 'orient' (quatd about
    Z) or 'rotateZ' (degrees)."""
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*[float(v) for v in xyz]))
    if style == 'orient':
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(_yaw_quat(yaw_deg))
    elif style == 'rotateZ':
        xform.AddRotateZOp().Set(float(yaw_deg))
    else:
        raise ValueError(f'unknown pose style {style!r}')


def place_asset(stage, placement_path: str, asset_path: str, xyz: Optional[Sequence[float]] = (0, 0, 0),
                yaw_deg: float = 0.0, child_name: Optional[str] = None, label: Optional[str] = None,
                style: str = 'orient') -> str:
    """Reference `asset_path` at `placement_path` and pose it.

    * `child_name=None` (default): the reference goes on the placement prim itself, so the asset's
      default prim *is* the placement (a prop's rigid body = `Objects/<id>`, as ObjectRegistry and
      the asset contracts expect). Only safe when the asset root has no xform ops of its own, which
      the HERA object assets guarantee (their manifests say "no xform ops on the default prim").
    * `xyz=None`: author no xform ops at all (an asset authored in the frame it is placed in).
      Articulated assets with a world-anchored fixed joint (empty `body0`) may be placed with any
      pose: call `fix_world_anchored_joints` afterwards, which authors the joint's world anchor
      (`localPos0/localRot0`) for the composed placement (the kujiale door and vanity are authored
      in their own local frame with the anchor at the asset origin).
    * `child_name='x'`: pose the placement and reference on a child (keeps an asset root's own ops).
    Returns the path of the prim that carries the reference."""
    from pxr import UsdGeom

    placement = UsdGeom.Xform.Define(stage, placement_path)
    holder = placement.GetPrim() if child_name is None else stage.DefinePrim(f'{placement_path}/{child_name}')
    holder.GetReferences().ClearReferences()
    holder.GetReferences().AddReference(asset_path)
    if xyz is not None:
        author_pose(placement.GetPrim(), xyz, yaw_deg, style)
    if label:
        author_label(stage, placement_path, label)
    return str(holder.GetPath())


def _world_anchored_joints(stage, root: str):
    """Yield (joint, world_pos, world_rot, dp, dq) for joints under `root` with an empty `body0`.

    Such a joint's `localPos0/localRot0` are *world* coordinates; the anchor consistent with the
    composed stage is body1's frame composed with `localPos1/localRot1`. `dp` (m) and `dq`
    (quaternion distance, sign-agnostic) measure how far the authored anchor is from it."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    base = stage.GetPrimAtPath(root)
    if not base or not base.IsValid():
        return
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(base):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        if joint.GetBody0Rel().GetTargets() or len(joint.GetBody1Rel().GetTargets()) != 1:
            continue
        body1 = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
        if not body1.IsValid():
            continue
        m1 = cache.GetLocalToWorldTransform(body1)
        pos1 = Gf.Vec3d(joint.GetLocalPos1Attr().Get() or Gf.Vec3f(0, 0, 0))
        rot1 = Gf.Quatd(joint.GetLocalRot1Attr().Get() or Gf.Quatf(1, 0, 0, 0))
        # remove scale from the body frame for the rotation part
        rotation = Gf.Transform(m1).GetRotation().GetQuat()
        world_pos = m1.Transform(pos1)
        world_rot = (rotation * rot1).GetNormalized()
        cur_pos = Gf.Vec3d(joint.GetLocalPos0Attr().Get() or Gf.Vec3f(0, 0, 0))
        cur_rot = Gf.Quatd(joint.GetLocalRot0Attr().Get() or Gf.Quatf(1, 0, 0, 0))
        dp = (world_pos - cur_pos).GetLength()
        dq = min((Gf.Quatd(world_rot) - cur_rot).GetLength(), (Gf.Quatd(world_rot) + cur_rot).GetLength())
        yield joint, world_pos, world_rot, dp, dq


def fix_world_anchored_joints(stage, root: str, tolerance: float = 1e-6) -> List[dict]:
    """Author the world anchor of joints with an empty `body0` (fixed to the world) for the
    composed placement.

    Such a joint's `localPos0/localRot0` are *world* coordinates, so a placement transform over
    an articulated asset does not move them with the asset. HERA's relocatable articulated assets
    (the kujiale door and vanity) author the anchor for the asset origin (identity placement);
    the scene builder places them with an ordinary transform and calls this afterwards, in the
    layer that carries the placement. The anchor is body1's frame composed with
    `localPos1/localRot1`; it is authored only where it differs, so an identity placement is a
    no-op. The same call works under a runtime prefix (`/World/env_0/scene/...`): pass that root.
    `localPos0` is a float3, so a world anchor carries float32 rounding (< 1e-6 m at 10 m)."""
    from pxr import Gf

    changed = []
    for joint, world_pos, world_rot, dp, dq in list(_world_anchored_joints(stage, root)):
        if dp > tolerance or dq > tolerance:
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(world_pos))
            joint.GetLocalRot0Attr().Set(Gf.Quatf(world_rot))
            changed.append({'joint': str(joint.GetPath()), 'moved_m': round(dp, 6), 'local_pos0': list(world_pos)})
    return changed


def world_anchored_joint_errors(stage, root: str = '/', tolerance: float = 1e-5) -> List[dict]:
    """World-anchored joints whose authored anchor does not match body1's composed frame.

    PhysX would pull the fixed base to the authored anchor on the first step (the asset "jumps"
    back to where it was authored). `tolerance` covers the float32 `localPos0` rounding."""
    return [{'joint': str(joint.GetPath()), 'pos_error_m': round(dp, 6), 'rot_error': round(dq, 6)}
            for joint, _pos, _rot, dp, dq in _world_anchored_joints(stage, root) if dp > tolerance or dq > tolerance]


def author_marker(stage, path: str, name: str, data: Mapping[str, Any], kind: str = 'marker') -> str:
    """Geometry-free Xform carrying a marker/zone/seat entry as custom attributes.

    For inspection in a USD viewer only; the episode JSON stays the source of truth. Pose: `xyz`,
    or `xy` (z 0), or the centroid of `a`/`b`, `aabb`, `polygon`, `rect`; `yaw_deg` when given."""
    from pxr import Sdf, UsdGeom

    xyz = _marker_point(data)
    xform = UsdGeom.Xform.Define(stage, path)
    author_pose(xform.GetPrim(), xyz, float(data.get('yaw_deg', 0.0) or 0.0) if isinstance(data, Mapping) else 0.0)
    prim = xform.GetPrim()
    prim.CreateAttribute('hera:marker:name', Sdf.ValueTypeNames.String, custom=True).Set(name)
    prim.CreateAttribute('hera:marker:kind', Sdf.ValueTypeNames.String, custom=True).Set(kind)
    prim.CreateAttribute('hera:marker:json', Sdf.ValueTypeNames.String, custom=True).Set(json.dumps(data, sort_keys=True))
    UsdGeom.Imageable(prim).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    return str(prim.GetPath())


def _marker_point(data) -> Tuple[float, float, float]:
    if isinstance(data, (list, tuple)) and data and isinstance(data[0], (list, tuple)):
        pts = [p for p in data]
        return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts), 0.0)
    if not isinstance(data, Mapping):
        return (0.0, 0.0, 0.0)
    if 'xyz' in data:
        return tuple(float(v) for v in data['xyz'])  # type: ignore[return-value]
    if 'xy' in data:
        return (float(data['xy'][0]), float(data['xy'][1]), float(data.get('z', 0.0)))
    if 'a' in data and 'b' in data:
        a, b = data['a'], data['b']
        return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, 0.0)
    for key in ('aabb', 'polygon'):
        if key in data:
            pts = data[key]
            z = data.get('z_range', [0.0])[0]
            return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts), float(z))
    if 'circle' in data:
        c = data['circle']['center']
        return (float(c[0]), float(c[1]), 0.0)
    return (0.0, 0.0, 0.0)


def author_markers(stage, root: str, entries: Mapping[str, Any], kind: str = 'marker') -> List[str]:
    from pxr import UsdGeom

    UsdGeom.Scope.Define(stage, root)
    out = []
    for name, data in entries.items():
        if name.startswith('_'):
            continue
        out.append(author_marker(stage, f'{root}/{_usd_name(name)}', name, data, kind))
    return out


def author_route(stage, path: str, name: str, points: Sequence[Sequence[float]], data: Optional[Mapping] = None) -> str:
    from pxr import Gf, Sdf, UsdGeom

    xform = UsdGeom.Xform.Define(stage, path)
    prim = xform.GetPrim()
    prim.CreateAttribute('hera:route:name', Sdf.ValueTypeNames.String, custom=True).Set(name)
    prim.CreateAttribute('hera:route:points', Sdf.ValueTypeNames.Float2Array, custom=True).Set(
        [Gf.Vec2f(float(p[0]), float(p[1])) for p in points])
    if data is not None:
        prim.CreateAttribute('hera:route:json', Sdf.ValueTypeNames.String, custom=True).Set(json.dumps(data, sort_keys=True))
    UsdGeom.Imageable(prim).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    return str(prim.GetPath())


def _usd_name(name: str) -> str:
    cleaned = re.sub(r'[^A-Za-z0-9_]', '_', str(name))
    return cleaned if cleaned and not cleaned[0].isdigit() else '_' + cleaned


def author_capsule_collider(stage, path: str, radius: float, height: float, xy: Sequence[float], yaw_deg: float = 0.0,
                            base_z: float = 0.0, kinematic: bool = True) -> str:
    """Invisible kinematic capsule (axis Z) standing on `base_z` at `xy`, for a character.

    Everything a controller will later change is authored now as a value (translate/orient ops,
    `physics:kinematicEnabled`, `physics:rigidBodyEnabled`, `physics:collisionEnabled`), because
    creating schemas or property specs on a simulating body rebuilds the actor from its USD pose
    (memory `hera-physical-hold`, `compatibility.md`). `height` is the cylinder part, as in
    `UsdGeom.Capsule`; total height = height + 2 radius."""
    from pxr import UsdGeom, UsdPhysics

    capsule = UsdGeom.Capsule.Define(stage, path)
    capsule.CreateAxisAttr(UsdGeom.Tokens.z)
    capsule.CreateRadiusAttr(float(radius))
    capsule.CreateHeightAttr(float(height))
    half = float(height) / 2.0 + float(radius)
    capsule.CreateExtentAttr([(-radius, -radius, -half), (radius, radius, half)])
    author_pose(capsule.GetPrim(), (float(xy[0]), float(xy[1]), float(base_z) + half), yaw_deg)
    capsule.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    capsule.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    prim = capsule.GetPrim()
    body = UsdPhysics.RigidBodyAPI.Apply(prim)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(bool(kinematic))
    collision = UsdPhysics.CollisionAPI.Apply(prim)
    collision.CreateCollisionEnabledAttr(True)
    UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets([])
    return str(prim.GetPath())


def faces_in_box(points_world, counts, indices, center, half, yaw_deg: float = 0.0):
    """Mask of the faces (`counts` / `indices`, world `points_world`) whose centroid lies in the box (`center`, `half`
    xyz, turned `yaw_deg` about +Z), world metres."""
    import numpy as np

    pts = np.asarray(points_world, float)
    counts = np.asarray(counts, int)
    idx = np.asarray(indices, int)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    sums = np.add.reduceat(pts[idx], starts, axis=0) if len(counts) else np.zeros((0, 3))
    cent = sums / np.maximum(counts, 1)[:, None]
    a = math.radians(float(yaw_deg))
    c, s_ = math.cos(a), math.sin(a)
    d = cent - np.asarray(center, float)
    local = np.stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1)
    return np.all(np.abs(local) <= np.asarray(half, float), axis=1)


def _reanchor_asset(value, base_dir):
    """An asset path copied into another layer: relative to `base_dir` (that layer's folder; absolute without one) when
    it resolves; as authored when it does not (an MDL module name, found on the renderer's search path) unless it is
    absolute - an Unreal source path (``/Engine/...``), dropped (None)."""
    import os

    from pxr import Sdf

    if isinstance(value, Sdf.AssetPath):
        if value.resolvedPath:
            if not base_dir:
                return Sdf.AssetPath(value.resolvedPath)
            rel = os.path.relpath(value.resolvedPath, base_dir)
            return Sdf.AssetPath(rel if rel.startswith('.') else './' + rel)
        return None if value.path.startswith('/') else value
    if value is None:
        return None
    out = []
    for v in value:                     # (an array keeps its length: an element that would be dropped stays as authored)
        v2 = _reanchor_asset(v, base_dir)
        out.append(v if v2 is None else v2)
    return Sdf.AssetPathArray(out)


def _copy_composed(src, stage, dst_path, _prefix=None):
    """Define `dst_path` as a flattened copy of the composed prim `src` and its descendants: type, applied schemas,
    attribute values and metadata (primvar interpolation), relationship targets (absolute, so a copy in the same stage
    keeps its material bindings; a target inside `src` moves to its copy, the original being deactivated), asset paths
    re-anchored to the edit target's layer (`_reanchor_asset`)."""
    import os

    from pxr import Sdf, Usd

    if _prefix is None:
        layer = stage.GetEditTarget().GetLayer()
        _prefix = (src.GetPath(), Sdf.Path(dst_path), os.path.dirname(layer.realPath) if layer.realPath else None)
    dst = stage.DefinePrim(dst_path, src.GetTypeName())
    # GetAppliedSchemas() omits unregistered APIs (notably offline PhysX).
    # GetMetadata() can also discard weaker tokens when legacy add/reorder
    # operations cannot be composed into one listOp. Resolve the authored
    # operations weak-to-strong before flattening their effective token list.
    schemas, authored_schemas = [], False
    for spec in reversed(src.GetPrimStack()):
        if spec.HasInfo('apiSchemas'):
            schemas = spec.GetInfo('apiSchemas').ApplyOperations(schemas)
            authored_schemas = True
    if authored_schemas:
        dst.SetMetadata('apiSchemas', Sdf.TokenListOp.CreateExplicit(schemas))
    for attr in src.GetAttributes():
        if not attr.HasValue():
            continue
        value = attr.Get()
        if attr.GetTypeName() in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
            value = _reanchor_asset(value, _prefix[2])
            if value is None:
                continue
        new = dst.CreateAttribute(attr.GetName(), attr.GetTypeName(), custom=attr.IsCustom(), variability=attr.GetVariability())
        new.Set(value)
        for key in ('interpolation', 'elementSize'):
            if attr.HasMetadata(key):
                new.SetMetadata(key, attr.GetMetadata(key))
    for rel in src.GetRelationships():
        targets = rel.GetTargets()
        if targets:
            dst.CreateRelationship(rel.GetName(), custom=rel.IsCustom()).SetTargets(
                [t.ReplacePrefix(_prefix[0], _prefix[1]) for t in targets])
    for child in src.GetChildren():
        _copy_composed(child, stage, Sdf.Path(dst_path).AppendChild(child.GetName()), _prefix)
    return dst


def _trim_mesh(mesh_prim, keep):
    """Keep only the faces `keep` (bool per face) of an authored mesh: topology, face-varying / uniform primvars and
    normals (indexed or not), GeomSubset indices (renumbered, empty subsets left empty)."""
    import numpy as np
    from pxr import UsdGeom, Vt

    mesh = UsdGeom.Mesh(mesh_prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
    keep = np.asarray(keep, bool)
    corner_keep = np.repeat(keep, counts)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([int(v) for v in counts[keep]]))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(v) for v in idx[corner_keep]]))
    api = UsdGeom.PrimvarsAPI(mesh_prim)
    candidates = list(api.GetPrimvars())
    normals = mesh.GetNormalsAttr()
    for pv in candidates:
        interp = pv.GetInterpolation()
        if interp not in (UsdGeom.Tokens.faceVarying, UsdGeom.Tokens.uniform):
            continue
        mask = corner_keep if interp == UsdGeom.Tokens.faceVarying else keep
        if pv.IsIndexed():
            ind = np.asarray(pv.GetIndices(), int)
            pv.SetIndices(Vt.IntArray([int(v) for v in ind[mask]]))
        else:
            vals = pv.Get()
            if vals is not None and hasattr(vals, '__len__') and len(vals) == len(mask):
                pv.Set(type(vals)([vals[int(i)] for i in np.nonzero(mask)[0]]))
    if normals and normals.HasValue():
        interp = mesh.GetNormalsInterpolation()
        vals = normals.Get()
        mask = corner_keep if interp == UsdGeom.Tokens.faceVarying else (keep if interp == UsdGeom.Tokens.uniform else None)
        if mask is not None and vals is not None and hasattr(vals, '__len__') and len(vals) == len(mask):
            normals.Set(type(vals)([vals[int(i)] for i in np.nonzero(mask)[0]]))
    new_index = np.cumsum(keep) - 1
    for child in mesh_prim.GetChildren():
        if child.IsA(UsdGeom.Subset):
            sub = UsdGeom.Subset(child)
            old = np.asarray(sub.GetIndicesAttr().Get() or [], int)
            sub.GetIndicesAttr().Set(Vt.IntArray([int(new_index[i]) for i in old if keep[i]]))
    return int(keep.sum()), int((~keep).sum())


def apply_mesh_cuts(stage, cuts: Iterable[Mapping[str, Any]]) -> List[dict]:
    """Cut a box out of the meshes under a scene prim (``scene_edits.mesh_cuts``: ``prim``, ``center`` / ``half`` (world
    xyz, metres), ``yaw_deg``; optional ``whole_mesh_fraction``): every face whose centroid lies in the box goes - and
    every face of a mesh with at least ``whole_mesh_fraction`` of its faces in it (a part being replaced: a door panel
    whose edge bevel, or a handle whose front, reaches just past the box would leave slivers in the way). A mesh with such faces is replaced: its
    collision part (the nearest ancestor below `prim` with PhysicsCollisionAPI, else the mesh) is deactivated and a
    flattened copy authored beside it (``<part>_cut``: transform, schemas, collision, material bindings) with the faces
    removed (a copied mesh left with none deactivated) - the raw scene's own geometry and materials, an opening in them (M15: the cabinet under a kitchen sink, a
    counter run's fronts and carcass being a few meshes that span the run). A part whose every face is in the box is
    only deactivated. Returns a record per cut."""
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    out = []
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for cut in cuts or ():
        root = stage.GetPrimAtPath(cut['prim'])
        if not root or not root.IsValid():
            raise ValueError(f'scene_edits.mesh_cuts: no prim {cut.get("prim")}')
        record = {'prim': str(root.GetPath()), 'center': list(cut['center']), 'half': list(cut['half']),
                  'yaw_deg': float(cut.get('yaw_deg', 0.0)), 'parts': []}
        if cut.get('whole_mesh_fraction') is not None:
            record['whole_mesh_fraction'] = float(cut['whole_mesh_fraction'])
        if cut.get('reason'):
            record['reason'] = cut['reason']
        jobs = []
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            idx = mesh.GetFaceVertexIndicesAttr().Get()
            if not pts or not counts:
                continue
            m = np.array(cache.GetLocalToWorldTransform(prim), float)
            world = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ m
            inside = faces_in_box(world[:, :3], counts, idx, cut['center'], cut['half'], cut.get('yaw_deg', 0.0))
            if not inside.any():
                continue
            if cut.get('whole_mesh_fraction') is not None and inside.mean() >= float(cut['whole_mesh_fraction']):
                inside = np.ones_like(inside)
            part = prim
            q = prim.GetParent()
            while q and q != root.GetParent():
                if q.HasAPI(UsdPhysics.CollisionAPI):
                    part = q
                    break
                if q == root:
                    break
                q = q.GetParent()
            jobs.append((part, prim, inside))
        by_part: Dict[str, list] = {}
        for part, prim, inside in jobs:
            by_part.setdefault(str(part.GetPath()), []).append((part, prim, inside))
        for part_path, items in by_part.items():
            part = items[0][0]
            entry = {'part': part_path, 'meshes': []}
            if all(bool(inside.all()) for _, _, inside in items) and \
                    sum(1 for p in Usd.PrimRange(part) if p.IsA(UsdGeom.Mesh)) == len(items):
                stage.OverridePrim(part_path).SetActive(False)
                entry.update(copy=None, removed='all')
                record['parts'].append(entry)
                continue
            copy_path = Sdf.Path(part_path).GetParentPath().AppendChild(part.GetName() + '_cut')
            _copy_composed(part, stage, copy_path)
            for _, prim, inside in items:
                rel = prim.GetPath().MakeRelativePath(Sdf.Path(part_path))
                target = copy_path if str(rel) == '.' else copy_path.AppendPath(rel)
                kept, removed = _trim_mesh(stage.GetPrimAtPath(target), ~inside)
                if kept == 0:   # (an empty mesh under a collision part: PhysX logs "does not have indices")
                    stage.GetPrimAtPath(target).SetActive(False)
                entry['meshes'].append({'mesh': str(prim.GetPath()), 'copy': str(target), 'faces_kept': kept,
                                        'faces_removed': removed})
            stage.OverridePrim(part_path).SetActive(False)
            entry['copy'] = str(copy_path)
            record['parts'].append(entry)
        out.append(record)
    return out


def _reverse_winding(mesh_prim, face_indices=None) -> Dict[str, Any]:
    """Reverse all faces, or an explicit disconnected component, without moving geometry.

    Face-varying primvars and normals follow their corners. Normals that agreed
    with the old winding are negated only on the selected faces.
    """
    import numpy as np
    from pxr import Gf, UsdGeom, Vt

    mesh = UsdGeom.Mesh(mesh_prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
    if not len(counts):
        return {'faces': 0}
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    selected = np.ones(len(counts), dtype=bool)
    if face_indices is not None:
        selected[:] = False
        faces = np.asarray(face_indices, dtype=int)
        if any(isinstance(v, bool) or int(v) != v for v in face_indices):
            raise ValueError('face_indices must contain integers')
        if faces.ndim != 1 or not len(faces) or len(np.unique(faces)) != len(faces) or np.any(faces < 0) or np.any(faces >= len(counts)):
            raise ValueError('face_indices must be unique valid face indices')
        selected[faces] = True
    order = np.concatenate([st + (np.arange(n)[::-1] if flip else np.arange(n))
                            for st, n, flip in zip(starts, counts, selected)])
    pts = np.asarray(mesh.GetPointsAttr().Get(), float)
    # the old winding's face normals (local), to tell whether the authored normals were inside out with it
    f0, f1, f2 = pts[idx[starts]], pts[idx[starts + 1]], pts[idx[starts + 2]]
    wind = np.cross(f1 - f0, f2 - f0)
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(v) for v in idx[order]]))
    for pv in UsdGeom.PrimvarsAPI(mesh_prim).GetPrimvars():
        if pv.GetInterpolation() != UsdGeom.Tokens.faceVarying:
            continue
        if pv.IsIndexed():
            ind = np.asarray(pv.GetIndices(), int)
            pv.SetIndices(Vt.IntArray([int(v) for v in ind[order]]))
        else:
            vals = pv.Get()
            if vals is not None and hasattr(vals, '__len__') and len(vals) == len(order):
                pv.Set(type(vals)([vals[int(i)] for i in order]))
    normals, negated = mesh.GetNormalsAttr(), False
    if normals and normals.HasValue():
        vals = np.asarray(normals.Get(), float)
        interp = mesh.GetNormalsInterpolation()
        if interp == UsdGeom.Tokens.faceVarying and len(vals) == len(order):
            per_face = vals[starts]
            vals = vals[order]
        elif interp == UsdGeom.Tokens.uniform and len(vals) == len(counts):
            per_face = vals
        elif interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(vals) == len(pts):
            per_face = vals[idx[starts]]
        else:
            per_face = None
        if per_face is not None and float(np.sum(np.einsum('ij,ij->i', per_face[selected], wind[selected]))) > 0:
            if interp == UsdGeom.Tokens.faceVarying:
                vals[np.repeat(selected, counts)] *= -1
            elif interp == UsdGeom.Tokens.uniform:
                vals[selected] *= -1
            else:
                changed_vertices = np.unique(idx[np.repeat(selected, counts)])
                unchanged_vertices = np.unique(idx[np.repeat(~selected, counts)])
                if len(np.intersect1d(changed_vertices, unchanged_vertices)):
                    raise ValueError('partial winding repair requires disconnected vertices for vertex normals')
                vals[changed_vertices] *= -1
            negated = True
        normals.Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in vals]))
    return {'faces': int(selected.sum()), 'total_faces': int(len(counts)), 'normals_negated': negated}


def inside_out_parts(stage, root: str, min_top_area_m2: float = 0.01, level_m: float = 0.003) -> List[str]:
    """The collision parts under `root` whose meshes are inside out as PhysX takes them: the near-horizontal faces at
    the part's top level face down (area-weighted) and those at its bottom level face up - kujiale_0125_fix's vanity
    slab, through whose top PhysX let a bottle fall onto its bottom face. A face's side is its winding's; under a
    mirroring transform (a negative determinant) the world-space winding is turned over, but PhysX keeps the faces as
    authored, so the side is turned back (kujiale_0188's cabinet_0013 and kujiale_0251's cabinet_0012 stand at scale
    (-1, 1, 1): they read inside out and were flipped, and the flipped tops let objects through). Parts whose top faces
    cover less than `min_top_area_m2` are skipped."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    faces: Dict[str, list] = {}
    rp = stage.GetPrimAtPath(root)
    if not rp or not rp.IsValid():
        return []
    for prim in Usd.PrimRange(rp):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        part = prim
        while part and part != rp.GetParent() and not part.HasAPI(UsdPhysics.CollisionAPI):
            part = part.GetParent()
        if not part or part == rp.GetParent():
            continue
        m = UsdGeom.Mesh(prim)
        pts, counts = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get()
        if not pts or not counts:
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim), float)
        side = 1.0 if np.linalg.det(M[:3, :3]) >= 0 else -1.0
        w = (np.c_[np.asarray(pts, float), np.ones(len(pts))] @ M)[:, :3]
        idx = np.asarray(m.GetFaceVertexIndicesAttr().Get(), int)
        st = 0
        for n in counts:
            f = w[idx[st:st + n]]
            st += n
            c = np.cross(f[1] - f[0], f[2] - f[0])
            ln = float(np.linalg.norm(c))
            if ln > 1e-12 and abs(c[2]) / ln > 0.9:
                faces.setdefault(str(part.GetPath()), []).append((float(f[:, 2].mean()), side * float(c[2] / ln), ln / 2))
    out = []
    for path, fl in faces.items():
        a = np.asarray(fl, float)
        top, bot = a[:, 0] > a[:, 0].max() - level_m, a[:, 0] < a[:, 0].min() + level_m
        if a[top, 2].sum() < min_top_area_m2:
            continue
        up_top = float((a[top, 2] * (a[top, 1] > 0)).sum() / a[top, 2].sum())
        up_bot = float((a[bot, 2] * (a[bot, 1] > 0)).sum() / a[bot, 2].sum())
        if up_top < 0.5 and up_bot > 0.5:
            out.append(path)
    return out


def apply_mesh_flips(stage, flips: Iterable[Mapping[str, Any]]) -> List[dict]:
    """``scene_edits.mesh_flips``: each ``prim`` (a collision part, `inside_out_parts`) replaced by a copy beside it
    (``<part>_flip``: transform, schemas, collision, materials) with every mesh's winding reversed (`_reverse_winding`),
    the original deactivated. Optional ``face_indices`` selects one disconnected
    component of a single-mesh part, preserving the other components. Returns a
    record per flip."""
    from pxr import Sdf, Usd, UsdGeom

    out = []
    for flip in flips or ():
        part = stage.GetPrimAtPath(flip['prim'])
        if not part or not part.IsValid():
            raise ValueError(f'scene_edits.mesh_flips: no prim {flip.get("prim")}')
        copy_path = Sdf.Path(str(part.GetPath())).GetParentPath().AppendChild(part.GetName() + '_flip')
        _copy_composed(part, stage, copy_path)
        copied_meshes = [q for q in Usd.PrimRange(stage.GetPrimAtPath(copy_path)) if q.IsA(UsdGeom.Mesh)]
        face_indices = flip.get('face_indices')
        if face_indices is not None and len(copied_meshes) != 1:
            raise ValueError('partial mesh_flips requires exactly one mesh in the collision part')
        meshes = [_reverse_winding(q, face_indices) | {'mesh': str(q.GetPath())} for q in copied_meshes]
        stage.OverridePrim(part.GetPath()).SetActive(False)
        rec = {'prim': str(part.GetPath()), 'copy': str(copy_path), 'meshes': meshes}
        if flip.get('reason'):
            rec['reason'] = flip['reason']
        out.append(rec)
    return out


def apply_layout_changes(stage, changes: Iterable[Mapping[str, Any]]) -> List[dict]:
    """Apply requested layout changes (e.g. from the characters manifest) as overlay overrides.

    Accepted entry keys: `prim` (required), and one of `translate_delta` / `delta_xyz` / `offset`
    (world metres, converted into the parent frame) or `translate` (absolute value of the prim's
    existing translate op), optional `yaw_delta_deg`, optional `scale` (absolute value of the prim's
    existing scale op), plus free-form `reason`/`measurement`, which are copied into the record. Uses
    the prim's existing ops (adding ops to a referenced prim raises 'already exists in xformOpOrder')."""
    from pxr import Gf, UsdGeom

    applied = []
    for change in changes or ():
        path = change.get('prim') or change.get('path')
        record = {k: v for k, v in change.items()}
        prim = stage.GetPrimAtPath(path) if path else None
        if prim is None or not prim.IsValid():
            record['applied'] = False
            record['error'] = 'prim not found'
            applied.append(record)
            continue
        xform = UsdGeom.Xformable(prim)
        ops = {op.GetOpName(): op for op in xform.GetOrderedXformOps()}
        delta = change.get('translate_delta') or change.get('delta_xyz') or change.get('offset')
        before = None
        if delta is not None or 'translate' in change:
            op = ops.get('xformOp:translate')
            if op is None:
                record['applied'] = False
                record['error'] = 'no xformOp:translate'
                applied.append(record)
                continue
            before = op.Get()
            if delta is not None:
                local = Gf.Vec3d(*[float(v) for v in (list(delta) + [0.0] * 3)[:3]])
                parent = prim.GetParent()
                if parent and parent.IsValid() and parent.IsA(UsdGeom.Xformable):
                    local = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0).GetInverse().TransformDir(local)
                value = Gf.Vec3d(*[float(before[i]) + float(local[i]) for i in range(3)])
            else:
                value = Gf.Vec3d(*[float(v) for v in change['translate']])
            op.Set(type(before)(value) if before is not None else value)
            record['translate_before'] = [float(v) for v in before]
            record['translate_after'] = [float(v) for v in value]
        if change.get('yaw_delta_deg'):
            op = ops.get('xformOp:orient')
            if op is not None:
                q = op.Get()
                qd = Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary()))
                new = (_yaw_quat(float(change['yaw_delta_deg'])) * qd).GetNormalized()
                op.Set(type(q)(new))
                record['yaw_delta_applied_deg'] = float(change['yaw_delta_deg'])
            else:
                record['yaw_error'] = 'no xformOp:orient'
        if change.get('scale') is not None:
            # (the prim's own scale op, about its own origin - a scene washbasin's is the middle of its box: H08's
            # vessel basins made smaller so the vanity pair stands side by side beside one; each component keeps the
            # sign it had, a mirrored instance stays mirrored - kujiale_0188's cabinet_0013 is at (-1, 1, 1))
            op = ops.get('xformOp:scale')
            if op is None:
                record['applied'] = False
                record['error'] = 'no xformOp:scale'
                applied.append(record)
                continue
            before_s = op.Get()
            op.Set(type(before_s)(Gf.Vec3d(*[math.copysign(float(v), float(b)) for v, b in zip(change['scale'], before_s)])))
            record['scale_before'] = [float(v) for v in before_s]
        record['applied'] = True
        applied.append(record)
    return applied


def absolute_asset_paths(layer) -> List[str]:
    """Absolute paths authored in `layer` (sublayers, references, payloads, asset values)."""
    from pxr import Sdf

    found = [p for p in layer.subLayerPaths if str(p).startswith('/')]

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.PrimSpec):
            for listop_name in ('references', 'payload'):
                if spec.HasInfo(listop_name):
                    listop = spec.GetInfo(listop_name)
                    for item in listop.GetAddedOrExplicitItems():
                        if str(item.assetPath).startswith('/'):
                            found.append(f'{path}: {item.assetPath}')
        elif isinstance(spec, Sdf.AttributeSpec):
            value = spec.default
            items = value if isinstance(value, (list, tuple)) else [value]
            for item in items:
                if isinstance(item, Sdf.AssetPath) and str(item.path).startswith('/'):
                    found.append(f'{path}: {item.path}')

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return found


# ----------------------------------------------------------------------
# audit + verify
# ----------------------------------------------------------------------

def run_audit(stage, config, report: Optional[dict] = None, fix_filter: Optional[Callable[[Any], bool]] = None,
              print_summary: bool = True):
    """Audit -> apply the safe fixes that pass `fix_filter` -> audit again.

    `fix_filter(finding) -> bool` decides which auto-fixes are authored. The kujiale builder only
    lets fixes through that do not move apartment furniture (a re-grounding translate outside the
    episode's own objects would be a layout change, which OBJ.md §6 wants reported first). Fixes
    that are held back are recorded as `proposed_not_applied`."""
    from .scene_audit import apply_fixes, audit, report as format_report

    before = audit(stage, config)
    allowed = [f for f in before if f.fixable and (fix_filter is None or fix_filter(f))]
    held = [f for f in before if f.fixable and fix_filter is not None and not fix_filter(f)]
    applied = apply_fixes(stage, allowed)
    after = audit(stage, config)
    held_paths = {f.prim_path for f in held}
    summary = {
        'findings_before': len(before),
        'fixes_applied': applied,
        'proposed_not_applied': [f.describe() for f in held],
        'remaining_errors': [f.describe() for f in after if f.severity == 'error' and f.prim_path not in held_paths],
        'held_errors': [f.describe() for f in after if f.severity == 'error' and f.prim_path in held_paths],
        'counts_after': {check: sum(1 for f in after if f.check == check) for check in sorted({f.check for f in after})},
    }
    if report is not None:
        report['audit'] = summary
    if print_summary:
        print(format_report(after, limit_per_check=3), flush=True)
        for entry in applied:
            print(f'[audit] fixed {entry["prim"]}: {entry["action"]}', flush=True)
        for text in summary['proposed_not_applied']:
            print(f'[audit] held back (layout change, report first): {text}', flush=True)
    return after


def nested_rigid_bodies(stage) -> List[str]:
    from pxr import Sdf, UsdPhysics

    nested = []
    for body in (p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)):
        parent = body.GetParent()
        while parent and parent.GetPath() != Sdf.Path('/'):
            if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                nested.append(str(body.GetPath()))
                break
            parent = parent.GetParent()
    return nested


def verify_overlay(stage, labels: Optional[Mapping[str, str]] = None, audit_findings=None, objects_root: Optional[str] = None,
                   expect_objects: Sequence[str] = (), expect_appliances: Sequence[str] = (),
                   registry_kwargs: Optional[Mapping[str, Any]] = None, raise_on_error: bool = True) -> dict:
    """The scene-overlay verify shared by every HERA scene builder (`scripts/build_case_scenes.py`
    for rooms 0003/0004 delegates here; its old copy hard-coded `/Root/PhysicsScene` and crashed on
    a scene without it): no active physics scene anywhere, no stale rigid-body flags, no nested
    bodies, every body prepared for contact filtering, every world-anchored joint consistent with
    its body's composed pose, no surviving audit error, labels readable, and (with
    `objects_root`) the expected ids discovered by HERA's own registries. Returns a record
    (`rigid_bodies` lists the body paths); raises `AssertionError` listing every problem when
    `raise_on_error`."""
    from pxr import UsdPhysics

    from evaluation_benchmarks.manipulation.semantics import find_semantic_class

    problems: List[str] = []
    record: Dict[str, Any] = {}
    scenes = active_physics_scenes(stage)
    record['active_physics_scenes'] = scenes
    if scenes:
        problems.append(f'active physics scenes in the scene (the runner provides /physicsScene): {scenes}')
    anchors = world_anchored_joint_errors(stage, '/')
    record['world_anchored_joint_errors'] = anchors
    if anchors:
        problems.append(f'world-anchored joints do not match their body pose (PhysX would move the base): {anchors[:5]}')
    stale = dangling_rigid_bodies(stage)
    record['stale_rigid_body_flags'] = len(stale)
    if stale:
        problems.append(f'{len(stale)} prims without RigidBodyAPI report rigidBodyEnabled=true: {stale[:5]}')
    nested = nested_rigid_bodies(stage)
    if nested:
        problems.append(f'nested rigid bodies: {nested[:5]}')
    bodies = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    record['rigid_bodies'] = bodies
    unprepared = [b for b in bodies if not stage.GetPrimAtPath(b).HasAPI(UsdPhysics.FilteredPairsAPI)]
    if unprepared:
        problems.append(f'bodies without the contact-filter schema: {unprepared[:5]}')
    if audit_findings is not None:
        unfixed = [f.describe() for f in audit_findings if f.severity == 'error']
        record['audit_errors'] = unfixed
        if unfixed:
            problems.append(f'{len(unfixed)} scene-audit errors survived: {unfixed[:5]}')
    unreadable = {}
    for path, label in (labels or {}).items():
        prim = stage.GetPrimAtPath(path)
        got = find_semantic_class(prim) if prim and prim.IsValid() else None
        if got != label:
            unreadable[path] = {'expected': label, 'got': got}
    record['labels_checked'] = len(labels or {})
    if unreadable:
        problems.append(f'labels not readable: {unreadable}')
    if objects_root:
        from evaluation_benchmarks.manipulation.articulation import ApplianceRegistry
        from evaluation_benchmarks.manipulation.semantics import ObjectRegistry

        registry = ObjectRegistry(stage, objects_root, **dict(registry_kwargs or {}))
        appliances = ApplianceRegistry(stage, objects_root)
        record['object_registry'] = {oid: {'class': o.semantic_class, 'body': o.body_path, 'articulated': o.articulated,
                                           'pickable': o.pickable, 'carry_mode': o.carry_mode}
                                     for oid, o in registry.objects.items()}
        record['appliance_registry'] = {aid: {'class': a.semantic_class, 'joint': a.joint_path, 'type': a.joint_type,
                                              'limits': [a.lower_limit, a.upper_limit], 'closed': a.closed_position,
                                              'open': a.open_position, 'handle': a.handle_path}
                                        for aid, a in appliances.objects.items()}
        missing_objects = [oid for oid in expect_objects if oid not in registry.objects]
        missing_appliances = [aid for aid in expect_appliances if aid not in appliances.objects]
        if missing_objects:
            problems.append(f'ObjectRegistry does not find {missing_objects}')
        if missing_appliances:
            problems.append(f'ApplianceRegistry does not find {missing_appliances}')
    record['problems'] = problems
    if problems and raise_on_error:
        raise AssertionError('overlay verification failed:\n  ' + '\n  '.join(problems))
    return record


# ----------------------------------------------------------------------
# episode configuration: loading and JSON-schema-like validation
# ----------------------------------------------------------------------

_NUMBER = (int, float)

XY = {'type': 'list', 'len': 2, 'items': {'type': 'number'}}
XYZ = {'type': 'list', 'len': 3, 'items': {'type': 'number'}}
POLYLINE = {'type': 'list', 'min_items': 2, 'items': XY}
ZONE = {'type': 'dict', 'one_of_keys': ('aabb', 'polygon', 'circle'),
        'properties': {'aabb': {'type': 'list', 'len': 2, 'items': XY},
                       'polygon': {'type': 'list', 'min_items': 3, 'items': XY},
                       'circle': {'type': 'dict', 'required': ('center', 'radius'),
                                  'properties': {'center': XY, 'radius': {'type': 'number', 'min': 0}}},
                       'z_range': {'type': 'list', 'len': 2, 'items': {'type': 'number'}}}}
SEAT = {'type': 'dict', 'required': ('xy', 'yaw_deg', 'height', 'approach_xy', 'exit_xy'),
        'properties': {'xy': XY, 'yaw_deg': {'type': 'number'}, 'height': {'type': 'number', 'min': 0},
                       'approach_xy': XY, 'exit_xy': XY, 'prim': {'type': 'str'}}}
UTTERANCE = {'type': 'dict', 'required': ('speaker',),
             'properties': {'speaker': {'type': 'str'}, 'source': {'type': 'str'}, 'text': {'type': 'str'},
                            'kind': {'type': 'str'}}}
PROFILE_ENTRY = {'type': 'dict', 'required': ('trigger', 'delay_s', 'enabled', 'once'),
                 'properties': {'trigger': {'type': 'str'}, 'delay_s': {'type': 'number', 'min': 0},
                                'enabled': {'type': 'bool'}, 'once': {'type': 'bool'},
                                'requires_range': {'type': 'bool'}, 'order': {'type': 'number'}}}
EPISODE_SCHEMA = {
    'type': 'dict',
    'required': ('episode', 'scene', 'script', 'objects_root', 'anchors', 'placements', 'markers', 'zones', 'seats',
                 'characters', 'routes', 'dialogue', 'social', 'tasks', 'calibration', 'transport_mode', 'robot'),
    'properties': {
        'episode': {'type': 'str'}, 'scene': {'type': 'str'}, 'script': {'type': 'str'},
        'objects_root': {'type': 'str'},
        'anchors': {'type': 'dict', 'values': {'type': ('str', 'dict')}},
        'placements': {'type': 'dict', 'values': {'type': 'dict', 'one_of_keys': ('xyz', 'slot'),
                                                  'properties': {'xyz': XYZ, 'yaw_deg': {'type': 'number'},
                                                                 'slot': {'type': 'str'}}}},
        'markers': {'type': 'dict', 'values': {'type': 'dict'}},
        'zones': {'type': 'dict', 'values': {'type': 'dict'}},
        'seats': {'type': 'dict', 'values': SEAT},
        'characters': {'type': 'dict', 'values': {'type': 'dict', 'required': ('asset', 'initial'),
                                                  'properties': {'asset': {'type': 'str'},
                                                                 'initial': {'type': 'dict'}}}},
        'routes': {'type': 'dict', 'values': {'type': ('list', 'dict')}},
        'dialogue': {'type': 'dict', 'required': ('conversation_range_m', 'door_session_s', 'knock_duration_s',
                                                  'utterances', 'extra_utterances', 'profiles'),
                     'properties': {'conversation_range_m': {'type': 'number', 'min': 0},
                                    'door_session_s': {'type': 'number', 'min': 0},
                                    'knock_duration_s': {'type': 'number', 'min': 0},
                                    'utterances': {'type': 'dict', 'values': UTTERANCE},
                                    'extra_utterances': {'type': 'dict', 'values': UTTERANCE},
                                    'profiles': {'type': 'dict', 'values': {'type': 'dict'}}}},
        'social': {'type': 'dict', 'required': ('knock_zone', 'facing_tolerance_deg', 'max_speed_mps', 'max_yaw_rate'),
                   'properties': {'knock_zone': {'type': 'str'}, 'facing_tolerance_deg': {'type': 'number', 'min': 0},
                                  'max_speed_mps': {'type': 'number', 'min': 0}, 'max_yaw_rate': {'type': 'number', 'min': 0}}},
        'tasks': {'type': 'dict', 'required': ('priority',)},
        'calibration': {'type': 'dict', 'required': ('p2_speed_mps', 'door_close_deg_per_s',
                                                     'fallback_child_move_s', 'horizon_s')},
        'transport_mode': {'type': 'str', 'enum': ('physical',)},
        'robot': {'type': 'dict', 'required': ('embodiment', 'start')},
    },
}


def _type_ok(value, type_name) -> bool:
    names = type_name if isinstance(type_name, tuple) else (type_name,)
    for name in names:
        if name == 'number' and isinstance(value, _NUMBER) and not isinstance(value, bool):
            return True
        if name == 'str' and isinstance(value, str):
            return True
        if name == 'bool' and isinstance(value, bool):
            return True
        if name == 'dict' and isinstance(value, dict):
            return True
        if name == 'list' and isinstance(value, list):
            return True
    return False


def validate_schema(value, schema: Mapping[str, Any], path: str = '$', errors: Optional[List[str]] = None) -> List[str]:
    """Tiny JSON-schema subset: type, required, properties, values (dict values), items, len,
    min_items, min, enum, one_of_keys. Unknown keys are allowed (configs grow)."""
    errors = [] if errors is None else errors
    type_name = schema.get('type')
    if type_name and not _type_ok(value, type_name):
        errors.append(f'{path}: expected {type_name}, got {type(value).__name__}')
        return errors
    if 'enum' in schema and value not in schema['enum']:
        errors.append(f'{path}: {value!r} not in {list(schema["enum"])}')
    if 'min' in schema and isinstance(value, _NUMBER) and value < schema['min']:
        errors.append(f'{path}: {value} < {schema["min"]}')
    if isinstance(value, list):
        if 'len' in schema and len(value) != schema['len']:
            errors.append(f'{path}: expected {schema["len"]} items, got {len(value)}')
        if 'min_items' in schema and len(value) < schema['min_items']:
            errors.append(f'{path}: expected >= {schema["min_items"]} items, got {len(value)}')
        if 'items' in schema:
            for i, item in enumerate(value):
                validate_schema(item, schema['items'], f'{path}[{i}]', errors)
    if isinstance(value, dict):
        for key in schema.get('required', ()):
            if key not in value:
                errors.append(f'{path}: missing required key {key!r}')
        if 'one_of_keys' in schema and not any(k in value for k in schema['one_of_keys']):
            errors.append(f'{path}: needs one of {list(schema["one_of_keys"])}')
        for key, sub in schema.get('properties', {}).items():
            if key in value:
                validate_schema(value[key], sub, f'{path}.{key}', errors)
        if 'values' in schema:
            for key, item in value.items():
                if str(key).startswith('_'):
                    continue  # comments / notes
                validate_schema(item, schema['values'], f'{path}.{key}', errors)
    return errors


def _entries(mapping):
    """(key, value) pairs of a config dict without the '_note'-style comment keys."""
    return [(k, v) for k, v in mapping.items() if not str(k).startswith('_')]


def load_episode_config(path) -> dict:
    return json.loads(Path(path).read_text())


def validate_episode_config(cfg: Mapping[str, Any], json_dir=None, require_scene: bool = False,
                            scene_dir=None) -> List[str]:
    """Schema check plus the cross-references a consumer would otherwise trip over at runtime:
    every zone parses with `scenario.geometry.Zone.from_config`, seats/routes/markers named by
    characters, profiles and tasks exist, the task priority list names the tasks, utterance ids in
    profiles are declared, relative files exist (when `json_dir`, the JSON file's directory, is
    given; the built scene only with `require_scene`). `scene_dir` is where `scene` / `base_scene`
    resolve (default: the HERA scene of the JSON's folder, `assets.episode_scene_dir`). Returns the list
    of problems (empty = valid)."""
    errors = validate_schema(cfg, EPISODE_SCHEMA)
    if errors:
        return errors
    from evaluation_benchmarks.scenario.geometry import Zone

    for name, zone in cfg['zones'].items():
        if name.startswith('_'):
            continue
        if name == 'rooms':
            for room, rz in zone.items():
                if room.startswith('_'):
                    continue
                try:
                    Zone.from_config(rz, name=room)
                except Exception as exc:  # noqa: BLE001 - report every bad zone
                    errors.append(f'$.zones.rooms.{room}: {exc}')
            continue
        validate_schema(zone, ZONE, f'$.zones.{name}', errors)
        try:
            Zone.from_config(zone, name=name)
        except Exception as exc:  # noqa: BLE001
            errors.append(f'$.zones.{name}: {exc}')
    seats = cfg['seats']
    markers = cfg['markers']
    routes = cfg['routes']
    for cid, char in cfg['characters'].items():
        if cid.startswith('_'):
            continue
        initial = char['initial']
        if 'seat' in initial and initial['seat'] not in seats:
            errors.append(f'$.characters.{cid}.initial.seat: unknown seat {initial["seat"]!r}')
        if 'seat' not in initial and 'xy' not in initial and 'marker' not in initial:
            errors.append(f'$.characters.{cid}.initial: needs seat, xy or marker')
        if 'marker' in initial and initial['marker'] not in markers:
            errors.append(f'$.characters.{cid}.initial.marker: unknown marker {initial["marker"]!r}')
        for key in ('final_seat',):
            if key in char and char[key] not in seats:
                errors.append(f'$.characters.{cid}.{key}: unknown seat {char[key]!r}')
        for key in ('route', 'routes'):
            names = char.get(key)
            for route in ([names] if isinstance(names, str) else (names or [])):
                if route not in routes:
                    errors.append(f'$.characters.{cid}.{key}: unknown route {route!r}')
    for name, route in routes.items():
        if name.startswith('_'):
            continue
        points = route['waypoints'] if isinstance(route, dict) else route
        validate_schema(points, POLYLINE, f'$.routes.{name}', errors)
    dialogue = cfg['dialogue']
    utterance_ids = set(dialogue['utterances']) | set(dialogue['extra_utterances'])
    for profile, entries in dialogue['profiles'].items():
        if profile.startswith('_'):
            continue
        for uid, entry in entries.items():
            if uid.startswith('_'):
                continue
            if uid not in utterance_ids:
                errors.append(f'$.dialogue.profiles.{profile}: unknown utterance {uid!r}')
            validate_schema(entry, PROFILE_ENTRY, f'$.dialogue.profiles.{profile}.{uid}', errors)
            trigger = entry.get('trigger', '')
            if isinstance(trigger, str) and trigger.startswith('after:') and trigger[6:] not in utterance_ids:
                errors.append(f'$.dialogue.profiles.{profile}.{uid}.trigger: unknown utterance {trigger[6:]!r}')
    for required in ('default', 'child_first', 'child_late'):
        if required not in dialogue['profiles']:
            errors.append(f'$.dialogue.profiles: missing profile {required!r}')
    tasks = {k: v for k, v in cfg['tasks'].items() if k != 'priority' and not k.startswith('_')}
    for tid, task in tasks.items():
        if not isinstance(task, dict):
            errors.append(f'$.tasks.{tid}: expected dict, got {type(task).__name__}')
    tasks = {k: v for k, v in tasks.items() if isinstance(v, dict)}
    priority = cfg['tasks']['priority']
    if sorted(priority) != sorted(tasks):
        errors.append(f'$.tasks.priority: {priority} does not list exactly the tasks {sorted(tasks)}')
    for tid, task in tasks.items():
        issued = task.get('issued_by')
        if issued is not None and issued not in utterance_ids:
            errors.append(f'$.tasks.{tid}.issued_by: unknown utterance {issued!r}')
        zone = (task.get('goal') or {}).get('zone')
        if zone is not None and zone not in cfg['zones']:
            errors.append(f'$.tasks.{tid}.goal.zone: unknown zone {zone!r}')
    social_zone = cfg['social']['knock_zone']
    if social_zone not in cfg['zones']:
        errors.append(f'$.social.knock_zone: unknown zone {social_zone!r}')
    start = cfg['robot']['start']
    if isinstance(start, str) and start not in markers:
        errors.append(f'$.robot.start: unknown marker {start!r}')
    for pid, placement in _entries(cfg['placements']):
        slot = placement.get('slot')
        if slot is not None and '.' not in slot:
            errors.append(f'$.placements.{pid}.slot: expected "<asset_id>.<SlotName>", got {slot!r}')
    # eval-modes blocks (social.modes / gestures / auto_ack, latches, and what other streams register)
    from evaluation_benchmarks.scenario.modes import validate_eval_modes

    errors.extend(validate_eval_modes(cfg))
    if json_dir is not None:
        # DESIGN §4 path convention: `script` is relative to the JSON file's directory; `scene`,
        # `base_scene` and asset paths are relative to the HERA scene folder of the JSON's scene
        # (`<repo>/scenes/<scene_id>/episodes/` -> `assets.hera_scene_dir(<scene_id>)`).
        from . import assets

        json_dir = Path(json_dir)
        # (the scene is named by the folder holding episodes/, whatever the JSON's file name)
        scene_dir = Path(scene_dir) if scene_dir is not None else assets.episode_scene_dir(json_dir / 'episode.json')
        if not (json_dir / cfg['script']).exists():
            errors.append(f'$.script: {cfg["script"]} does not exist relative to {json_dir}')
        checks = [('base_scene', cfg.get('base_scene'))] + ([('scene', cfg['scene'])] if require_scene else [])
        for key, rel in checks:
            if rel and not (scene_dir / rel).exists():
                errors.append(f'$.{key}: {rel} does not exist relative to {scene_dir}')
    return errors


# ----------------------------------------------------------------------
# pure-geometry preflight tools (numpy + cv2, no simulator)
# ----------------------------------------------------------------------
# `scripts/preflight_kujiale0228.py` uses these to test a robot footprint and reach against the
# composed scene before any simulation (OBJ.md §6: "The floor plan alone is not a feasibility
# test"). They work on world-space triangles of the composed stage, so an override layer's new
# door, vanity or props count as obstacles exactly where they were placed.

_BOX_TRIS = ((0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3))


def _box_triangles(lo, hi, matrix):
    import numpy as np

    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)
    world = np.c_[corners, np.ones(8)] @ np.asarray(matrix, dtype=float)
    return world[:, :3][np.array(_BOX_TRIS)]


def extract_world_triangles(stage, roots: Sequence[str] = ('/Root',), exclude: Sequence[str] = (),
                            group_depth: int = 4, include_collision_prims: bool = True,
                            purposes: Sequence[str] = ('default', 'render'),
                            honor_disabled_colliders: bool = True) -> Dict[str, Any]:
    """World-space triangles (float32, (N, 3, 3)) of the composed stage, grouped by prim-path
    prefix (`group_depth` path components, e.g. /Root/Meshes/<room>/<object>).

    Meshes of the listed purposes that are visible, plus every collision Gprim of any purpose
    (a new asset's invisible guide colliders are real obstacles; the base scene's colliders are
    its visual meshes). A prim whose own CollisionAPI has physics:collisionEnabled=false is not an
    obstacle (PhysX ignores it), visible or not, unless `honor_disabled_colliders=False` (visual-only
    callers such as lighting, which keep the previous behaviour). Cube/Cylinder/Capsule/Sphere colliders are represented by their local
    extent box. Also returns `bodies` = group path -> rigid body owning each triangle chunk, so
    articulated parts can be moved to another joint position (`move_joint_body`)."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    groups: Dict[str, List] = {}
    owners: Dict[str, List] = {}
    purpose_set = set(purposes)

    def excluded(path: str) -> bool:
        return any(path == e or path.startswith(e.rstrip('/') + '/') for e in exclude)

    def owner_body(prim):
        p = prim
        while p and p.IsValid() and str(p.GetPath()) != '/':
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                return str(p.GetPath())
            p = p.GetParent()
        return ''

    for root in roots:
        base = stage.GetPrimAtPath(root)
        if not base or not base.IsValid():
            continue
        iterator = iter(Usd.PrimRange(base))
        for prim in iterator:
            path = str(prim.GetPath())
            if excluded(path):
                iterator.PruneChildren()
                continue
            if not prim.IsA(UsdGeom.Gprim):
                continue
            collider = prim.HasAPI(UsdPhysics.CollisionAPI)
            if (honor_disabled_colliders and collider
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False):
                continue  # Native PhysX ignores it; offline screens must match.
            imageable = UsdGeom.Imageable(prim)
            visible = imageable.ComputeVisibility() != UsdGeom.Tokens.invisible
            purpose = imageable.ComputePurpose()
            if not ((visible and purpose in purpose_set) or (include_collision_prims and collider)):
                continue
            matrix = cache.GetLocalToWorldTransform(prim)
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                points = mesh.GetPointsAttr().Get()
                counts = mesh.GetFaceVertexCountsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                if not points or not counts or not indices:
                    continue
                pts = np.asarray(points, dtype=np.float64)
                world = (np.c_[pts, np.ones(len(pts))] @ np.asarray(matrix, dtype=np.float64))[:, :3]
                fvc = np.asarray(counts)
                fvi = np.asarray(indices)
                starts = np.r_[0, np.cumsum(fvc)[:-1]]
                tris = []
                for n in np.unique(fvc):
                    if n < 3:
                        continue
                    s = starts[fvc == n]
                    for k in range(1, n - 1):
                        tris.append(np.stack([fvi[s], fvi[s + k], fvi[s + k + 1]], 1))
                if not tris:
                    continue
                tri = world[np.concatenate(tris)].astype(np.float32)
            else:
                boundable = UsdGeom.Boundable(prim)
                extent = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default())
                if extent is None or len(extent) != 2:
                    extent = boundable.GetExtentAttr().Get()
                if extent is None or len(extent) != 2:
                    continue
                tri = _box_triangles(extent[0], extent[1], matrix).astype(np.float32)
            parts = path.split('/')
            key = '/'.join(parts[:group_depth + 1]) if len(parts) > group_depth else path
            groups.setdefault(key, []).append(tri)
            owners.setdefault(key, []).append((owner_body(prim), len(tri)))
    out = {'groups': {k: np.concatenate(v) for k, v in groups.items()}, 'owners': {}}
    for key, chunks in owners.items():
        names = sorted({body for body, _ in chunks})
        index = {name: i for i, name in enumerate(names)}
        out['owners'][key] = (tuple(names), np.concatenate([np.full(n, index[body], np.int32) for body, n in chunks]))
    return out


def move_joint_body(stage, triangles: Dict[str, Any], joint_path: str, delta: float) -> Dict[str, Any]:
    """Return a copy of `triangles` with the moving body of `joint_path` (body1 and its subtree)
    moved by `delta` joint units (degrees about the joint axis for a revolute joint, metres along
    it for a prismatic one). The axis and anchor follow the joint frame on body1, the convention of
    `ApplianceRegistry.joint_position`; compute `delta = target - registry.joint_position(id)`."""
    import numpy as np
    from pxr import Gf, UsdPhysics

    from evaluation_benchmarks.manipulation.semantics import world_transform

    prim = stage.GetPrimAtPath(joint_path)
    joint = UsdPhysics.Joint(prim)
    revolute = prim.IsA(UsdPhysics.RevoluteJoint)
    typed = (UsdPhysics.RevoluteJoint if revolute else UsdPhysics.PrismaticJoint)(prim)
    body1 = str(joint.GetBody1Rel().GetTargets()[0])
    axis_name = str(typed.GetAxisAttr().Get() or 'Z').upper()
    axis_local = {'X': Gf.Vec3d(1, 0, 0), 'Y': Gf.Vec3d(0, 1, 0), 'Z': Gf.Vec3d(0, 0, 1)}[axis_name]
    m1 = world_transform(stage.GetPrimAtPath(body1))
    r1 = Gf.Transform(m1).GetRotation().GetQuat() * Gf.Quatd(joint.GetLocalRot1Attr().Get() or Gf.Quatf(1, 0, 0, 0))
    anchor = m1.Transform(Gf.Vec3d(joint.GetLocalPos1Attr().Get() or Gf.Vec3f(0, 0, 0)))
    axis = Gf.Rotation(r1).TransformDir(axis_local)
    axis = np.array([axis[0], axis[1], axis[2]], dtype=float)
    axis /= np.linalg.norm(axis)
    anchor = np.array([anchor[0], anchor[1], anchor[2]], dtype=float)
    out = {'groups': dict(triangles['groups']), 'owners': dict(triangles['owners']),
           'moved': {'joint': joint_path, 'body': body1, 'delta': float(delta), 'axis_world': axis.tolist(),
                     'anchor_world': anchor.tolist()}}
    for key, tris in triangles['groups'].items():
        names, index = triangles['owners'][key]
        hits = [i for i, name in enumerate(names) if name == body1 or name.startswith(body1 + '/')]
        if not hits:
            continue
        mask = np.isin(index, hits)
        if not mask.any():
            continue
        moved = tris.astype(np.float64).copy()
        pts = moved[mask].reshape(-1, 3)
        if revolute:
            angle = math.radians(float(delta))
            rel = pts - anchor
            cos, sin = math.cos(angle), math.sin(angle)
            pts = rel * cos + np.cross(axis, rel) * sin + np.outer(rel @ axis, axis) * (1 - cos) + anchor
        else:
            pts = pts + axis * float(delta)
        moved[mask] = pts.reshape(-1, 3, 3)
        out['groups'][key] = moved.astype(np.float32)
    return out


class BandRaster:
    """2-D occupancy of everything between two heights, on a regular grid (default 1 cm).

    `occupancy[i, j]` (row = y, column = x) is 1 where any triangle has geometry in [z_lo, z_hi];
    `clearance` is the metric distance from each free cell to the nearest occupied cell.
    Triangles straddling the band are clipped to it exactly (convex hull of the in-band vertices
    and the edge/plane intersections), so a wall is a line and a table top an area."""

    SHIFT = 4

    def __init__(self, x0, y0, x1, y1, resolution=0.01):
        self.x0, self.y0, self.res = float(x0), float(y0), float(resolution)
        self.nx = int(math.ceil((x1 - x0) / resolution))
        self.ny = int(math.ceil((y1 - y0) / resolution))
        import numpy as np

        self.occupancy = np.zeros((self.ny, self.nx), np.uint8)
        self.clearance = None

    def _cv(self, xy):
        import numpy as np

        scale = (1 << self.SHIFT) / self.res
        q = np.empty(xy.shape, dtype=np.int32)
        q[..., 0] = np.round((xy[..., 0] - self.x0) * scale)
        q[..., 1] = np.round((xy[..., 1] - self.y0) * scale)
        return q

    def cell(self, x, y):
        return int((y - self.y0) / self.res), int((x - self.x0) / self.res)

    def world(self, i, j):
        return self.x0 + (j + 0.5) * self.res, self.y0 + (i + 0.5) * self.res

    @staticmethod
    def clip_to_band(tris, z_lo, z_hi):
        """XY outlines (N, 9, 2) of the in-band part of each triangle (ordered convex polygons,
        padded by repetition) for the triangles that touch the band."""
        import numpy as np

        tris = np.asarray(tris, dtype=np.float64)
        z = tris[:, :, 2]
        touch = (z.max(1) >= z_lo) & (z.min(1) <= z_hi)
        t = tris[touch]
        if len(t) == 0:
            return np.zeros((0, 9, 2))
        cand = np.zeros((len(t), 9, 2))
        valid = np.zeros((len(t), 9), bool)
        zz = t[:, :, 2]
        inside = (zz >= z_lo) & (zz <= z_hi)
        cand[:, :3] = t[:, :, :2]
        valid[:, :3] = inside
        k = 3
        for a, b in ((0, 1), (1, 2), (2, 0)):
            za, zb = zz[:, a], zz[:, b]
            for plane in (z_lo, z_hi):
                crosses = (za - plane) * (zb - plane) < 0
                with np.errstate(divide='ignore', invalid='ignore'):
                    s = np.where(crosses, (plane - za) / np.where(crosses, zb - za, 1.0), 0.0)
                p = t[:, a, :2] + s[:, None] * (t[:, b, :2] - t[:, a, :2])
                cand[:, k] = np.where(crosses[:, None], p, 0.0)
                valid[:, k] = crosses
                k += 1
        count = valid.sum(1)
        keep = count > 0
        cand, valid = cand[keep], valid[keep]
        centroid = (cand * valid[:, :, None]).sum(1) / valid.sum(1)[:, None]
        cand = np.where(valid[:, :, None], cand, centroid[:, None, :])
        # invalid points collapse onto the centroid; order by angle (convex projection)
        ang = np.arctan2(cand[:, :, 1] - centroid[:, None, 1], cand[:, :, 0] - centroid[:, None, 0])
        ang = np.where(valid, ang, 10.0)
        order = np.argsort(ang, axis=1)
        cand = np.take_along_axis(cand, order[:, :, None], axis=1)
        valid = np.take_along_axis(valid, order, axis=1)
        # pad invalid tail with the last valid point
        last = (valid.sum(1) - 1)
        idx = np.minimum(np.arange(9)[None, :], last[:, None])
        return np.take_along_axis(cand, idx[:, :, None], axis=1)

    #: triangles clipped at a time: clip_to_band's temporaries take ~0.6 kB per triangle (a whole big flat at once,
    #: E06@kujiale_0120's, went past 11 GB)
    CLIP_CHUNK = 500000

    def add_triangles(self, tris, z_lo, z_hi, value=1):
        import cv2
        import numpy as np

        xmin, xmax = self.x0, self.x0 + self.nx * self.res
        ymin, ymax = self.y0, self.y0 + self.ny * self.res
        tris = np.asarray(tris)
        if len(tris) == 0:
            return 0
        qs = []
        for c0 in range(0, len(tris), self.CLIP_CHUNK):
            part_tris = tris[c0:c0 + self.CLIP_CHUNK]
            xy = part_tris[:, :, :2]
            z = part_tris[:, :, 2]
            m = (xy[:, :, 0].max(1) >= xmin) & (xy[:, :, 0].min(1) <= xmax) & \
                (xy[:, :, 1].max(1) >= ymin) & (xy[:, :, 1].min(1) <= ymax) & (z.max(1) >= z_lo) & (z.min(1) <= z_hi)
            polys = self.clip_to_band(part_tris[m], z_lo, z_hi)
            if len(polys):
                qs.append(self._cv(polys).reshape(-1, 9, 1, 2))
        if not qs:
            return 0
        # filled in the same groups as unchunked (one fillPoly call fills overlapping outlines even-odd)
        q = np.concatenate(qs) if len(qs) > 1 else qs[0]
        chunk = 200000
        for s in range(0, len(q), chunk):
            part = list(q[s:s + chunk])
            cv2.fillPoly(self.occupancy, part, value, cv2.LINE_8, self.SHIFT)
            cv2.polylines(self.occupancy, part, True, value, 1, cv2.LINE_8, self.SHIFT)
        self.clearance = None
        return len(q)

    def add_polygon(self, xy, value=1):
        import cv2
        import numpy as np

        q = self._cv(np.asarray(xy, dtype=float)).reshape(1, -1, 1, 2)
        cv2.fillPoly(self.occupancy, list(q), value, cv2.LINE_8, self.SHIFT)
        cv2.polylines(self.occupancy, list(q), True, value, 1, cv2.LINE_8, self.SHIFT)
        self.clearance = None

    def compute_clearance(self):
        import cv2
        import numpy as np

        free = (self.occupancy == 0).astype(np.uint8)
        self.clearance = cv2.distanceTransform(free, cv2.DIST_L2, 5).astype(np.float32) * self.res
        return self.clearance

    def polygon_mask(self, xy):
        """Cells covered by a world polygon, as (rows, cols) index arrays."""
        import cv2
        import numpy as np

        xy = np.asarray(xy, dtype=float)
        lo_i, lo_j = self.cell(xy[:, 0].min(), xy[:, 1].min())
        hi_i, hi_j = self.cell(xy[:, 0].max(), xy[:, 1].max())
        lo_i, lo_j = max(lo_i - 1, 0), max(lo_j - 1, 0)
        hi_i, hi_j = min(hi_i + 2, self.ny), min(hi_j + 2, self.nx)
        if hi_i <= lo_i or hi_j <= lo_j:
            return np.zeros(0, int), np.zeros(0, int)
        window = np.zeros((hi_i - lo_i, hi_j - lo_j), np.uint8)
        shifted = xy - [self.x0 + lo_j * self.res, self.y0 + lo_i * self.res]
        scale = (1 << self.SHIFT) / self.res
        q = np.round(shifted * scale).astype(np.int32).reshape(1, -1, 1, 2)
        cv2.fillPoly(window, list(q), 1, cv2.LINE_8, self.SHIFT)
        rows, cols = np.nonzero(window)
        return rows + lo_i, cols + lo_j

    def polygon_clearance(self, xy) -> float:
        """Minimum clearance over the cells of a world polygon (0 when it overlaps an obstacle;
        negative infinity when it leaves the raster)."""
        import numpy as np

        if self.clearance is None:
            self.compute_clearance()
        rows, cols = self.polygon_mask(xy)
        if len(rows) == 0:
            return float('-inf')
        return float(self.clearance[rows, cols].min())

    def polygon_hits(self, xy) -> int:
        rows, cols = self.polygon_mask(xy)
        return int(self.occupancy[rows, cols].sum()) if len(rows) else 0


def ray_first_hit(triangles, origin, target, eps: float = 1e-9):
    """First intersection of the segment origin->target with `triangles` ((N,3,3) world, any
    grouping), Moller-Trumbore, vectorised. Returns (t in [0,1] along the segment, index) or
    (None, None)."""
    import numpy as np

    tris = np.asarray(triangles, dtype=np.float64)
    if len(tris) == 0:
        return None, None
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(target, dtype=np.float64) - o
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(d, e2)
    det = np.einsum('ij,ij->i', e1, p)
    ok = np.abs(det) > eps
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - v0
    u = np.einsum('ij,ij->i', s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum('ij,ij->i', e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < 1 - 1e-6)
    if not hit.any():
        return None, None
    idx = np.nonzero(hit)[0]
    best = idx[np.argmin(t[idx])]
    return float(t[best]), int(best)


class FootprintPlanner:
    """Diff-drive route planner for a rectangular robot footprint on a `BandRaster`.

    State lattice: cells of `cell_m` (default 4 cm) x 16 headings (the directions of the grid
    moves (1,0), (2,1), (1,1), (1,2), ... so a forward move lands exactly on a cell). Moves:
    forward, backward (cost x `reverse_cost`), and an in-place turn to the neighbouring heading
    (cost `turn_cost_per_rad` per radian; valid only if the footprint is free at every 5 deg in
    between). A state is free when the footprint, with origin at the cell centre and that
    heading, keeps `margin_m` from every obstacle cell; moves are checked every raster cell.
    Collision slices are the obstacle raster correlated with the rasterised footprint
    (`cv2.filter2D`), so the test is exact to the raster resolution.

    `route(start, goal)` returns simplified waypoints (straight forward/backward segments with
    in-place turns between them), the per-segment direction and the lattice cost. Works for any
    rectangular or polygonal footprint given in the base frame (x forward, y left, origin = the
    rotation centre): the Stretch base turns about its wheel axle, 0.114 m ahead of the centre
    of its box, which is why a disc-robot route does not transfer (research/scene.md §6 routes
    were planned for a disc)."""

    DIRECTIONS = [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1),
                  (-1, 0), (-2, -1), (-1, -1), (-1, -2), (0, -1), (1, -2), (1, -1), (2, -1)]

    def __init__(self, raster, footprint_xy, margin_m=0.02, cell_m=0.04, raster_step_m=0.02,
                 turn_cost_per_rad=0.25, reverse_cost=2.0, extra_obstacles=()):
        import cv2
        import numpy as np

        self.raster = raster
        self.footprint = np.asarray(footprint_xy, float)
        self.margin = float(margin_m)
        self.cell = float(cell_m)
        self.step = float(raster_step_m)
        self.turn_cost = float(turn_cost_per_rad)
        self.reverse_cost = float(reverse_cost)
        if raster.clearance is None:
            raster.compute_clearance()
        # Zero margin removes the safety buffer, never the solid obstacles.
        # Occupied cells have zero clearance and would disappear under `< 0`.
        obstacle = ((raster.occupancy != 0) | (raster.clearance < self.margin)).astype(np.uint8)
        for poly in extra_obstacles:
            extra = np.zeros_like(obstacle)
            q = raster._cv(np.asarray(poly, float)).reshape(1, -1, 1, 2)
            cv2.fillPoly(extra, list(q), 1, cv2.LINE_8, raster.SHIFT)
            obstacle |= extra
        f = max(1, int(round(self.step / raster.res)))
        ny, nx = obstacle.shape[0] // f, obstacle.shape[1] // f
        self.obstacle = obstacle[:ny * f, :nx * f].reshape(ny, f, nx, f).max(axis=(1, 3)).astype(np.float32)
        self.ny, self.nx = ny, nx
        self.headings = [math.atan2(d[1], d[0]) for d in self.DIRECTIONS]
        self._slices = {}
        # lattice geometry
        self.k = max(1, int(round(self.cell / self.step)))       # raster cells per lattice cell
        self.ci = ny // self.k
        self.cj = nx // self.k
        self._graph = None

    # ------------------------------------------------------------ collision slices
    def slice_for(self, angle):
        """Blocked map (raster-step grid) for the footprint at `angle` (rad), cached per 1 deg."""
        import cv2
        import numpy as np

        key = int(round(math.degrees(angle))) % 360
        if key in self._slices:
            return self._slices[key]
        a = math.radians(key)
        c, s = math.cos(a), math.sin(a)
        pts = self.footprint @ np.array([[c, s], [-s, c]])
        r = int(math.ceil(np.abs(pts).max() / self.step)) + 1
        kernel = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        q = np.round((pts / self.step + r) * 16).astype(np.int32).reshape(1, -1, 1, 2)
        cv2.fillPoly(kernel, list(q), 1, cv2.LINE_8, 4)
        cv2.polylines(kernel, list(q), True, 1, 1, cv2.LINE_8, 4)
        blocked = cv2.filter2D(self.obstacle, -1, kernel.astype(np.float32), anchor=(r, r),
                               borderType=cv2.BORDER_CONSTANT) > 0.5
        self._slices[key] = blocked
        return blocked

    def free(self, x, y, angle) -> bool:
        i = int((y - self.raster.y0) / self.step)
        j = int((x - self.raster.x0) / self.step)
        if not (0 <= i < self.ny and 0 <= j < self.nx):
            return False
        return not bool(self.slice_for(angle)[i, j])

    def free_turn(self, x, y, a0, a1, step_deg=5.0) -> bool:
        d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        n = max(1, int(math.ceil(abs(math.degrees(d)) / step_deg)))
        return all(self.free(x, y, a0 + d * t / n) for t in range(n + 1))

    def free_segment(self, p0, p1, angle) -> bool:
        import numpy as np

        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / (self.step * 0.5))))
        return all(self.free(*(p0 + (p1 - p0) * t / n), angle) for t in range(n + 1))

    # ------------------------------------------------------------ lattice
    def _cell_center(self, i, j):
        return (self.raster.x0 + (j * self.k + self.k / 2.0) * self.step,
                self.raster.y0 + (i * self.k + self.k / 2.0) * self.step)

    def _state_valid(self):
        import numpy as np

        valid = np.zeros((16, self.ci, self.cj), bool)
        ii = (np.arange(self.ci) * self.k + self.k // 2)
        jj = (np.arange(self.cj) * self.k + self.k // 2)
        for h, a in enumerate(self.headings):
            valid[h] = ~self.slice_for(a)[np.ix_(ii, jj)]
        return valid

    def build(self):
        """Lattice graph (scipy CSR) over all free states."""
        import numpy as np
        from scipy.sparse import csr_matrix

        valid = self._state_valid()
        nstate = 16 * self.ci * self.cj

        def sid(h, i, j):
            return (h * self.ci + i) * self.cj + j

        rows, cols, costs = [], [], []
        ii, jj = np.meshgrid(np.arange(self.ci), np.arange(self.cj), indexing='ij')
        ci_r = ii * self.k + self.k // 2
        cj_r = jj * self.k + self.k // 2
        for h, (dx, dy) in enumerate(self.DIRECTIONS):
            blocked = self.slice_for(self.headings[h])
            length = math.hypot(dx, dy) * self.cell
            # forward move (i,j) -> (i+dy, j+dx); sample the raster along the move
            ti, tj = ii + dy, jj + dx
            inside = (ti >= 0) & (ti < self.ci) & (tj >= 0) & (tj < self.cj)
            ok = valid[h] & inside
            ok[inside] &= valid[h][ti[inside], tj[inside]]
            n = int(math.ceil(math.hypot(dx, dy) * self.k * 2))
            for t in range(1, n):
                si = np.clip(np.round(ci_r + dy * self.k * t / n).astype(int), 0, self.ny - 1)
                sj = np.clip(np.round(cj_r + dx * self.k * t / n).astype(int), 0, self.nx - 1)
                ok &= ~blocked[si, sj]
            a = sid(h, ii[ok], jj[ok])
            b = sid(h, ti[ok], tj[ok])
            rows += [a, b]
            cols += [b, a]
            costs += [np.full(len(a), length), np.full(len(a), length * self.reverse_cost)]
            # in-place turn to the next heading (both directions)
            h2 = (h + 1) % 16
            dtheta = abs((self.headings[h2] - self.headings[h] + math.pi) % (2 * math.pi) - math.pi)
            okt = valid[h] & valid[h2]
            steps = max(1, int(math.ceil(math.degrees(dtheta) / 5.0)))
            for t in range(1, steps):
                ang = self.headings[h] + ((self.headings[h2] - self.headings[h] + math.pi) % (2 * math.pi) - math.pi) * t / steps
                okt &= ~self.slice_for(ang)[ci_r, cj_r]
            a = sid(h, ii[okt], jj[okt])
            b = sid(h2, ii[okt], jj[okt])
            rows += [a, b]
            cols += [b, a]
            costs += [np.full(len(a), dtheta * self.turn_cost)] * 2
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        costs = np.concatenate(costs)
        self._graph = csr_matrix((costs, (rows, cols)), shape=(nstate, nstate))
        self._valid = valid
        return self._graph

    def nearest_state(self, x, y, angle=None, search_cells=3):
        """Closest free lattice state to a continuous pose (heading: nearest lattice heading, or
        every heading when `angle` is None)."""
        import numpy as np

        if self._graph is None:
            self.build()
        i0 = int((y - self.raster.y0) / (self.k * self.step))
        j0 = int((x - self.raster.x0) / (self.k * self.step))
        if angle is None:
            hs = list(range(16))
        else:
            diffs = [abs((a - angle + math.pi) % (2 * math.pi) - math.pi) for a in self.headings]
            hs = [int(np.argmin(diffs))]
        best = []
        for di in range(-search_cells, search_cells + 1):
            for dj in range(-search_cells, search_cells + 1):
                i, j = i0 + di, j0 + dj
                if not (0 <= i < self.ci and 0 <= j < self.cj):
                    continue
                cx, cy = self._cell_center(i, j)
                d = math.hypot(cx - x, cy - y)
                for h in hs:
                    if self._valid[h, i, j]:
                        best.append((d, (h * self.ci + i) * self.cj + j))
        best.sort()
        return [s for _, s in best]

    def decode(self, state):
        h = state // (self.ci * self.cj)
        rest = state % (self.ci * self.cj)
        i, j = rest // self.cj, rest % self.cj
        x, y = self._cell_center(i, j)
        return x, y, self.headings[h], h

    def start_states(self, x, y, angle, search_cells=3):
        """Lattice states a route from a continuous pose starts at: the nearest free ones of its nearest heading,
        else (a pose reached off the lattice by a final turn and straight move, `is_reachable`: a pick squeezed in by
        a sofa, M07@kujiale_0220) the nearest free state of any heading it connects to the same way back - a turn, a
        straight move, a turn; boxed in (none of those), the nearest free states of any heading within twice the
        search radius."""
        states = self.nearest_state(x, y, angle, search_cells=search_cells)
        if angle is None:
            return states
        # also the nearby states of any heading the pose connects to (a turn, a straight move, a turn): the state of its
        # own heading can lie in a pocket cut off from where the robot came from (M07@kujiale_0220: a pose reached
        # from the box had no route back to it)
        out = list(states[:1])
        for s in self.nearest_state(x, y, None, search_cells=min(search_cells, 1) if out else search_cells):
            if s in out or len(out) >= 9:
                continue
            sx, sy, sa, _ = self.decode(s)
            move = math.atan2(sy - y, sx - x) if math.hypot(sx - x, sy - y) > 1e-6 else sa
            if self.free_turn(x, y, angle, move) and self.free_segment((x, y), (sx, sy), move) \
                    and self.free_turn(sx, sy, move, sa):
                out.append(s)
        if not out:
            # boxed in by the margins - something just set down beside the robot (H05: boots dropped 0.44 m from the
            # base just inside a 2 m bathroom's door): the nearest free states of any heading a little further out, the
            # robot sliding there (they lie away from what blocks it)
            out = self.nearest_state(x, y, None, search_cells=2 * search_cells)[:9]
        return out

    def reachable_from(self, x, y, angle):
        """Lattice costs from a pose to every state (inf = unreachable)."""
        from scipy.sparse.csgraph import dijkstra

        starts = self.start_states(x, y, angle)
        if not starts:
            return None, None
        if len(starts) == 1:
            dist, pred = dijkstra(self._graph, indices=starts[0], return_predecessors=True)
            return dist, pred
        dist, pred, _ = dijkstra(self._graph, indices=starts, return_predecessors=True, min_only=True)
        return dist, pred

    def is_reachable(self, dist, x, y, angle, snap_cells=2, max_states=16):
        """Whether an exact pose can be reached: a reachable lattice state within `snap_cells`
        cells whose position/heading connect to the pose by a free straight move and turn."""
        import numpy as np

        if dist is None or not self.free(x, y, angle):
            return False, None
        key = id(dist)
        if getattr(self, '_reach_key', None) != key:
            self._reach_key = key
            self._reach_any = np.isfinite(dist).reshape(16, self.ci, self.cj).any(axis=0)
        i0 = int((y - self.raster.y0) / (self.k * self.step))
        j0 = int((x - self.raster.x0) / (self.k * self.step))
        window = self._reach_any[max(0, i0 - snap_cells):i0 + snap_cells + 1, max(0, j0 - snap_cells):j0 + snap_cells + 1]
        if not window.any():
            return False, None
        tried = 0
        for s in self.nearest_state(x, y, None, search_cells=snap_cells):
            if not np.isfinite(dist[s]):
                continue
            tried += 1
            if tried > max_states:
                break
            sx, sy, sa, _ = self.decode(s)
            # drive from the state to the pose along the state heading or rotate first
            move = math.atan2(y - sy, x - sx) if math.hypot(x - sx, y - sy) > 1e-6 else sa
            if self.free_turn(sx, sy, sa, move) and self.free_segment((sx, sy), (x, y), move) and self.free_turn(x, y, move, angle):
                return True, float(dist[s] + math.hypot(x - sx, y - sy))
        return False, None

    def connected_states(self, dist, x, y, angle, snap_cells=2):
        """Reachable lattice states near an exact pose, of any heading, that connect to it by a turn, a straight move
        and a turn (`is_reachable`'s test), nearest first."""
        import numpy as np

        for s in self.nearest_state(x, y, None, search_cells=snap_cells):
            if not np.isfinite(dist[s]):
                continue
            sx, sy, sa, _ = self.decode(s)
            move = math.atan2(y - sy, x - sx) if math.hypot(x - sx, y - sy) > 1e-6 else sa
            if self.free_turn(sx, sy, sa, move) and self.free_segment((sx, sy), (x, y), move) and self.free_turn(x, y, move, angle):
                yield s

    def route(self, start, goal, goal_angle_tolerance=None):
        """Plan from start=(x, y, yaw) to goal=(x, y, yaw or None). Returns a dict with the
        simplified waypoints or {'ok': False}."""
        import numpy as np
        from scipy.sparse.csgraph import dijkstra

        if self._graph is None:
            self.build()
        s_states = self.start_states(start[0], start[1], start[2])
        g_states = self.nearest_state(goal[0], goal[1], goal[2] if len(goal) > 2 else None)
        exact_goal = len(goal) > 2 and goal[2] is not None and self.free(goal[0], goal[1], goal[2])
        if not s_states or not (g_states or exact_goal):
            return {'ok': False, 'error': 'start or goal not free on the lattice',
                    'start_free': bool(s_states), 'goal_free': bool(g_states)}
        if len(s_states) == 1:
            dist, pred = dijkstra(self._graph, indices=s_states[0], return_predecessors=True)
        else:
            dist, pred, _ = dijkstra(self._graph, indices=s_states, return_predecessors=True, min_only=True)
        own = [g for g in g_states if np.isfinite(dist[g])]
        if not own and not exact_goal:
            return {'ok': False, 'error': 'goal not reachable'}
        sources = set(int(v) for v in s_states)
        goal_yaw = goal[2] if len(goal) > 2 and goal[2] is not None else None

        def finish(g, snap=False):
            chain = [g]
            while chain[-1] not in sources:
                chain.append(int(pred[chain[-1]]))
            chain.reverse()
            poses = [(x, y, a) for x, y, a, _ in (self.decode(s) for s in chain)]
            end_yaw = goal_yaw if goal_yaw is not None else poses[-1][2]
            if not snap:
                simplified = self._simplify([(start[0], start[1], start[2])] + poses + [(goal[0], goal[1], end_yaw)])
                arrive = math.radians(simplified['segments'][-1]['heading_deg']) if simplified['segments'] else start[2]
            else:   # the lattice route to the state, then its turn and straight move to the goal (`connected_states`)
                simplified = self._simplify([(start[0], start[1], start[2])] + poses)
                gx, gy, ga = poses[-1]
                at = math.radians(simplified['segments'][-1]['heading_deg']) if simplified['segments'] else start[2]
                step = math.hypot(goal[0] - gx, goal[1] - gy)
                arrive = math.atan2(goal[1] - gy, goal[0] - gx) if step > 1e-6 else ga
                if not self.free_turn(gx, gy, at, arrive):
                    return {'ok': False, 'error': 'snap turn blocked'}
                if step > 1e-6:
                    simplified['waypoints'].append([round(goal[0], 3), round(goal[1], 3)])
                    simplified['segments'].append({'mode': 'forward', 'heading_deg': round(math.degrees(
                        (arrive + math.pi) % (2 * math.pi) - math.pi), 1)})
                    simplified['length_m'] = round(simplified['length_m'] + step, 3)
            final = goal_yaw if goal_yaw is not None else arrive
            simplified['final_yaw_deg'] = round(math.degrees(final), 1)
            simplified['final_turn_ok'] = self.free_turn(goal[0], goal[1], arrive, final)
            return {'ok': bool(simplified['final_turn_ok']), 'cost': float(dist[g]), 'lattice_states': len(chain), **simplified}

        res = finish(own[0]) if own else None
        if (res is None or not res['ok']) and exact_goal:
            # a goal `is_reachable` accepts through another state: one of any heading nearby that connects to it by a
            # turn, a straight move and a turn - the goal's own-heading states a pocket, or the final turn from where
            # the route arrives blocked (a stop beside a sofa with the robot holding shoes, E15@kujiale_0072) - as
            # `start_states` has it for a start
            for k, g in enumerate(self.connected_states(dist, goal[0], goal[1], goal[2])):
                if k >= 16:
                    break
                alt = finish(g, snap=True)
                if alt['ok']:
                    return alt
        return res if res is not None else {'ok': False, 'error': 'goal not reachable'}

    def _simplify(self, poses):
        """Greedy shortcutting over the lattice poses: from each kept pose jump to the farthest
        later pose reachable by an in-place turn plus one straight forward (or backward) segment.
        When no shortcut exists the single lattice move is kept, classified as forward or backward
        from its own heading (pure in-place turns only change the heading). Every segment carries
        the base heading it is driven with, so a checker never has to infer it."""
        keep = [(poses[0][0], poses[0][1])]
        segments = []
        x0, y0, a0 = poses[0]
        i = 0
        while i < len(poses) - 1:
            found = None
            for j in range(len(poses) - 1, i, -1):
                x1, y1, _ = poses[j]
                if math.hypot(x1 - x0, y1 - y0) < 1e-6:
                    continue
                fwd = math.atan2(y1 - y0, x1 - x0)
                for mode, heading in (('forward', fwd), ('backward', fwd + math.pi)):
                    # the shortcut must also leave the robot able to turn back to the lattice
                    # heading at j (or to the goal yaw at the end), else the continuation breaks
                    if self.free_turn(x0, y0, a0, heading) and self.free_segment((x0, y0), (x1, y1), heading) \
                            and self.free_turn(x1, y1, heading, poses[j][2]):
                        found = (j, mode, heading)
                        break
                if found:
                    break
            if found is None:
                # single lattice move: a turn in place, or a straight move with the pose's heading
                x1, y1, a1 = poses[i + 1]
                if math.hypot(x1 - x0, y1 - y0) < 1e-6:
                    a0 = a1
                    i += 1
                    continue
                direction = math.atan2(y1 - y0, x1 - x0)
                back = abs((direction - a1 + math.pi) % (2 * math.pi) - math.pi) > math.pi / 2
                # the driven heading is the move's own direction (reversed for a backward move): a
                # lattice move's pose heading already is, but the final snap to an off-lattice goal
                # carries the *goal* yaw, which a diff drive cannot keep while moving sideways (the
                # segment is re-checked by the caller, the goal yaw is the route's final turn)
                options = [('backward', direction + math.pi), ('forward', direction)]
                if not back:
                    options.reverse()
                # ... driven the way the in-place turn from the current heading is free: the move from an
                # off-lattice start was validated as a turn one way and a straight move, and driving the same
                # line backwards turns the other way round - through headings that may be blocked (a robot in
                # a 0.5 m gap beside a dishwasher wedged itself turning the long way, E05@kujiale_0082)
                mode, heading = next(((m, h) for m, h in options if self.free_turn(x0, y0, a0, h)), options[0])
                found = (i + 1, mode, heading)
            j, mode, heading = found
            segments.append({'mode': mode, 'heading_deg': round(math.degrees((heading + math.pi) % (2 * math.pi) - math.pi), 1)})
            x0, y0, a0 = poses[j][0], poses[j][1], heading
            keep.append((x0, y0))
            i = j
        waypoints = [[round(x, 3), round(y, 3)] for x, y in keep]
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(keep[:-1], keep[1:]))
        return {'waypoints': waypoints, 'segments': segments, 'length_m': round(length, 3)}


def disc_route(raster, start, goal, radius: float, step_m: float = 0.02, simplify: bool = True) -> dict:
    """Shortest 8-connected route for a disc of `radius` on `raster` (cells with clearance >=
    radius), simplified by line-of-sight shortcuts that keep the same clearance. For walking
    humans (kinematic capsules) whose published waypoints must not cut furniture corners."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    if raster.clearance is None:
        raster.compute_clearance()
    f = max(1, int(round(step_m / raster.res)))
    ny, nx = raster.clearance.shape[0] // f, raster.clearance.shape[1] // f
    clear = raster.clearance[:ny * f, :nx * f].reshape(ny, f, nx, f).min(axis=(1, 3))
    free = clear >= radius

    def cell(p):
        return int((p[1] - raster.y0) / (raster.res * f)), int((p[0] - raster.x0) / (raster.res * f))

    def world(i, j):
        return raster.x0 + (j + 0.5) * raster.res * f, raster.y0 + (i + 0.5) * raster.res * f

    def nearest_free(p):
        i0, j0 = cell(p)
        best = None
        for r in range(0, 12):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    i, j = i0 + di, j0 + dj
                    if 0 <= i < ny and 0 <= j < nx and free[i, j]:
                        d = (di * di + dj * dj)
                        if best is None or d < best[0]:
                            best = (d, i, j)
            if best is not None:
                return best[1], best[2]
        return None

    s, g = nearest_free(start), nearest_free(goal)
    if s is None or g is None:
        return {'ok': False, 'error': 'start or goal has less clearance than the radius', 'radius_m': radius}
    ids = -np.ones((ny, nx), np.int64)
    ids[free] = np.arange(int(free.sum()))
    rows, cols, w = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        i_src, i_dst = slice(0, ny - di), slice(di, ny)
        j_src, j_dst = (slice(0, nx - dj), slice(dj, nx)) if dj >= 0 else (slice(-dj, nx), slice(0, nx + dj))
        ia, ib = ids[i_src, j_src], ids[i_dst, j_dst]
        ok = (ia >= 0) & (ib >= 0)
        rows.append(ia[ok])
        cols.append(ib[ok])
        w.append(np.full(int(ok.sum()), math.hypot(di, dj) * raster.res * f))
    rows, cols, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    n = int(free.sum())
    graph = csr_matrix((np.r_[w, w], (np.r_[rows, cols], np.r_[cols, rows])), shape=(n, n))
    dist, pred = dijkstra(graph, indices=int(ids[s]), return_predecessors=True)
    if not np.isfinite(dist[ids[g]]):
        return {'ok': False, 'error': 'goal not reachable for this radius', 'radius_m': radius}
    inv = np.argwhere(ids >= 0)
    chain = [int(ids[g])]
    while chain[-1] != int(ids[s]):
        chain.append(int(pred[chain[-1]]))
    chain.reverse()
    pts = [world(*inv[c]) for c in chain]
    pts = [tuple(start[:2])] + pts + [tuple(goal[:2])]

    def los(a, b):
        a, b = np.asarray(a), np.asarray(b)
        m = max(1, int(np.linalg.norm(b - a) / (raster.res * f * 0.5)))
        for t in range(m + 1):
            p = a + (b - a) * t / m
            i, j = cell(p)
            if not (0 <= i < ny and 0 <= j < nx) or clear[i, j] < radius:
                return False
        return True

    if simplify:
        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not los(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        pts = out
    length = sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))
    return {'ok': True, 'radius_m': radius, 'waypoints': [[round(p[0], 3), round(p[1], 3)] for p in pts],
            'length_m': round(length, 3)}
