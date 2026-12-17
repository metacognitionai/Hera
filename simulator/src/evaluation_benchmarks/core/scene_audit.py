"""Audit a HERA scene against the invariants a simulated scene has to satisfy, and fix what is safe.

The delivered rooms were authored against Isaac Sim 4.5 and composed by a placement pipeline whose
idioms do not survive the move to Isaac Sim 6.0.1. Everything this module checks
comes from a defect that actually reached a demo; the reasoning is in `newcase_dev_log.md` and
`compatibility.md`. Two rules shape the design:

* **Say it in values, not in silence.** A scene expresses intent as attribute values, never as the
  absence of a schema. `delete apiSchemas` removes the schema token but not the attributes the
  schema brought, and a loader that reads values rather than schemas then does the opposite of what
  the scene meant (`ORPHAN_ATTRIBUTES`).
* **Correct in an overlay, never in the delivered file.** Every fix is authored into the current
  edit target, which `scripts/build_case_scenes.py` points at the HERA overlay layer. The delivered
  assets stay byte-identical, so "what did we change?" is always answerable with a diff.

The audit runs on a plain USD stage with no simulator, so it is cheap enough to run on every scene
build. `audit()` reports; `apply_fixes()` writes the corrections that are unambiguous and bounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Attributes that a `delete apiSchemas` list op leaves behind, with the schema that owns them.
# Only `physics:rigidBodyEnabled` is neutralised. Loaders that check only its value can turn
# static furniture into rigid bodies. The other three are reported and left alone on
# purpose. An orphaned `kinematicEnabled = true` is the *conservative* value, so overwriting it with
# false would make a resurrected body worse, not better; and writing `collisionEnabled = false` on a
# group prim would read as "this subtree has no collision" to any tool that scans by value, which is
# a different and worse lie than the one being fixed.
ORPHAN_ATTRIBUTES = {
    'physics:rigidBodyEnabled': ('PhysicsRigidBodyAPI', True),
    'physics:kinematicEnabled': ('PhysicsRigidBodyAPI', False),
    'physics:collisionEnabled': ('PhysicsCollisionAPI', False),
    'physics:approximation': ('PhysicsMeshCollisionAPI', False),
}

# Names whose geometry is not supported from below. Auto-grounding must never touch them: a
# chandelier or a painting is meant to hang, and "rest it on the nearest surface underneath" would
# drop it to the floor.
HANGING_PATTERNS = ('ceiling', 'wall', 'curtain', 'painting', 'picture', 'light', 'lamp',
                    'chandelier', 'decoration', 'mirror', 'air_condition', 'window', 'door',
                    'blind', 'shade', 'vent', 'sconce', 'artwork', 'poster', 'clock', 'tv',
                    'television', 'shelf', 'cabinet_wall', 'range_hood', 'hood')

# Things that nestle into whatever they lie on. A pillow sinking into a mattress, or a plate
# slotted into a dish rack, is correct modelling: lifting it out would be the defect.
SOFT_PATTERNS = ('pillow', 'bedding', 'duvet', 'quilt', 'cushion', 'blanket', 'towel', 'cloth',
                 'rug', 'carpet', 'mat_', 'plant', 'flower', 'ornament', 'decorative', 'daily_equipment',
                 'kitchenware', 'plate', 'tray', 'bowl', 'cookware', 'book_', 'clutter')

SUPPORT_TOLERANCE_M = 0.01      # closer than this to its support counts as resting on it
MAX_CORRECTION_M = 0.40         # a larger gap is a modelling decision, not a placement slip
MAX_BURIAL_FIX_M = 0.05         # see `_correction`: raising geometry is only safe in small doses
MIN_FOOTPRINT_OVERLAP = 0.15    # fraction of the object's footprint that must sit over the support
MIN_FOOTPRINT_AREA_M2 = 1.0     # only furniture-scale placements are re-grounded


@dataclass
class AuditConfig:
    """What to audit in one scene, and what the audit is allowed to move."""

    objects_root: str                                   # e.g. '/Root/Placed'
    furniture_root: str = '/Root/Meshes'
    support_roots: Sequence[str] = ('/Root/Meshes/floor',)  # support geometry, never corrected
    ground_regions: Sequence[str] = ()   # prim-path prefixes whose placements may be corrected
    max_correction_m: float = MAX_CORRECTION_M
    tolerance_m: float = SUPPORT_TOLERANCE_M
    skip: Sequence[str] = ()                            # prim paths never corrected
    expect_default_prim: str = '/Root'


@dataclass
class Finding:
    check: str
    severity: str                # 'error' blocks a build, 'warning' is reported, 'info' is context
    prim_path: str
    detail: str
    fix: Optional[dict] = None   # {'kind': 'set_attribute'|'translate'|'deactivate'|'remove_api', ...}
    data: dict = field(default_factory=dict)

    @property
    def fixable(self) -> bool:
        return self.fix is not None

    def describe(self) -> str:
        suffix = f'  [fix: {self.fix["kind"]}]' if self.fix else ''
        return f'{self.severity.upper():7s} {self.check:26s} {self.prim_path}: {self.detail}{suffix}'


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _world_bound(cache, prim):
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return None if box.IsEmpty() else box


def _is_hanging(path: str) -> bool:
    lowered = path.lower()
    return any(pattern in lowered for pattern in HANGING_PATTERNS)


def _is_soft(path: str) -> bool:
    lowered = path.lower()
    return any(pattern in lowered for pattern in SOFT_PATTERNS)


def _footprint_area(box) -> float:
    return float((box.GetMax()[0] - box.GetMin()[0]) * (box.GetMax()[1] - box.GetMin()[1]))


def _correction(gap: float, config: AuditConfig) -> Optional[float]:
    """How far to move a placement, or None when the gap is not ours to close.

    The policy is deliberately asymmetric. Lowering a floating object onto its support only closes
    a gap and can never create a new intersection above it. Raising a sunken one pushes geometry
    upward into whatever is there: in room 4's study the joinery is a 2.4 m unit in a 2.35 m room,
    sunk 0.2 m into the floor so that it fits, and "grounding" it would drive it through the
    ceiling. So a float is corrected up to `max_correction_m`, and a burial only up to
    `MAX_BURIAL_FIX_M`, which is the scale of a placement slip rather than a design decision.
    """
    if gap > config.tolerance_m:
        return -gap if gap <= config.max_correction_m else None
    if gap < -config.tolerance_m:
        return -gap if -gap <= MAX_BURIAL_FIX_M else None
    return None


def _overlap_fraction(a, b) -> float:
    """Fraction of `a`'s XY footprint that lies over `b`'s."""
    width = min(a.GetMax()[0], b.GetMax()[0]) - max(a.GetMin()[0], b.GetMin()[0])
    depth = min(a.GetMax()[1], b.GetMax()[1]) - max(a.GetMin()[1], b.GetMin()[1])
    if width <= 0 or depth <= 0:
        return 0.0
    area = (a.GetMax()[0] - a.GetMin()[0]) * (a.GetMax()[1] - a.GetMin()[1])
    return 0.0 if area <= 0 else float(width * depth / area)


def placements(stage, config: AuditConfig) -> List:
    """Prims the audit treats as one placed thing: every direct child of the objects root and of
    each room group under the furniture root. That is the level the delivered scenes place at."""
    from pxr import Usd

    found = []
    objects = stage.GetPrimAtPath(config.objects_root)
    if objects and objects.IsValid():
        found.extend(objects.GetChildren())
    furniture = stage.GetPrimAtPath(config.furniture_root)
    if furniture and furniture.IsValid():
        for room in furniture.GetChildren():
            if any(str(room.GetPath()).startswith(root) for root in config.support_roots):
                continue
            found.extend(room.GetChildren())
    return [p for p in found if p.IsActive() and not isinstance(p, type(None))]


def _support_meshes(stage, config: AuditConfig, candidates) -> Dict[str, List]:
    """World bounds of every mesh that can hold something up, grouped by owning placement."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'], useExtentsHint=False)
    groups: Dict[str, List] = {}
    roots = list(candidates)
    for root in config.support_roots:
        prim = stage.GetPrimAtPath(root)
        if prim and prim.IsValid():
            roots.append(prim)
    for root in roots:
        boxes = []
        for prim in Usd.PrimRange(root):
            # Any renderable primitive can hold something up, not only a Mesh: the delivered rooms
            # are meshes throughout, but cubes and cylinders appear in hand-built collision proxies.
            if not prim.IsA(UsdGeom.Gprim):
                continue
            box = _world_bound(cache, prim)
            if box is not None:
                boxes.append(box)
        groups[str(root.GetPath())] = boxes
    return groups


# ----------------------------------------------------------------------
# checks
# ----------------------------------------------------------------------

def check_stage_metadata(stage, config: AuditConfig) -> List[Finding]:
    """Isaac assumes Z-up metres; a scene that disagrees is wrong everywhere at once."""
    from pxr import UsdGeom

    findings = []
    up = UsdGeom.GetStageUpAxis(stage)
    if up != 'Z':
        findings.append(Finding('stage_metadata', 'error', '/', f'upAxis is {up}, expected Z'))
    units = UsdGeom.GetStageMetersPerUnit(stage)
    if abs(units - 1.0) > 1e-9:
        findings.append(Finding('stage_metadata', 'error', '/', f'metersPerUnit is {units}, expected 1.0'))
    default = stage.GetDefaultPrim()
    path = str(default.GetPath()) if default else None
    if path != config.expect_default_prim:
        findings.append(Finding('stage_metadata', 'error', '/',
                                f'defaultPrim is {path}, expected {config.expect_default_prim}'))
    return findings


def check_orphan_attributes(stage, config: AuditConfig) -> List[Finding]:
    """Attributes whose owning API schema was deleted from the composed prim.

    A loader that read only the flag once treated 300 static furniture prims as rigid bodies.
    Neutralise stale rigidBodyEnabled flags and report the other orphan attributes.
    """
    from pxr import UsdPhysics

    owners = {'PhysicsRigidBodyAPI': UsdPhysics.RigidBodyAPI, 'PhysicsCollisionAPI': UsdPhysics.CollisionAPI,
              'PhysicsMeshCollisionAPI': UsdPhysics.MeshCollisionAPI}
    findings = []
    for prim in stage.TraverseAll():
        for name, (owner_name, neutralise) in ORPHAN_ATTRIBUTES.items():
            attr = prim.GetAttribute(name)
            if not (attr and attr.HasAuthoredValue()) or prim.HasAPI(owners[owner_name]):
                continue
            if prim.IsA(UsdPhysics.Joint) and name == 'physics:collisionEnabled':
                continue  # native to a joint, and means something else entirely
            value = attr.Get()
            if neutralise and value is not True:
                continue
            fix = {'kind': 'set_attribute', 'attribute': name, 'value': False} if neutralise else None
            findings.append(Finding(
                'orphan_physics_attribute', 'error' if neutralise else 'warning', str(prim.GetPath()),
                f'{name} = {value} with no {owner_name}', fix, {'attribute': name}))
    return findings


def check_physics_scene(stage, config: AuditConfig) -> List[Finding]:
    """A scene that ships its own PhysicsScene fights the runtime's own."""
    from pxr import UsdPhysics

    findings = []
    for prim in stage.TraverseAll():
        if prim.IsA(UsdPhysics.Scene) and prim.IsActive():
            findings.append(Finding('scene_owns_physics_scene', 'error', str(prim.GetPath()),
                                    'the runtime provides its own physics scene',
                                    {'kind': 'deactivate'}))
    return findings


def check_nested_bodies(stage, config: AuditConfig) -> List[Finding]:
    """A rigid body inside a rigid body: PhysX leaves the inner one without a valid collider. Fix: the inner prim stops
    being a body (its colliders then belong to the outer one) - kujiale_0026's kitchen cabinets and windows carry a
    dynamic `group_0000` body inside their kinematic one, with no joint between them."""
    from pxr import Sdf, UsdPhysics

    findings = []
    for prim in stage.TraverseAll():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        parent = prim.GetParent()
        while parent and parent.GetPath() != Sdf.Path('/'):
            if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                findings.append(Finding('nested_rigid_body', 'error', str(prim.GetPath()),
                                        f'nested inside the body at {parent.GetPath()}',
                                        {'kind': 'remove_api', 'api': 'PhysicsRigidBodyAPI'}))
                break
            parent = parent.GetParent()
    return findings


def check_dynamic_colliders(stage, config: AuditConfig) -> List[Finding]:
    """Triangle meshes cannot belong to a dynamic body; PhysX silently swaps in a convex hull."""
    from pxr import Usd, UsdPhysics

    findings = []
    for prim in stage.TraverseAll():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        enabled = prim.GetAttribute('physics:rigidBodyEnabled')
        kinematic = prim.GetAttribute('physics:kinematicEnabled')
        if (enabled and enabled.Get() is False) or (kinematic and kinematic.Get() is True):
            continue  # static or kinematic bodies may keep triangle meshes
        for child in Usd.PrimRange(prim):
            if not child.HasAPI(UsdPhysics.CollisionAPI):
                continue
            approximation = child.GetAttribute('physics:approximation')
            value = approximation.Get() if approximation else None
            # An absent attribute is not a triangle mesh: PhysX falls back to its own default and
            # logs nothing (the shipped room-3 run has 0 fallback errors despite 652 such prims).
            if value in ('none', 'meshSimplification'):
                findings.append(Finding('dynamic_triangle_collider', 'warning', str(child.GetPath()),
                                        f'approximation {value!r} under the dynamic body {prim.GetPath()}'))
    return findings


def check_absolute_asset_paths(stage, config: AuditConfig) -> List[Finding]:
    """Absolute asset paths pin a scene to one machine layout.

    The delivered rooms reference their parts relatively and survive a move; assets that bake an
    absolute texture path do not, and that is what a reusable object library cannot afford.
    """
    from pxr import Sdf

    findings = []
    per_layer: Dict[str, int] = {}
    for prim in stage.TraverseAll():
        for attr in prim.GetAttributes():
            if attr.GetTypeName() not in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
                continue
            value = attr.Get()
            for item in (value if isinstance(value, (list, tuple)) else [value]):
                if item is None or not str(item.path).startswith('/'):
                    continue
                # Only a path that resolves on this filesystem is a real dependency. The kujiale
                # export is full of unresolvable engine paths (/Engine/..., /Game/...) that no
                # consumer ever reads, and flagging those would bury the findings that matter.
                if not Path(str(item.path)).exists():
                    continue
                layer = str(item.path).rsplit('/', 1)[0]
                per_layer[layer] = per_layer.get(layer, 0) + 1
    for directory, count in sorted(per_layer.items(), key=lambda kv: -kv[1]):
        findings.append(Finding('absolute_asset_path', 'warning', directory,
                                f'{count} asset paths resolve through an absolute location'))
    return findings


def check_support(stage, config: AuditConfig) -> List[Finding]:
    """Placements that hang above their support or sink into it.

    The support of a placement is the highest mesh surface under its footprint that is below its
    own mid-height, including the floor. A placement is expected to rest on it.

    Every gap is reported, but a correction is only authored inside `ground_regions`. Both rooms are
    full of small deliberate overlaps (bedding sinking into a mattress, a soap dish set into a tray)
    and re-settling a whole apartment to fix a study would be a much larger edit than the defect. A
    name that says the object hangs, and a gap beyond `max_correction_m`, are never corrected.
    """
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'], useExtentsHint=False)
    candidates = [p for p in placements(stage, config) if _world_bound(cache, p) is not None]
    meshes = _support_meshes(stage, config, candidates)
    boxes = {str(p.GetPath()): _world_bound(cache, p) for p in candidates}
    findings = []
    for prim in sorted(candidates, key=lambda p: boxes[str(p.GetPath())].GetMin()[2]):
        path = str(prim.GetPath())
        box = boxes[path]
        # A support has to be under this object's underside, give or take the correction budget.
        # Testing against its mid-height instead lets a large cabinet adopt the bed standing on it
        # as its own "support", which inverts the answer.
        ceiling = box.GetMin()[2] + config.max_correction_m
        support_z, support_from = None, None
        for owner, owner_meshes in meshes.items():
            if owner == path:
                continue
            for mesh_box in owner_meshes:
                top = mesh_box.GetMax()[2]
                if top > ceiling or _overlap_fraction(box, mesh_box) < MIN_FOOTPRINT_OVERLAP:
                    continue
                if support_z is None or top > support_z:
                    support_z, support_from = top, owner
        if support_z is None:
            findings.append(Finding('unsupported_placement', 'info', path,
                                    'nothing under its footprint to rest on'))
            continue
        gap = float(box.GetMin()[2] - support_z)
        if abs(gap) <= config.tolerance_m:
            continue
        word = 'floats' if gap > 0 else 'sinks into'
        detail = f'{word} its support ({support_from}) by {abs(gap):.3f} m'
        in_region = any(path.startswith(region) for region in config.ground_regions)
        area = _footprint_area(box)
        reasons = []
        if not in_region:
            reasons.append('outside the audited regions')
        if path in config.skip:
            reasons.append('on the skip list')
        if _is_hanging(path):
            reasons.append('hangs rather than rests')
        if _is_soft(path):
            reasons.append('nestles into its support')
        if area < MIN_FOOTPRINT_AREA_M2:
            reasons.append(f'footprint {area:.2f} m2 is below furniture scale')
        delta = None if reasons else _correction(gap, config)
        if delta is None and not reasons:
            reasons.append('gap is a modelling decision, beyond the correction budget')
        fix = {'kind': 'translate', 'delta': (0.0, 0.0, delta)} if delta is not None else None
        severity = 'error' if fix else 'warning'
        if not fix:
            detail += ' (not corrected: ' + '; '.join(reasons) + ')'
        findings.append(Finding('placement_support', severity, path, detail, fix,
                                {'gap_m': round(gap, 4), 'support': support_from,
                                 'support_z': round(float(support_z), 4), 'footprint_m2': round(area, 3),
                                 'in_region': in_region, 'reasons': reasons}))
    return findings


CHECKS = (check_stage_metadata, check_orphan_attributes, check_physics_scene, check_nested_bodies,
          check_dynamic_colliders, check_absolute_asset_paths, check_support)


def audit(stage, config: AuditConfig, checks=CHECKS) -> List[Finding]:
    """Every finding, worst first. Pure USD: no simulator, safe to run on every build."""
    findings: List[Finding] = []
    for check in checks:
        findings.extend(check(stage, config))
    order = {'error': 0, 'warning': 1, 'info': 2}
    return sorted(findings, key=lambda f: (order.get(f.severity, 3), f.check, f.prim_path))


# ----------------------------------------------------------------------
# fixes
# ----------------------------------------------------------------------

def _author_translation(stage, prim, delta) -> Tuple[bool, str]:
    """Shift `prim` by a world-space delta by overriding its existing translate op.

    The op has to exist already: adding one changes `xformOpOrder`, which on a referenced prim
    raises "already exists in xformOpOrder" (`compatibility.md`, 2026-09-14). The delta is converted
    into the parent's frame so a scaled or rotated parent still moves the prim by the world amount.
    """
    from pxr import Gf, UsdGeom

    xformable = UsdGeom.Xformable(prim)
    ops = {op.GetOpName(): op for op in xformable.GetOrderedXformOps()}
    op = ops.get('xformOp:translate')
    if op is None:
        return False, 'no xformOp:translate to override'
    parent = prim.GetParent()
    local = Gf.Vec3d(*delta)
    if parent and parent.IsValid() and UsdGeom.Xformable(parent):
        parent_world = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0)
        local = parent_world.GetInverse().TransformDir(local)
    current = op.Get()
    if current is None:
        return False, 'xformOp:translate has no value to add to'
    updated = Gf.Vec3d(*[float(current[i]) + float(local[i]) for i in range(3)])
    override = UsdGeom.Xformable(stage.OverridePrim(prim.GetPath()))
    for candidate in override.GetOrderedXformOps():
        if candidate.GetOpName() == 'xformOp:translate':
            candidate.Set(updated if candidate.GetOpType() == UsdGeom.XformOp.TypeTranslate else updated)
            return True, f'translate {tuple(round(float(v), 4) for v in local)} in parent frame'
    return False, 'translate op not reachable on the override'


def apply_fixes(stage, findings: Sequence[Finding]) -> List[dict]:
    """Author every fixable finding into the stage's current edit target.

    `scripts/build_case_scenes.py` points the edit target at the HERA overlay layer, so the
    delivered files never change. Corrections are applied lowest first, because grounding a cabinet
    moves what stands on it; re-run `audit()` afterwards to see the settled result.
    """
    from pxr import Sdf

    applied = []
    for finding in findings:
        if not finding.fixable:
            continue
        prim = stage.GetPrimAtPath(finding.prim_path)
        kind = finding.fix['kind']
        if kind == 'set_attribute':
            name, value = finding.fix['attribute'], finding.fix['value']
            stage.OverridePrim(finding.prim_path).CreateAttribute(name, Sdf.ValueTypeNames.Bool).Set(value)
            applied.append({'check': finding.check, 'prim': finding.prim_path, 'action': f'{name} = {value}'})
        elif kind == 'deactivate':
            stage.OverridePrim(finding.prim_path).SetActive(False)
            applied.append({'check': finding.check, 'prim': finding.prim_path, 'action': 'deactivated'})
        elif kind == 'remove_api':
            # Removing the API leaves attributes behind, so disable the body flag explicitly.
            if not prim.IsValid():
                continue
            api = finding.fix['api']
            stage.OverridePrim(finding.prim_path).RemoveAppliedSchema(api)
            if api == 'PhysicsRigidBodyAPI' and prim.HasAttribute('physics:rigidBodyEnabled'):
                stage.OverridePrim(finding.prim_path).CreateAttribute('physics:rigidBodyEnabled',
                                                                     Sdf.ValueTypeNames.Bool).Set(False)
            applied.append({'check': finding.check, 'prim': finding.prim_path, 'action': f'removed {api}'})
        elif kind == 'translate':
            if not prim.IsValid():
                continue
            ok, detail = _author_translation(stage, prim, finding.fix['delta'])
            applied.append({'check': finding.check, 'prim': finding.prim_path,
                            'action': detail if ok else f'NOT APPLIED: {detail}', 'ok': ok})
        else:
            raise ValueError(f'unknown fix kind: {kind}')
    return applied


def report(findings: Sequence[Finding], limit_per_check: int = 6) -> str:
    """Human-readable summary: counts per check, then the first few of each."""
    lines, seen = [], {}
    counts: Dict[str, Dict[str, int]] = {}
    for finding in findings:
        counts.setdefault(finding.check, {}).setdefault(finding.severity, 0)
        counts[finding.check][finding.severity] += 1
    for check, severities in sorted(counts.items()):
        summary = ', '.join(f'{count} {severity}' for severity, count in sorted(severities.items()))
        fixable = sum(1 for f in findings if f.check == check and f.fixable)
        lines.append(f'{check}: {summary}' + (f' ({fixable} auto-fixable)' if fixable else ''))
    for finding in findings:
        shown = seen.get(finding.check, 0)
        if shown < limit_per_check:
            seen[finding.check] = shown + 1
            lines.append('  ' + finding.describe())
        elif shown == limit_per_check:
            seen[finding.check] = shown + 1
            remaining = sum(1 for f in findings if f.check == finding.check) - limit_per_check
            lines.append(f'  ... {remaining} more {finding.check}')
    return '\n'.join(lines)
