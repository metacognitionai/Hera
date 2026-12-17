"""Semantic object registry for benchmark scenes.

Reads Isaac Sim semantic labels (semanticType == 'class') and rigid-body state
directly from the composed USD stage, so the same code works on a raw stage
(preflight checks) and inside a running Isaac Sim environment (pass the
env's composed scene root, e.g. '/World/env_0/scene/bench_objects').

Labels sit on each asset's inner Xform, not the placement Xform, so lookup
traverses into references with Usd.PrimRange (see
docs/Update_on_Benchmark_Scene.md §6). HERA scene overlays may also author
labels directly on a body prim (`scenes/room00X_cases.usda`).

Every rigid body below the registry root is registered. A placement that holds
one body keeps the placement name as its object id (`fork_01`, `BowlSoup`); a
placement with several bodies (a vase resting on a book, dishwasher contents)
yields `placement.body` ids (`BookVase.CellVase03`), optionally renamed through
an alias map. Bodies that belong to an articulated appliance (door, drawer,
case) are registered but never pickable.

All pxr imports are deferred: this module must be importable before
SimulationApp has started.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

DEFORMABLE_BODY_API = 'OmniPhysicsDeformableBodyAPI'

_SEMANTIC_DATA_RE = re.compile(r'^semantic:(.+):params:semanticData$')
# Isaac Sim 6 replaced the per-instance `semantic:<name>:params:*` pair with UsdSemantics
# `semantics:labels:<taxonomy>` token arrays. Benchmark scenes contain both: the delivered assets
# carry the new form (the crab's is 'toy'), HERA overlays author the legacy form under the
# instance name 'HERA'. The HERA label wins so an overlay can rename an object for the benchmark.
_LABELS_PREFIX = 'semantics:labels:'
HERA_SEMANTIC_INSTANCE = 'HERA'

DEFAULT_PICKABLE_CLASSES = ('fork', 'spoon', 'knife', 'chopsticks')
# Objects that must stay level while carried (see GraspManager carry policy).
DEFAULT_UPRIGHT_CLASSES = ('bowl', 'plate', 'cup', 'vase', 'book', 'crab')
# Upright objects whose top rim is round: the carry anchor follows the inscribed ellipse.
DEFAULT_ROUND_CLASSES = ('bowl', 'plate', 'cup', 'vase')
# Objects whose fall/tip is a benchmark failure (ObjectMonitor).
DEFAULT_FRAGILE_CLASSES = ('vase', 'glass')

CARRY_SNAP = 'snap'
CARRY_UPRIGHT = 'upright'
MESH_SAMPLE_POINTS = 3000
REACH_METRICS = ('origin', 'bbox', 'mesh')


def applied_schemas(prim):
    """Include authored schema names even when the PhysX plugin is unavailable."""
    metadata = prim.GetMetadata('apiSchemas')
    return set(metadata.GetAppliedItems() if metadata else ()) | set(prim.GetAppliedSchemas())


def read_semantic_class(prim, taxonomy: str = 'class') -> Optional[str]:
    """Semantic `taxonomy` label on this prim, in either Isaac Sim encoding.

    Precedence: the current Isaac 6 encoding (`semantics:labels:<taxonomy>`) first, then the
    Isaac 4.5 one (`semantic:<instance>:params:*`), preferring HERA's own instance within it. HERA
    writes the current form (`build_case_scenes.author_label`), and its overlay opinion is stronger
    than the referenced asset's, so the overlay's label wins. The legacy branch stays because every
    delivered furniture prim carries that encoding and nothing rewrites 300 of them.
    """
    legacy = legacy_hera = None
    for attr in prim.GetAttributes():
        name = attr.GetName()
        match = _SEMANTIC_DATA_RE.match(name)
        if match:
            type_attr = prim.GetAttribute(f'semantic:{match.group(1)}:params:semanticType')
            if type_attr and type_attr.Get() == taxonomy:
                if match.group(1) == HERA_SEMANTIC_INSTANCE:
                    legacy_hera = legacy_hera or attr.Get()
                else:
                    legacy = legacy or attr.Get()
        elif name == _LABELS_PREFIX + taxonomy:
            labels = attr.Get()
            if labels is not None and len(labels):
                return str(labels[0])
    return legacy_hera or legacy


def find_semantic_class(root_prim) -> Optional[str]:
    """First 'class' label found in `root_prim`'s subtree (depth-first)."""
    from pxr import Usd

    for prim in Usd.PrimRange(root_prim):
        label = read_semantic_class(prim)
        if label is not None:
            return label
    return None


def world_transform(prim):
    from pxr import Usd, UsdGeom

    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def world_position(prim):
    import numpy as np

    return np.array(world_transform(prim).ExtractTranslation())


def world_bbox(prim):
    """(min, max) corners of the prim's world-aligned bounding box (visible 'default' purpose only)."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return box.GetMin(), box.GetMax()


def aabb_distance(low, high, point) -> float:
    """Euclidean distance from `point` to the axis-aligned box [low, high] (0 inside)."""
    import numpy as np

    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    point = np.asarray(point, dtype=float)
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(low - point, point - high))))


@dataclass
class SceneObject:
    object_id: str
    semantic_class: Optional[str]
    placement_path: str
    body_path: Optional[str]  # prim carrying UsdPhysics.RigidBodyAPI, or None
    rigid_body_enabled: bool
    pickable: bool
    articulated: bool = False  # body of an articulated appliance (door/drawer/case): never pickable
    kinematic: bool = False  # a kinematic body (a prop pinned in place, M08's frying pan): never pickable, not dynamic
    carry_mode: str = CARRY_SNAP  # CARRY_SNAP (legacy hand-frame snap) or CARRY_UPRIGHT
    round_top: bool = False  # upright anchor follows the inscribed ellipse of the top face
    fragile: bool = False
    present: bool = True  # False while despawned (hidden and parked)
    pickable_class: bool = field(default=False, repr=False)  # class membership before state flags
    # Keep unsupported props identifiable for the all-magic grasp refusal.
    deformable_path: Optional[str] = None  # never pass to rigid-body handles
    deformable_enabled: bool = False

    def anchor_path(self) -> str:
        """Prim used for pose queries and joint attachment."""
        return self.body_path or self.deformable_path or self.placement_path

    @property
    def dynamic(self) -> bool:
        return bool((self.rigid_body_enabled or self.deformable_enabled) and not self.articulated and not self.kinematic)

    def refresh_pickable(self) -> None:
        self.pickable = bool(
            self.pickable_class and self.dynamic and self.present
        )


class ObjectRegistry:
    """Registry of benchmark objects under a single root prim.

    `object_id` is the placement Xform name (e.g. 'fork_01') when the placement
    holds at most one rigid body, else 'placement.body'. `aliases` renames
    generated ids ({'BookVase.CellVase03': 'Vase'}). `class_overrides` assigns a
    semantic class to objects whose asset has no label ({'BowlSoup': 'bowl'}).
    """

    def __init__(
        self,
        stage,
        root_path: str,
        pickable_classes: Sequence[str] = DEFAULT_PICKABLE_CLASSES,
        upright_classes: Sequence[str] = DEFAULT_UPRIGHT_CLASSES,
        round_classes: Sequence[str] = DEFAULT_ROUND_CLASSES,
        fragile_classes: Sequence[str] = DEFAULT_FRAGILE_CLASSES,
        aliases: Optional[Dict[str, str]] = None,
        class_overrides: Optional[Dict[str, str]] = None,
    ):
        self._stage = stage
        self.root_path = root_path
        self.pickable_classes = tuple(pickable_classes)
        self.upright_classes = tuple(upright_classes)
        self.round_classes = tuple(round_classes)
        self.fragile_classes = tuple(fragile_classes)
        self.aliases = dict(aliases or {})
        self.class_overrides = dict(class_overrides or {})
        self.objects: Dict[str, SceneObject] = {}
        self.build()

    # ------------------------------------------------------------------
    # discovery
    # ------------------------------------------------------------------

    def build(self) -> None:
        from pxr import Usd, UsdPhysics

        self.objects = {}
        self._mesh_cache = {}
        root = self._stage.GetPrimAtPath(self.root_path)
        if not root or not root.IsValid():
            raise ValueError(f'Object root prim not found: {self.root_path}')
        for placement in root.GetChildren():
            bodies = []
            joint_bodies = set()
            for prim in Usd.PrimRange(placement):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI) or DEFORMABLE_BODY_API in applied_schemas(prim):
                    bodies.append(prim)
                if prim.IsA(UsdPhysics.Joint):
                    joint = UsdPhysics.Joint(prim)
                    for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                        joint_bodies.update(str(t) for t in rel.GetTargets())
            if not bodies:
                self._register(placement.GetName(), placement, None, joint_bodies)
                continue
            single = len(bodies) == 1
            for body in bodies:
                generated = placement.GetName() if single else f'{placement.GetName()}.{body.GetName()}'
                self._register(generated, placement, body, joint_bodies)

    def _register(self, generated_id: str, placement, body, joint_bodies) -> None:
        from pxr import UsdPhysics

        object_id = self.aliases.get(generated_id, generated_id)
        if object_id in self.objects:
            raise ValueError(f'duplicate object id {object_id!r} under {self.root_path}')
        semantic_class = self.class_overrides.get(object_id) or self.class_overrides.get(generated_id)
        if semantic_class is None:
            semantic_class = find_semantic_class(body) if body is not None else find_semantic_class(placement)
            if semantic_class is None and body is not None:
                # A placement-level label (or one on an intermediate Xform) applies to a lone body.
                semantic_class = read_semantic_class(placement)
        soft = body is not None and DEFORMABLE_BODY_API in applied_schemas(body)
        body_path = str(body.GetPath()) if body is not None and not soft else None
        rigid_enabled = kinematic = False
        deformable_enabled = False
        if soft:
            def attr(name):
                a = body.GetAttribute('omniphysics:' + name)
                return a.Get() if a else None
            deformable_enabled = attr('deformableBodyEnabled') is not False
            kinematic = bool(attr('kinematicEnabled'))
        elif body is not None:
            enabled_attr = UsdPhysics.RigidBodyAPI(body).GetRigidBodyEnabledAttr()
            value = enabled_attr.Get() if enabled_attr else None
            rigid_enabled = True if value is None else bool(value)
            kin_attr = UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr()
            kinematic = bool(kin_attr.Get()) if kin_attr and kin_attr.HasAuthoredValue() else False
        obj = SceneObject(
            object_id=object_id,
            semantic_class=semantic_class,
            placement_path=str(placement.GetPath()),
            body_path=body_path,
            rigid_body_enabled=rigid_enabled,
            deformable_path=str(body.GetPath()) if soft else None,
            deformable_enabled=deformable_enabled,
            pickable=False,
            articulated=body_path in joint_bodies if body_path else False,
            kinematic=kinematic,
            carry_mode=CARRY_UPRIGHT if semantic_class in self.upright_classes else CARRY_SNAP,
            round_top=semantic_class in self.round_classes,
            fragile=semantic_class in self.fragile_classes,
            pickable_class=semantic_class in self.pickable_classes,
        )
        obj.refresh_pickable()
        self.objects[object_id] = obj

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------

    def get(self, object_id: str) -> Optional[SceneObject]:
        return self.objects.get(object_id)

    def ids_by_class(self, semantic_class: str) -> List[str]:
        return [o.object_id for o in self.objects.values() if o.semantic_class == semantic_class]

    def pickable_ids(self, classes: Optional[Sequence[str]] = None) -> List[str]:
        wanted = set(classes) if classes else None
        return [
            o.object_id
            for o in self.objects.values()
            if o.pickable and (wanted is None or o.semantic_class in wanted)
        ]

    def articulated_ids(self) -> List[str]:
        return [o.object_id for o in self.objects.values() if o.articulated]

    def dynamic_ids(self) -> List[str]:
        """Free dynamic bodies (pickable or not), e.g. for CCD or monitoring."""
        return [o.object_id for o in self.objects.values() if o.dynamic]

    measured_world_transform = staticmethod(world_transform)

    def fragile_ids(self) -> List[str]:
        return [o.object_id for o in self.objects.values() if o.fragile]

    def prim(self, object_id: str):
        obj = self.objects[object_id]
        return self._stage.GetPrimAtPath(obj.anchor_path())

    def position(self, object_id: str):
        import numpy as np

        return np.asarray(self.measured_world_transform(self.prim(object_id)).ExtractTranslation())

    def bbox(self, object_id: str):
        """World AABB of the object's body (or placement) as two numpy arrays."""
        import numpy as np

        low, high = world_bbox(self.prim(object_id))
        return np.array(low, dtype=float), np.array(high, dtype=float)

    def surface_bounds(self, object_id: str):
        """Tight measured surface bounds for physical motion/release checks.

        A rotated local enclosing box has empty corners below a round dish.
        Use every visible mesh vertex, or primitive extent corners, instead.
        This does not change the benchmark's existing ``bbox`` predicates.
        """
        import numpy as np

        points = self.surface_points(object_id, max_points=2**31-1)
        if points is None or not len(points) or not np.isfinite(points).all():
            raise ValueError(f'{object_id}: measured surface geometry unavailable')
        return points.min(axis=0), points.max(axis=0)

    def distance(self, object_id: str, point, metric: str = 'origin') -> float:
        """Distance from `point` to the object.

        'origin': transform origin (legacy); 'bbox': world AABB (0 inside); 'mesh': nearest visible
        surface vertex (thinned), which tells a spoon lying in a bowl from the bowl and a vase from
        the book it stands on. Falls back to the next coarser metric when geometry is unavailable.
        """
        import numpy as np

        point = np.asarray(point, dtype=float)
        if metric == 'origin':
            return float(np.linalg.norm(self.position(object_id) - point))
        if metric == 'bbox':
            low, high = self.bbox(object_id)
            if not np.isfinite(low).all() or not np.isfinite(high).all():
                return self.distance(object_id, point, 'origin')
            return aabb_distance(low, high, point)
        if metric == 'mesh':
            points = self.surface_points(object_id)
            if points is None or len(points) == 0:
                return self.distance(object_id, point, 'bbox')
            return float(np.sqrt(((points - point) ** 2).sum(axis=1).min()))
        raise ValueError(f'unknown distance metric: {metric}')

    def surface_points(self, object_id: str, max_points: int = MESH_SAMPLE_POINTS):
        """World-space sample of the object's visible surface vertices (cached per mesh, thinned)."""
        import numpy as np

        obj = self.objects[object_id]
        samples = self._mesh_samples(obj, max_points)
        if not samples:
            return None
        chunks = []
        for path, local in samples:
            matrix = np.asarray(self.measured_world_transform(self._stage.GetPrimAtPath(path)), dtype=float)
            chunks.append(local @ matrix[:3, :3] + matrix[3, :3])
        return np.concatenate(chunks)

    def _mesh_samples(self, obj: SceneObject, max_points: int):
        from pxr import UsdGeom
        import numpy as np

        cache = getattr(self, '_mesh_cache', None)
        if cache is None:
            cache = self._mesh_cache = {}
        key = (obj.object_id, max_points)
        if key in cache:
            return cache[key]
        from pxr import Usd

        gprims = []
        for prim in Usd.PrimRange(self._stage.GetPrimAtPath(obj.anchor_path())):
            if not prim.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
                continue
            purpose = UsdGeom.Imageable(prim).ComputePurpose()
            if purpose not in ('default', 'render'):
                continue
            if prim.IsA(UsdGeom.Mesh):
                points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                if not points:
                    continue
                gprims.append((str(prim.GetPath()), np.asarray(points, dtype=float)))
            else:
                extent = UsdGeom.Boundable(prim).ComputeExtent(Usd.TimeCode.Default())
                if extent is None or len(extent) != 2:
                    continue
                low, high = np.asarray(extent[0], dtype=float), np.asarray(extent[1], dtype=float)
                corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
                gprims.append((str(prim.GetPath()), corners))
        total = sum(len(points) for _, points in gprims)
        samples = []
        for path, points in gprims:
            budget = max(8, int(max_points * len(points) / max(total, 1)))
            stride = max(1, int(np.ceil(len(points) / budget)))
            samples.append((path, np.ascontiguousarray(points[::stride])))
        cache[key] = samples
        return samples

    def volume(self, object_id: str) -> float:
        import numpy as np

        low, high = self.bbox(object_id)
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            return float('inf')
        return float(np.prod(np.maximum(high - low, 1e-6)))

    def nearest_pickable(
        self, position, classes: Optional[Sequence[str]] = None, metric: str = 'origin',
        tie_margin: float = 0.03, exclude: Sequence[str] = (),
    ) -> Tuple[Optional[str], float]:
        """Nearest pickable object under `metric`. Candidates within `tie_margin` of the nearest
        distance are resolved in favour of the smaller object (a spoon lying in a bowl beats the
        bowl whose rim is equally close). This is selection metadata; holding still requires physical contact.
        `exclude` removes ids from the candidates (objects an access check refused)."""
        excluded = set(exclude)
        ranked = sorted((self.distance(object_id, position, metric), object_id) for object_id in self.pickable_ids(classes)
                        if object_id not in excluded)
        if not ranked:
            return None, float('inf')
        best_dist, best_id = ranked[0]
        if metric != 'origin' and tie_margin > 0:
            tied = [oid for dist, oid in ranked if dist <= best_dist + tie_margin]
            if len(tied) > 1:
                best_id = min(tied, key=self.volume)
                best_dist = next(dist for dist, oid in ranked if oid == best_id)
        return best_id, best_dist

    def set_present(self, object_id: str, present: bool) -> None:
        obj = self.objects[object_id]
        obj.present = bool(present)
        obj.refresh_pickable()

    def snapshot(self) -> Dict[str, dict]:
        """Serializable per-object state for privileged logs (never agent observations)."""
        return {
            o.object_id: {
                'class': o.semantic_class, 'pickable': o.pickable, 'present': o.present,
                'articulated': o.articulated, 'fragile': o.fragile,
                'motion_model': ('deformable' if o.deformable_path else 'rigid' if o.body_path else 'static'),
                'body_path': o.body_path, 'deformable_path': o.deformable_path,
            }
            for o in self.objects.values()
        }
