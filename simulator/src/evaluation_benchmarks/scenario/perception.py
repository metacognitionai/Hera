"""Visibility-gated discovery and grasp access checks (MECH §1, §6).

The policy must learn where things are from its cameras: a joint-open event must not put the
drawer contents on the known-object list, and a comb behind a closed drawer front must not be
accessible through the panel. Passing this visibility/access check permits a request;
only a separate physical contact observation can confirm a rigid grasp.

* `CameraModel` — pinhole frustum of a robot camera (USD convention: looks along local -Z, +Y
  up), posed from its USD prim or from a callable.
* `VisibilityTracker` — an object becomes *known* the first time a camera *recognises* it (below).
  `known_objects()` is the policy-facing list (id, class, first/last seen sim time); privileged
  detail stays in the log.
* `VisibilityTracker.access_check(object_id)` — the `GraspManager.access_check` hook: refuses
  unseen objects and through-panel grasps (the segment from the gripper's approach point to the
  object's nearest surface is blocked by a collider that is not the object, the robot or the held
  object).

Recognition (per camera, per update; all four must hold, every threshold configurable):

1. the camera is within `max_recognition_distance_m` (default 3.5 m; `CameraModel.recognition_range_m`
   overrides it per camera) of the object's bounding-box centre;
2. at least `min_visible_points` (3) of the object's samples are *unoccluded*: inside the frustum
   and the first collider on the camera ray is the object itself, nothing, or something beyond
   the point (a sample on the object's far side counts: the ray stops on the object's own near
   face, which is what the camera sees);
3. those are at least `min_visible_fraction` (25 %) of all its samples, so a sliver through a
   doorway gap or a corner poking into the frame is not enough;
4. the unoccluded samples span at least `min_extent_px` (20 px) on the image (the larger side of
   their projected bounding rectangle at the camera's `resolution`), i.e. the object is big
   enough in the picture for a detector. With the Stretch head camera (360 x 640, 463 px focal) an
   11 cm perfume bottle is 11 px at 4.6 m and 51 px at 1 m, so it is recognisable to about 2.5 m;
   the toy car (11 x 5 cm) to about 2.5 m side-on and 1.1 m end-on. Measured on the real scene
   (tests/sim_perception_recognition_probe.py): at 24 px the toy car was already refused inside
   the study at 1.25 m end-on (19.9 px), at 16 px the toy car through the study door from the
   hallway (12.9 px at 1.9 m) is still refused.

The first rule set (one sample, any distance) let the rollout recognise the toy car from Bedroom 1
on 1 of 24 samples in the gripper camera and the perfume and caddy from the hallway at 4.6 m on 1
of 24 samples.

Scene queries see colliders only (not visual meshes), so occlusion follows the collision
geometry: the vanity's drawer front and carcass panels are box colliders (DESIGN §2.2), which is
exactly what has to occlude. Uses `scenario.geometry.Raycaster` — `PhysxRaycaster` in the sim,
`FunctionRaycaster` fakes in tests. Pure numpy apart from reading prim transforms through pxr
(deferred import).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..manipulation.grasp import GraspResult
from .geometry import PathPrefixes, RayHit, Raycaster, belongs_to, hit_belongs_to

#: Generic refusal reasons (the privileged detail goes to the event log / `last_access`).
NOT_OBSERVED = 'not_observed'
OBSTRUCTED = 'obstructed'

#: Recognition defaults (`VisibilityTracker`; module docstring "Recognition"). Chosen so a
#: glimpse cannot identify an object: the kujiale_0228 reference rollout recognised the toy car
#: from Bedroom 1 on 1 of 24 samples in the gripper camera, and the perfume and caddy from the
#: hallway 4.6 m away on 1 of 24 (dev_log 2026-09-29 stage 3a/3b). Measured against the scene
#: in tests/sim_perception_recognition_probe.py (outputs/audit/perception_recognition_probe.json).
DEFAULT_MIN_VISIBLE_POINTS = 3          # unoccluded samples, at least
DEFAULT_MIN_VISIBLE_FRACTION = 0.25     # of all the object's samples (out-of-frame ones count as unseen)
DEFAULT_MIN_EXTENT_PX = 20.0            # image-plane extent of the unoccluded samples (larger side)
DEFAULT_MAX_RECOGNITION_M = 3.5         # camera to object centre
DEFAULT_RESOLUTION = (640, 480)         # (width, height) px when the camera model is not told


def _belongs(path: str, prefixes: Iterable[str]) -> bool:
    """Deprecated alias of `scenario.geometry.belongs_to` (kept for importers)."""
    return belongs_to(path, prefixes)


def hit_is(hit: Optional[RayHit], prefixes: Iterable[str]) -> bool:
    """`scenario.geometry.hit_belongs_to` (the one path-boundary-aware prefix rule)."""
    return hit_belongs_to(hit, prefixes if isinstance(prefixes, PathPrefixes) else list(prefixes))


def chain_access_checks(*checks: Optional[Callable[[str], Optional[GraspResult]]]) -> Callable[[str], Optional[GraspResult]]:
    """Combine several `access_check` hooks: the first refusal wins, None when all allow."""
    active = [c for c in checks if c is not None]

    def check(object_id: str) -> Optional[GraspResult]:
        for fn in active:
            result = fn(object_id)
            if result is not None and not result.ok:
                return result
        return None

    return check


# ----------------------------------------------------------------------
# cameras
# ----------------------------------------------------------------------

@dataclass
class CameraModel:
    """Pinhole frustum. `hfov_deg`/`vfov_deg` are full angles, `near`/`far` metres, `resolution`
    the rendered image (width, height) in pixels (the robot sensor config's value; it sets the
    pixel scale of the recognition size test), `recognition_range_m` an optional per-camera cap on
    the recognition distance (None: the tracker's `max_recognition_distance_m`).

    The pose comes from `pose_fn()` -> (position (3,), rotation (3, 3) camera-to-world, columns =
    camera x (right), y (up), z (backwards: the camera looks along -z)), or else from the world
    transform of `prim_path` on `stage` (USD camera convention; scale removed).
    """

    prim_path: Optional[str] = None
    hfov_deg: float = 69.0
    vfov_deg: float = 42.0
    near: float = 0.05
    far: float = 10.0
    stage: object = None
    pose_fn: Optional[Callable[[], Tuple[Sequence[float], np.ndarray]]] = None
    name: str = ''
    resolution: Tuple[int, int] = DEFAULT_RESOLUTION
    recognition_range_m: Optional[float] = None

    def __post_init__(self):
        if not self.name:
            self.name = (self.prim_path or 'camera').rsplit('/', 1)[-1]
        if not (0 < self.hfov_deg < 180 and 0 < self.vfov_deg < 180):
            raise ValueError('camera field of view must be within (0, 180) degrees')
        if not 0 <= self.near < self.far:
            raise ValueError('camera clipping range must satisfy 0 <= near < far')
        self.resolution = tuple(int(v) for v in (self.resolution or DEFAULT_RESOLUTION))
        if len(self.resolution) != 2 or min(self.resolution) <= 0:
            raise ValueError('camera resolution must be (width, height) > 0')
        if self.recognition_range_m is not None and float(self.recognition_range_m) <= 0:
            raise ValueError('camera recognition_range_m must be > 0 (or None)')

    @classmethod
    def from_usd(cls, stage, prim_path: str, name: str = '', near: Optional[float] = None,
                 far: Optional[float] = None, resolution: Optional[Sequence[int]] = None,
                 recognition_range_m: Optional[float] = None) -> 'CameraModel':
        """Frustum from a `UsdGeom.Camera`: fov from focal length and apertures, clipping range from
        `clippingRange` (Isaac 6 treats an unauthored range as near = 1 m, NEW_COMPAT 2026-09-29).
        USD cameras carry no pixel resolution: pass the sensor config's (default 640 x 480)."""
        from pxr import UsdGeom

        camera = UsdGeom.Camera(stage.GetPrimAtPath(prim_path))
        if not camera:
            raise ValueError(f'no UsdGeom.Camera at {prim_path}')
        focal = float(camera.GetFocalLengthAttr().Get())
        h_ap = float(camera.GetHorizontalApertureAttr().Get())
        v_ap = float(camera.GetVerticalApertureAttr().Get())
        clip = camera.GetClippingRangeAttr().Get()
        hfov = math.degrees(2 * math.atan(h_ap / (2 * focal)))
        vfov = math.degrees(2 * math.atan(v_ap / (2 * focal)))
        return cls(prim_path=prim_path, hfov_deg=hfov, vfov_deg=vfov,
                   near=float(clip[0]) if near is None else float(near),
                   far=float(clip[1]) if far is None else float(far), stage=stage, name=name,
                   resolution=tuple(resolution) if resolution is not None else DEFAULT_RESOLUTION,
                   recognition_range_m=recognition_range_m)

    def focal_px(self) -> Tuple[float, float]:
        """(fx, fy): pinhole focal lengths in pixels, (W/2)/tan(hfov/2) and (H/2)/tan(vfov/2)."""
        width, height = self.resolution
        return (width / 2.0 / math.tan(math.radians(self.hfov_deg) / 2.0),
                height / 2.0 / math.tan(math.radians(self.vfov_deg) / 2.0))

    def project(self, points, pose=None) -> np.ndarray:
        """(N, 2) image coordinates in pixels (u right, v down, origin top-left) of world points in
        front of the camera (NaN for points at or behind the image plane)."""
        local = self.to_camera(points, pose)
        depth = -local[:, 2]
        fx, fy = self.focal_px()
        width, height = self.resolution
        with np.errstate(divide='ignore', invalid='ignore'):
            u = width / 2.0 + fx * local[:, 0] / depth
            v = height / 2.0 - fy * local[:, 1] / depth
        bad = depth <= 1e-9
        u[bad] = np.nan
        v[bad] = np.nan
        return np.column_stack([u, v])

    def pose(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.pose_fn is not None:
            position, rotation = self.pose_fn()
            return np.asarray(position, dtype=float), np.asarray(rotation, dtype=float)
        if self.stage is None or self.prim_path is None:
            raise ValueError(f'camera {self.name}: needs pose_fn or (stage, prim_path)')
        from pxr import Gf

        from ..manipulation.semantics import world_transform

        transform = Gf.Transform(world_transform(self.stage.GetPrimAtPath(self.prim_path)))
        quat = transform.GetRotation().GetQuat()
        w, (x, y, z) = quat.GetReal(), quat.GetImaginary()
        rotation = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        return np.array(transform.GetTranslation(), dtype=float), rotation

    def to_camera(self, points, pose=None) -> np.ndarray:
        position, rotation = pose if pose is not None else self.pose()
        return (np.atleast_2d(np.asarray(points, dtype=float)) - position) @ rotation

    def in_frustum(self, points, pose=None, max_range: Optional[float] = None) -> np.ndarray:
        """Boolean mask: which world points project inside the image and the clipping range."""
        local = self.to_camera(points, pose)
        depth = -local[:, 2]
        far = self.far if max_range is None else min(self.far, float(max_range))
        with np.errstate(divide='ignore', invalid='ignore'):
            ok = (depth >= self.near) & (depth <= far)
            ok &= np.abs(local[:, 0]) <= depth * math.tan(math.radians(self.hfov_deg) / 2)
            ok &= np.abs(local[:, 1]) <= depth * math.tan(math.radians(self.vfov_deg) / 2)
        return ok


# ----------------------------------------------------------------------
# visibility tracker
# ----------------------------------------------------------------------

class VisibilityTracker:
    """Known-object set fed only by camera visibility (MECH §6).

    `objects` is an `ObjectRegistry` (or anything with `get`, `objects`, `bbox`,
    `surface_points`). `object_ids` defaults to every registered rigid body that is not part of an
    articulated appliance. `ignore_prefixes` are skipped by every ray (the robot: its cameras sit
    inside its own head/wrist colliders). `held_object()` (optional callable) names the object the
    robot holds, which is ignored by the access check's segments.

    `update(sim_time)` runs at most every `interval_s` of simulation time (`force=True` overrides)
    and returns the ids discovered in that update. An object is *recognised* by a camera when the
    four rules of the module docstring hold: within `max_recognition_distance_m` of the camera
    (`CameraModel.recognition_range_m` per camera), at least `min_visible_points` unoccluded samples
    that are at least `min_visible_fraction` of its samples, spanning at least `min_extent_px` on
    the image. A sample is unoccluded when it is inside the frustum (and within `max_range_m` depth,
    if given) and the first collider hit on the ray to it (cast `hit_epsilon` beyond the point) is
    the object itself, nothing, or something farther than the point minus `hit_epsilon`. Set
    ``min_visible_points=1, min_visible_fraction=0, min_extent_px=0, max_recognition_distance_m=None``
    for the original one-sample rule.
    """

    def __init__(self, cameras: Sequence[CameraModel], raycaster: Raycaster, objects, object_ids: Optional[Sequence[str]] = None,
                 interval_s: float = 0.2, samples_per_object: int = 24,
                 min_visible_points: int = DEFAULT_MIN_VISIBLE_POINTS,
                 hit_epsilon: float = 0.02, ignore_prefixes: Sequence[str] = (), max_range_m: Optional[float] = None,
                 event_log=None, held_object: Optional[Callable[[], Optional[str]]] = None,
                 tool_point: Optional[Callable[[], Sequence[float]]] = None,
                 approach_path: Optional[Callable[[], Sequence[Sequence[float]]]] = None,
                 require_known: bool = True, access_targets: int = 5,
                 extra_ignore: Optional[Callable[[str], Sequence[str]]] = None,
                 class_of: Optional[Callable[[str], Optional[str]]] = None,
                 min_visible_fraction: float = DEFAULT_MIN_VISIBLE_FRACTION,
                 min_extent_px: float = DEFAULT_MIN_EXTENT_PX,
                 max_recognition_distance_m: Optional[float] = DEFAULT_MAX_RECOGNITION_M):
        self.cameras = list(cameras)
        self.raycaster = raycaster
        self.objects = objects
        self._object_ids = list(object_ids) if object_ids is not None else None
        self.interval_s = float(interval_s)
        self.samples_per_object = int(samples_per_object)
        self.min_visible_points = max(1, int(min_visible_points))
        self.min_visible_fraction = float(min_visible_fraction)
        if not 0.0 <= self.min_visible_fraction <= 1.0:
            raise ValueError('min_visible_fraction must be within [0, 1]')
        self.min_extent_px = max(0.0, float(min_extent_px))
        self.max_recognition_distance_m = None if max_recognition_distance_m is None else float(max_recognition_distance_m)
        if self.max_recognition_distance_m is not None and self.max_recognition_distance_m <= 0:
            raise ValueError('max_recognition_distance_m must be > 0 (or None)')
        self.hit_epsilon = float(hit_epsilon)
        self.ignore_prefixes = tuple(ignore_prefixes)
        self.max_range_m = max_range_m
        self.event_log = event_log
        self.held_object = held_object
        self.tool_point = tool_point
        self.approach_path = approach_path
        self.require_known = bool(require_known)
        self.access_targets = int(access_targets)
        self.extra_ignore = extra_ignore
        self.class_of = class_of
        self.known: Dict[str, dict] = {}
        self.visible_now: set = set()
        self.last_update: Optional[float] = None
        self.last_stats: dict = {}
        self.last_access: Optional[dict] = None

    # -- bookkeeping -------------------------------------------------------

    def object_ids(self) -> List[str]:
        if self._object_ids is not None:
            return [i for i in self._object_ids if self.objects.get(i) is not None]
        return [o.object_id for o in self.objects.objects.values()
                if (o.body_path is not None or getattr(o, 'deformable_enabled', False)) and not o.articulated]

    def reset(self) -> None:
        """Forget everything seen (episode reset, MECH §8)."""
        self.known = {}
        self.visible_now = set()
        self.last_update = None
        self.last_stats = {}
        self.last_access = None

    def is_known(self, object_id: str) -> bool:
        return object_id in self.known

    def mark_known(self, ids, sim_time: float = 0.0, how: str = 'preset') -> List[str]:
        """Record objects as known without a camera sighting: a skill preset's backstory (eval-modes design
        §7.2; the item held or handed over in the backstory, or a declared ``known_objects`` entry, which the
        evaluator lists as a MECH relaxation). Logged as ``object_known_preset``; returns the ids added."""
        added = []
        for object_id in ids:
            if object_id in self.known or self.objects.get(object_id) is None:
                continue
            t = round(float(sim_time), 4)
            self.known[object_id] = {'class': self._class(object_id), 'first_seen': t, 'last_seen': t, 'camera': None,
                                     'distance_m': None, 'visible_fraction': None, 'extent_px': None, 'how': str(how)}
            added.append(object_id)
        if added and self.event_log is not None:
            self.event_log.log('object_known_preset', objects=added, how=how, sim_time_s=round(float(sim_time), 4))
        return added

    def known_objects(self) -> List[dict]:
        """Policy-facing: what the robot has seen (id, semantic class, first/last seen sim time).
        No poses, no hidden objects."""
        rows = [{'object_id': k, 'class': v['class'], 'first_seen': v['first_seen'], 'last_seen': v['last_seen']}
                for k, v in self.known.items()]
        return sorted(rows, key=lambda r: (r['first_seen'], r['object_id']))

    def _class(self, object_id: str) -> Optional[str]:
        if self.class_of is not None:
            return self.class_of(object_id)
        obj = self.objects.get(object_id)
        return getattr(obj, 'semantic_class', None) if obj is not None else None

    def _paths(self, object_id: str) -> List[str]:
        obj = self.objects.get(object_id)
        if obj is None:
            return []
        return [p for p in dict.fromkeys((obj.body_path, obj.placement_path)) if p]

    def _held_paths(self) -> List[str]:
        held = self.held_object() if self.held_object is not None else None
        return self._paths(held) if held else []

    # -- sampling ----------------------------------------------------------

    def samples(self, object_id: str) -> np.ndarray:
        """Deterministic world-space sample points on the object: evenly strided visible-surface
        vertices plus the bounding-box centre; bounding-box corners (shrunk 10 % toward the centre)
        and face centres when no mesh is available."""
        low, high = (np.asarray(v, dtype=float) for v in self.objects.bbox(object_id))
        finite = np.isfinite(low).all() and np.isfinite(high).all()
        center = (low + high) / 2.0 if finite else None
        surface = self.objects.surface_points(object_id)
        if surface is not None and len(surface):
            surface = np.asarray(surface, dtype=float)
            count = max(1, self.samples_per_object - (1 if center is not None else 0))
            index = np.unique(np.linspace(0, len(surface) - 1, num=min(count, len(surface))).round().astype(int))
            points = surface[index]
            return np.vstack([points, center[None]]) if center is not None else points
        if center is None:
            return np.zeros((0, 3))
        half = (high - low) / 2.0 * 0.9
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float) * half
        faces = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float) * half
        return np.vstack([center[None], center + faces, center + corners])

    # -- visibility --------------------------------------------------------

    def _point_visible(self, origin, point, object_paths, ignore) -> Tuple[bool, Optional[RayHit]]:
        delta = np.asarray(point, dtype=float) - origin
        distance = float(np.linalg.norm(delta))
        if distance < 1e-6:
            return True, None
        hit = self.raycaster.cast(origin, delta / distance, distance + self.hit_epsilon, ignore)
        if hit is None or hit_is(hit, object_paths) or hit.distance >= distance - self.hit_epsilon:
            return True, hit
        return False, hit

    def recognition_criteria(self) -> dict:
        """The active recognition thresholds (privileged; logged with the assembly record)."""
        return {'min_visible_points': self.min_visible_points, 'min_visible_fraction': self.min_visible_fraction,
                'min_extent_px': self.min_extent_px, 'max_recognition_distance_m': self.max_recognition_distance_m,
                'samples_per_object': self.samples_per_object, 'max_range_m': self.max_range_m}

    def _needed_points(self, n_samples: int) -> int:
        """Unoccluded samples needed for an object with `n_samples` samples (count and fraction rules)."""
        return max(self.min_visible_points, int(math.ceil(self.min_visible_fraction * n_samples - 1e-9)))

    @staticmethod
    def _extent(pixels: np.ndarray) -> float:
        """Larger side (px) of the bounding rectangle of projected points (0 for fewer than 2)."""
        pixels = pixels[np.isfinite(pixels).all(axis=1)] if len(pixels) else pixels
        if len(pixels) < 2:
            return 0.0
        return float(np.max(np.ptp(pixels, axis=0)))

    def _camera_visibility(self, camera: CameraModel, points: np.ndarray, center: np.ndarray, object_paths,
                           ignore, needed: int, stop_early: bool) -> dict:
        """One camera's view of one object: counts, fraction, extent and the rule that failed."""
        pose = camera.pose()
        distance = float(np.linalg.norm(center - pose[0]))
        limit = camera.recognition_range_m if camera.recognition_range_m is not None else self.max_recognition_distance_m
        row = {'camera': camera.name, 'distance_m': round(distance, 3), 'in_frustum': 0, 'visible_points': 0,
               'visible_fraction': 0.0, 'extent_px': 0.0, 'rays': 0, 'blockers': {}, 'recognized': False, 'reason': None}
        too_far = limit is not None and distance > limit
        if too_far and stop_early:
            row['reason'] = 'too_far'  # no rays: nothing this far is recognised
            return row
        mask = camera.in_frustum(points, pose, self.max_range_m)
        in_view = points[mask]
        row['in_frustum'] = int(len(in_view))
        if len(in_view) < needed and stop_early:
            row['reason'] = 'not_in_view' if not len(in_view) else 'too_few_in_view'
            return row
        pixels = camera.project(in_view, pose) if len(in_view) else np.zeros((0, 2))
        visible_index: List[int] = []
        for i, point in enumerate(in_view):
            if stop_early and len(visible_index) + (len(in_view) - i) < needed:
                break  # the remaining samples cannot reach the count any more
            row['rays'] += 1
            ok, hit = self._point_visible(pose[0], point, object_paths, ignore)
            if ok:
                visible_index.append(i)
                if stop_early and len(visible_index) >= needed and self._extent(pixels[visible_index]) >= self.min_extent_px:
                    break
            elif hit is not None:
                row['blockers'][hit.path] = row['blockers'].get(hit.path, 0) + 1
        seen = len(visible_index)
        extent = self._extent(pixels[visible_index]) if seen else 0.0
        row.update(visible_points=seen, visible_fraction=round(seen / max(1, len(points)), 4), extent_px=round(extent, 1))
        if too_far:
            row['reason'] = 'too_far'
        elif not len(in_view):
            row['reason'] = 'not_in_view'
        elif seen < max(1, self.min_visible_points):
            row['reason'] = 'too_few_visible'
        elif seen < needed:
            row['reason'] = 'fraction_below_min'
        elif extent < self.min_extent_px:
            row['reason'] = 'too_small_in_image'
        else:
            row['recognized'] = True
        return row

    def visibility(self, object_id: str, cameras: Optional[Sequence[CameraModel]] = None, stop_early: bool = True) -> dict:
        """Test one object now (privileged detail). Returns {'visible' (= recognised by a camera),
        'camera', 'points', 'in_frustum', 'visible_points', 'visible_fraction', 'extent_px',
        'distance_m', 'reason' (the failed rule of the best camera, None when recognised),
        'blockers': {collider path: count}, 'rays', 'per_camera': [...]}. Counts are summed over
        cameras; the fraction / extent / distance are those of the recognising (or best) camera.
        `stop_early=False` casts every in-frustum ray (full counts for diagnostics); the decision is
        the same either way."""
        points = self.samples(object_id)
        object_paths = self._paths(object_id)
        ignore = self.ignore_prefixes
        out = {'visible': False, 'camera': None, 'points': int(len(points)), 'in_frustum': 0, 'visible_points': 0,
               'visible_fraction': 0.0, 'extent_px': 0.0, 'distance_m': None, 'reason': 'not_in_view',
               'blockers': {}, 'rays': 0, 'per_camera': []}
        if not len(points):
            out['reason'] = 'no_samples'
            return out
        low, high = (np.asarray(v, dtype=float) for v in self.objects.bbox(object_id))
        center = (low + high) / 2.0 if np.isfinite(low).all() and np.isfinite(high).all() else points.mean(axis=0)
        needed = self._needed_points(len(points))
        best = None
        for camera in (cameras if cameras is not None else self.cameras):
            row = self._camera_visibility(camera, points, center, object_paths, ignore, needed, stop_early)
            out['per_camera'].append({k: v for k, v in row.items() if k != 'blockers'})
            out['in_frustum'] += row['in_frustum']
            out['visible_points'] += row['visible_points']
            out['rays'] += row['rays']
            for path, count in row['blockers'].items():
                out['blockers'][path] = out['blockers'].get(path, 0) + count
            if best is None or (row['recognized'], row['visible_points'], row['extent_px']) > \
                    (best['recognized'], best['visible_points'], best['extent_px']):
                best = row
            if row['recognized'] and stop_early:
                break
        if best is not None:
            out.update(visible_fraction=best['visible_fraction'], extent_px=best['extent_px'],
                       distance_m=best['distance_m'], reason=best['reason'])
            if best['recognized']:
                out.update(visible=True, camera=best['camera'], reason=None)
        return out

    def points_visibility(self, points, paths: Sequence[str], center=None, *, cameras=None) -> dict:
        """`visibility` for anything that is not a registered object - sample points (world) and the collider paths that
        count as itself (a character's capsule, a door's leaf: H01's occupancy sighting), under the same four rules.
        Returns {'visible', 'camera', 'distance_m', 'reason'}."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        out = {'visible': False, 'camera': None, 'distance_m': None, 'reason': 'no_samples'}
        if not len(points):
            return out
        center = points.mean(axis=0) if center is None else np.asarray(center, dtype=float)
        needed = self._needed_points(len(points))
        best = None
        for camera in self.cameras if cameras is None else cameras:
            row = self._camera_visibility(camera, points, center, list(paths), self.ignore_prefixes, needed, True)
            if best is None or (row['recognized'], row['visible_points']) > (best['recognized'], best['visible_points']):
                best = row
            if row['recognized']:
                break
        if best is None:
            out['reason'] = 'no_cameras'
            return out
        out.update(visible=bool(best['recognized']), camera=best['camera'] if best['recognized'] else None,
                   distance_m=best['distance_m'], reason=None if best['recognized'] else best['reason'])
        return out

    def update(self, sim_time: float, force: bool = False) -> List[str]:
        """Refresh visibility (rate-limited to `interval_s` of sim time). Returns newly known ids."""
        sim_time = float(sim_time)
        if not force and self.last_update is not None and sim_time - self.last_update < self.interval_s - 1e-9:
            return []
        self.last_update = sim_time
        held = self.held_object() if self.held_object is not None else None
        discovered, visible, rays = [], set(), 0
        for object_id in self.object_ids():
            obj = self.objects.get(object_id)
            if obj is None or not getattr(obj, 'present', True):
                continue
            if object_id == held and object_id in self.known:
                visible.add(object_id)  # in the robot's own gripper
                self.known[object_id]['last_seen'] = sim_time
                continue
            result = self.visibility(object_id)
            rays += result['rays']
            if not result['visible']:
                continue
            visible.add(object_id)
            record = self.known.get(object_id)
            if record is None:
                record = self.known[object_id] = {
                    'class': self._class(object_id), 'first_seen': round(sim_time, 4), 'last_seen': round(sim_time, 4),
                    'camera': result['camera'], 'distance_m': result['distance_m'],
                    'visible_fraction': result['visible_fraction'], 'extent_px': result['extent_px']}
                discovered.append(object_id)
                if self.event_log is not None:
                    self.event_log.log('object_discovered', object_id=object_id, semantic_class=record['class'],
                                       sim_time_s=round(sim_time, 4), camera=result['camera'],
                                       visible_points=result['visible_points'], samples=result['points'],
                                       visible_fraction=result['visible_fraction'], extent_px=result['extent_px'],
                                       distance_m=result['distance_m'])
            else:
                record['last_seen'] = round(sim_time, 4)
        self.visible_now = visible
        self.last_stats = {'sim_time': round(sim_time, 4), 'rays': rays, 'visible': sorted(visible),
                           'discovered': discovered}
        return discovered

    # -- access check ------------------------------------------------------

    def _segment_clear(self, start, end, allowed_paths, ignore) -> Tuple[bool, Optional[RayHit]]:
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length < 1e-6:
            return True, None
        hit = self.raycaster.cast(start, delta / length, length, ignore)
        if hit is None or hit_is(hit, allowed_paths) or hit.distance >= length - 1e-4:
            return True, hit
        return False, hit

    def access_targets_for(self, object_id: str, tool) -> np.ndarray:
        """Candidate target points: the `access_targets` surface samples nearest to the tool, the
        top-centre and the centre of the bounding box, each pulled 3 mm toward the centre so the
        segment ends inside the object rather than grazing its surface."""
        low, high = (np.asarray(v, dtype=float) for v in self.objects.bbox(object_id))
        center = (low + high) / 2.0
        surface = self.objects.surface_points(object_id)
        candidates = []
        if surface is not None and len(surface):
            surface = np.asarray(surface, dtype=float)
            order = np.argsort(((surface - tool) ** 2).sum(axis=1))[: max(1, self.access_targets)]
            candidates.extend(surface[order])
        else:
            candidates.append(np.clip(tool, low, high))
        candidates.append(np.array([center[0], center[1], high[2]]))
        candidates.append(center)
        out = []
        for point in candidates:
            direction = center - point
            norm = float(np.linalg.norm(direction))
            out.append(point + (direction / norm * min(0.003, norm) if norm > 1e-9 else 0.0))
        return np.asarray(out, dtype=float)

    def through_panel(self, object_id: str) -> Optional[dict]:
        """None when the gripper can reach the object without passing through a collider;
        otherwise a privileged record naming the blocking collider."""
        if self.approach_path is not None:
            path = [np.asarray(p, dtype=float) for p in self.approach_path()]
        elif self.tool_point is not None:
            path = [np.asarray(self.tool_point(), dtype=float)]
        else:
            return None  # no gripper pose known: nothing to test
        if not path:
            return None
        object_paths = self._paths(object_id)
        ignore = tuple(self.ignore_prefixes) + tuple(p for p in self._held_paths() if p not in object_paths)
        if self.extra_ignore is not None:
            ignore += tuple(self.extra_ignore(object_id) or ())
        for start, end in zip(path[:-1], path[1:]):  # the gripper itself must not reach through a panel
            ok, hit = self._segment_clear(start, end, object_paths, ignore)
            if not ok:
                return {'segment': 'approach', 'blocker': hit.path, 'distance': round(hit.distance, 4)}
        tool = path[-1]
        low, high = (np.asarray(v, dtype=float) for v in self.objects.bbox(object_id))
        if np.all(tool >= low) and np.all(tool <= high):
            return None  # the tool point is already inside the object's bounds
        blockers = {}
        for target in self.access_targets_for(object_id, tool):
            ok, hit = self._segment_clear(tool, target, object_paths, ignore)
            if ok:
                return None
            if hit is not None:
                blockers[hit.path] = round(hit.distance, 4)
        return {'segment': 'tool_to_object', 'blockers': blockers}

    def access_check(self, object_id: str) -> Optional[GraspResult]:
        """`GraspManager.access_check` hook: None allows the grasp; a refusal carries a generic
        reason ('not_observed' / 'obstructed'); the detail is in `last_access` and the log."""
        detail = None
        if self.require_known and object_id not in self.known:
            detail = {'object_id': object_id, 'reason': NOT_OBSERVED}
        else:
            blocked = self.through_panel(object_id)
            if blocked is not None:
                detail = {'object_id': object_id, 'reason': OBSTRUCTED, **blocked}
        self.last_access = detail or {'object_id': object_id, 'reason': None}
        if detail is None:
            return None
        # Not logged here: the nearest-object search calls this for every candidate (and the demo's
        # reach hint runs it every 30 steps); `GraspManager` logs the refusal it acts on.
        return GraspResult(False, detail['reason'], object_id)
