"""Planar geometry and scene-query helpers shared by the scenario mechanisms.

Everything here is pure numpy except `PhysxRaycaster`, which imports omni.physx lazily and is
only usable inside a running simulation. Tests pass a `Raycaster` fake (or a fake scene-query
interface to `PhysxRaycaster`) instead.

Scene-query prefix rule (one for every caller): a prim path is ignored / attributed to an object
when it equals a prefix or lies below it on a path boundary (`belongs_to`).

Conventions: world metres, Z up; yaw in radians about +Z, 0 = +X; 2-D points are (x, y).
Zones are `Zone` objects (axis-aligned box, polygon, or circle) so episode configuration can
describe them in JSON without code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np

Point2 = Tuple[float, float]


def wrap_angle(angle: float) -> float:
    """Wrap to (-pi, pi]."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def yaw_from_quat_wxyz(q: Sequence[float]) -> float:
    w, x, y, z = (float(v) for v in q)
    return float(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def heading_error(yaw: float, origin: Sequence[float], target: Sequence[float]) -> float:
    """Absolute angle (rad) between heading `yaw` at `origin` and the bearing to `target` (XY)."""
    bearing = math.atan2(float(target[1]) - float(origin[1]), float(target[0]) - float(origin[0]))
    return abs(wrap_angle(bearing - yaw))


def point_in_polygon(point: Sequence[float], polygon: Sequence[Sequence[float]]) -> bool:
    """Even-odd rule; points on an edge count as inside."""
    x, y = float(point[0]), float(point[1])
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = float(polygon[i][0]), float(polygon[i][1])
        x2, y2 = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
        # on-edge test
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(cross) < 1e-12 and min(x1, x2) - 1e-12 <= x <= max(x1, x2) + 1e-12 \
                and min(y1, y2) - 1e-12 <= y <= max(y1, y2) + 1e-12:
            return True
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def segments_intersect(p0: Sequence[float], p1: Sequence[float], q0: Sequence[float], q1: Sequence[float]) -> bool:
    """True when the closed 2-D segments p0-p1 and q0-q1 share a point."""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, c):
        return min(a[0], b[0]) - 1e-12 <= c[0] <= max(a[0], b[0]) + 1e-12 and \
            min(a[1], b[1]) - 1e-12 <= c[1] <= max(a[1], b[1]) + 1e-12

    d1, d2 = orient(q0, q1, p0), orient(q0, q1, p1)
    d3, d4 = orient(p0, p1, q0), orient(p0, p1, q1)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    return (abs(d1) < 1e-12 and on_segment(q0, q1, p0)) or (abs(d2) < 1e-12 and on_segment(q0, q1, p1)) or \
        (abs(d3) < 1e-12 and on_segment(p0, p1, q0)) or (abs(d4) < 1e-12 and on_segment(p0, p1, q1))


def crossing_direction(prev: Sequence[float], cur: Sequence[float], a: Sequence[float], b: Sequence[float]) -> int:
    """Signed crossing of the directed line segment a->b by the motion prev->cur.

    Returns +1 when the motion goes from the right side of a->b to its left side (counter-clockwise
    normal side), -1 for left to right, 0 when the swept motion does not cross the segment. Reaching
    the line counts (strictly one side before, on or past the line after); a point that starts on
    the line and moves off does not, so a robot parked on the line cannot fire it twice.
    """
    if not segments_intersect(prev[:2], cur[:2], a[:2], b[:2]):
        return 0
    side_prev = (b[0] - a[0]) * (prev[1] - a[1]) - (b[1] - a[1]) * (prev[0] - a[0])
    side_cur = (b[0] - a[0]) * (cur[1] - a[1]) - (b[1] - a[1]) * (cur[0] - a[0])
    if side_prev < 0 <= side_cur:
        return 1
    if side_prev > 0 >= side_cur:
        return -1
    return 0


@dataclass(frozen=True)
class Zone:
    """A 2-D floor zone: kind 'aabb' (low, high), 'polygon' (points) or 'circle' (center, radius).

    `z_range` optionally bounds the third coordinate for 3-D containment checks (e.g. a delivery
    zone above a desk top). Build from JSON with `Zone.from_config`.
    """

    kind: str
    points: Tuple[Point2, ...] = ()
    center: Optional[Point2] = None
    radius: float = 0.0
    z_range: Optional[Tuple[float, float]] = None
    name: str = ''

    @staticmethod
    def aabb(low: Sequence[float], high: Sequence[float], name: str = '', z_range=None) -> 'Zone':
        return Zone('aabb', ((float(low[0]), float(low[1])), (float(high[0]), float(high[1]))), name=name,
                    z_range=None if z_range is None else (float(z_range[0]), float(z_range[1])))

    @staticmethod
    def polygon(points: Iterable[Sequence[float]], name: str = '', z_range=None) -> 'Zone':
        return Zone('polygon', tuple((float(p[0]), float(p[1])) for p in points), name=name,
                    z_range=None if z_range is None else (float(z_range[0]), float(z_range[1])))

    @staticmethod
    def circle(center: Sequence[float], radius: float, name: str = '', z_range=None) -> 'Zone':
        return Zone('circle', center=(float(center[0]), float(center[1])), radius=float(radius), name=name,
                    z_range=None if z_range is None else (float(z_range[0]), float(z_range[1])))

    @staticmethod
    def from_config(cfg, name: str = '') -> 'Zone':
        """{'aabb': [[x0,y0],[x1,y1]]} | {'polygon': [[x,y],...]} | {'circle': {'center': [x,y], 'radius': r}}
        plus optional 'z_range': [z0, z1]. A bare [[x0,y0],[x1,y1]] list is an AABB."""
        if isinstance(cfg, (list, tuple)):
            return Zone.aabb(cfg[0], cfg[1], name=name)
        z = cfg.get('z_range')
        if 'aabb' in cfg:
            return Zone.aabb(cfg['aabb'][0], cfg['aabb'][1], name=name, z_range=z)
        if 'polygon' in cfg:
            return Zone.polygon(cfg['polygon'], name=name, z_range=z)
        if 'circle' in cfg:
            return Zone.circle(cfg['circle']['center'], cfg['circle']['radius'], name=name, z_range=z)
        raise ValueError(f'unknown zone config {cfg!r}')

    def contains(self, point: Sequence[float]) -> bool:
        x, y = float(point[0]), float(point[1])
        if self.z_range is not None and len(point) > 2:
            if not self.z_range[0] <= float(point[2]) <= self.z_range[1]:
                return False
        if self.kind == 'aabb':
            (x0, y0), (x1, y1) = self.points
            return x0 <= x <= x1 and y0 <= y <= y1
        if self.kind == 'polygon':
            return point_in_polygon((x, y), self.points)
        if self.kind == 'circle':
            return math.hypot(x - self.center[0], y - self.center[1]) <= self.radius
        raise ValueError(self.kind)

    def centroid(self) -> Point2:
        if self.kind == 'circle':
            return self.center
        pts = np.asarray(self.points, dtype=float)
        if self.kind == 'aabb':
            return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
        return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))

    def to_config(self) -> dict:
        out = {}
        if self.kind == 'aabb':
            out['aabb'] = [list(self.points[0]), list(self.points[1])]
        elif self.kind == 'polygon':
            out['polygon'] = [list(p) for p in self.points]
        else:
            out['circle'] = {'center': list(self.center), 'radius': self.radius}
        if self.z_range is not None:
            out['z_range'] = list(self.z_range)
        return out


def receive_point(pose) -> Optional[np.ndarray]:
    """Where a person takes an object handed to them, from a character pose dict
    (`characters.CharacterController.pose()`, DESIGN §2.3): its ``receive`` point when given (the lap
    when seated, the right hand when standing), else the ``lap`` of a seated pose, else the ``hand``,
    else the ``torso``; None when the pose has none of them (callers then use its planar ``xy``).

    The one definition of the handover range: `ScenarioManager` (which person may receive) and
    `scenario.handover.HandoverManager` (who actually takes it) both measure the episode's
    ``social.handover_range_m`` from the robot's tool point to this point, so an operator key and
    a policy action can never disagree about who is in range."""
    if not pose:
        return None
    candidates = [pose.get('receive')]
    if pose.get('state') == 'seated':
        candidates.append(pose.get('lap'))
    candidates += [pose.get('hand'), pose.get('torso')]
    for value in candidates:
        if value is not None:
            return np.asarray(value, dtype=float).reshape(-1)[:3]
    return None


def distance_point_to_polyline(point: Sequence[float], polyline: Sequence[Sequence[float]]) -> float:
    p = np.asarray(point[:2], dtype=float)
    best = math.inf
    pts = np.asarray([q[:2] for q in polyline], dtype=float)
    if len(pts) == 1:
        return float(np.linalg.norm(p - pts[0]))
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = 0.0 if not ab.any() else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


# ----------------------------------------------------------------------
# scene queries
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class RayHit:
    """First collider hit along a ray. `path` is the collider prim path, `body` the rigid body
    path when the collider belongs to one (else ''), `distance` in metres from the ray origin."""

    path: str
    distance: float
    position: Tuple[float, float, float]
    body: str = ''


def normalize_prefixes(prefixes: Iterable[str]) -> Tuple[str, ...]:
    """Prim-path prefixes without trailing '/' and without empties (``'/World/robot/'`` and
    ``'/World/robot'`` name the same subtree)."""
    if isinstance(prefixes, PathPrefixes):
        return prefixes.prefixes
    out = []
    for prefix in prefixes or ():
        prefix = str(prefix or '').rstrip('/')
        if prefix and prefix not in out:
            out.append(prefix)
    return tuple(out)


class PathPrefixes:
    """A compiled prefix set (`belongs_to` semantics) for the scene-query hot loops: one set lookup
    and one tuple ``startswith`` per path instead of re-normalising the prefixes per hit."""

    __slots__ = ('prefixes', '_exact', '_below')

    def __init__(self, prefixes: Iterable[str] = ()):
        self.prefixes = normalize_prefixes(prefixes)
        self._exact = frozenset(self.prefixes)
        self._below = tuple(p + '/' for p in self.prefixes)

    def __bool__(self) -> bool:
        return bool(self.prefixes)

    def covers(self, path: str) -> bool:
        return bool(path) and (path in self._exact or path.startswith(self._below))

    def covers_hit(self, collider: str, body: str = '') -> bool:
        return self.covers(collider) or (bool(body) and self.covers(body))


def belongs_to(path: str, prefixes: Iterable[str]) -> bool:
    """True when prim `path` is one of `prefixes` or lies below one, on a path boundary: prefix
    ``/World/robot`` covers both ``/World/robot`` and ``/World/robot/base_link``. The sibling
    ``/World/robot_1`` has a different prefix. Knock, perception, lidar and chase camera queries
    all use this rule."""
    compiled = prefixes if isinstance(prefixes, PathPrefixes) else PathPrefixes(prefixes)
    return compiled.covers(str(path or ''))


def hit_belongs_to(hit: Optional[RayHit], prefixes: Sequence[str]) -> bool:
    """True when the hit's collider or its rigid body is under one of `prefixes` (`belongs_to`)."""
    if hit is None:
        return False
    compiled = prefixes if isinstance(prefixes, PathPrefixes) else PathPrefixes(prefixes)
    return compiled.covers_hit(hit.path, hit.body)


class Raycaster(Protocol):
    def cast(self, origin: Sequence[float], direction: Sequence[float], max_distance: float,
             ignore_prefixes: Sequence[str] = ()) -> Optional[RayHit]:
        """Closest hit whose collider and body are not under any of `ignore_prefixes`
        (`belongs_to`, path-boundary aware)."""


def segment_first_hit(raycaster: Raycaster, start: Sequence[float], end: Sequence[float],
                      ignore_prefixes: Sequence[str] = ()) -> Optional[RayHit]:
    """First collider between `start` and `end` (exclusive of hits beyond `end`)."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length < 1e-9:
        return None
    return raycaster.cast(start, delta / length, length, ignore_prefixes)


def nearest_hit(hits: Iterable, ignore_prefixes: Sequence[str] = ()) -> Optional[RayHit]:
    """Closest of `hits` (PhysX ``RaycastHit``-likes with ``collision``, ``rigid_body``,
    ``distance``, ``position``) whose collider and body are not under `ignore_prefixes`.
    Pure: this is `PhysxRaycaster`'s filter, testable with plain objects."""
    prefixes = PathPrefixes(ignore_prefixes)
    best = None
    for hit in hits:
        path = str(getattr(hit, 'collision', '') or '')
        body = str(getattr(hit, 'rigid_body', '') or '')
        if prefixes and prefixes.covers_hit(path, body):
            continue
        distance = float(hit.distance)
        if best is None or distance < best[0]:
            best = (distance, path, body, hit)
    if best is None:
        return None
    distance, path, body, hit = best
    position = tuple(float(v) for v in getattr(hit, 'position', (math.nan,) * 3))
    return RayHit(path=path, distance=distance, position=position, body=body)


class PhysxRaycaster:
    """`Raycaster` over omni.physx scene queries (sim only), and the shared filtered raycast of
    every HERA scene query (knock line of sight, perception, `HeraScanLidar`, the chase camera):
    closest hit of ``raycast_all`` whose collider/body is not under an ignored prefix
    (`belongs_to`, path-boundary aware). Scene queries see colliders, not visual meshes, and are
    valid on physics-only steps. `raycast_all` is used so that hits on ignored prims (the robot
    itself, a held object, the characters) are skipped without re-casting.

    `scene_query` is the ``omni.physx`` scene-query interface (default: fetched lazily on the first
    cast, so constructing one before the simulation starts is safe); tests pass a fake with
    ``raycast_all(origin, direction, distance, report_fn)``.
    """

    def __init__(self, scene_query=None):
        self._sq = scene_query

    @property
    def scene_query(self):
        if self._sq is None:
            from omni.physx import get_physx_scene_query_interface

            self._sq = get_physx_scene_query_interface()
        return self._sq

    def _nearest(self, origin, direction, max_distance, prefixes: PathPrefixes):
        """(distance, collider path, body path, raw hit) of the nearest unignored hit, or None.
        The filter runs inside the report callback, so only the best raw hit is kept."""
        best: List = [None]

        def report(hit):
            path = str(getattr(hit, 'collision', '') or '')
            body = str(getattr(hit, 'rigid_body', '') or '')
            if prefixes and prefixes.covers_hit(path, body):
                return True
            distance = float(hit.distance)
            if best[0] is None or distance < best[0][0]:
                best[0] = (distance, path, body, hit)
            return True

        self.scene_query.raycast_all(tuple(float(v) for v in origin), tuple(float(v) for v in direction),
                                     float(max_distance), report)
        return best[0]

    def cast(self, origin, direction, max_distance, ignore_prefixes=()):
        found = self._nearest(origin, direction, max_distance, PathPrefixes(ignore_prefixes))
        if found is None:
            return None
        distance, path, body, hit = found
        return RayHit(path=path, distance=distance, position=tuple(float(v) for v in hit.position), body=body)

    def distance(self, origin, direction, max_distance, ignore_prefixes=()) -> Optional[float]:
        """Distance of the nearest unignored hit (None: nothing within `max_distance`)."""
        found = self._nearest(origin, direction, max_distance, PathPrefixes(ignore_prefixes))
        return None if found is None else found[0]

    def distances(self, origin, directions, max_distance, ignore_prefixes=()) -> np.ndarray:
        """One ray per row of `directions` from `origin`: nearest unignored hit distance, ``inf``
        when nothing is hit within `max_distance` (a scan lidar's ranges before min-range masking)."""
        prefixes = PathPrefixes(ignore_prefixes)
        out = np.full(len(directions), np.inf, dtype=float)
        for i, direction in enumerate(directions):
            found = self._nearest(origin, direction, max_distance, prefixes)
            if found is not None:
                out[i] = found[0]
        return out

    def first_hit_fn(self, ignore_prefixes=()) -> Callable[[Sequence[float], Sequence[float], float], Optional[float]]:
        """``first_hit(origin, direction, distance) -> float | None`` with a fixed ignore list (the
        `manipulation.teleop.ChaseCamera` wall-collision callback)."""
        prefixes = PathPrefixes(ignore_prefixes)

        def first_hit(origin, direction, distance):
            found = self._nearest(origin, direction, distance, prefixes)
            return None if found is None else found[0]

        return first_hit


def physx_first_hit(exclude_prefixes=(), scene_query=None):
    """`PhysxRaycaster(scene_query).first_hit_fn(exclude_prefixes)`: the drop-in replacement for
    `manipulation.teleop.physx_first_hit` (same signature and prefix semantics)."""
    return PhysxRaycaster(scene_query).first_hit_fn(exclude_prefixes)


class FunctionRaycaster:
    """Adapter turning a plain function `(origin, direction, max_distance, ignore) -> RayHit|None`
    into a `Raycaster` (handy in tests)."""

    def __init__(self, fn: Callable[..., Optional[RayHit]]):
        self._fn = fn

    def cast(self, origin, direction, max_distance, ignore_prefixes=()):
        return self._fn(origin, direction, max_distance, tuple(ignore_prefixes))
