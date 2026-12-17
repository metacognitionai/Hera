"""Observe physical container membership, settling, and spilling.

Contents have no extra joints, collision exclusions, or pose/velocity writes.
``place_into`` only requests opening the physical gripper at its current pose,
when the held object's complete bounding footprint is already over the interior.
An accepted command is ``requested``, never an immediate placement success.

Membership is a read-only observation: an unheld item's full footprint fits
inside the tray and its collision geometry rests on its floor or a supported
stack, with a stable relative pose for ``settle_s``.
Records explicitly identify this evidence as ``stable_geometry``; this is not a
measurement of support forces. Items can move or spill under ordinary physics.
Slot poses are optional planning targets, not commands to move an object.
"""
from __future__ import annotations

import math
import re
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..manipulation.grasp import GraspResult

TRANSPORT_MODES = ('physical',)


def _pose_of(stage, path, transform_reader=None):
    """Read world translation, column-vector rotation matrix, and full USD matrix."""
    from pxr import Gf
    from ..manipulation.semantics import world_transform

    matrix = (transform_reader or world_transform)(stage.GetPrimAtPath(path))
    transform = Gf.Transform(matrix)
    rotation = np.asarray(Gf.Matrix3d(transform.GetRotation()), dtype=float).T
    return np.asarray(transform.GetTranslation(), dtype=float), rotation, matrix


def _yaw_rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _bbox_points(registry, object_id):
    low, high = registry.bbox(object_id)
    return np.array([[x, y, z] for x in (low[0], high[0])
                     for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


class ContainerManager:
    """Bookkeeping only; the simulator supplies every object motion and contact.

    ``interiors`` maps container ids to local ``low``/``high`` xy bounds and
    ``floor_z``. Otherwise visible geometry and authored Slot* heights infer the
    interior. Explicit bounds are preferred for irregular trays. Membership
    uses the object's USD bound transformed into the container frame, retaining
    orientation before alignment; irregular shapes still have conservative bounds.
    """

    def __init__(self, stage, registry, grasp, transport_mode: str = 'physical',
                 container_ids: Optional[Sequence[str]] = None, container_class: str = 'container',
                 rigid_body_lookup=None, event_log=None, slot_prefix: str = 'Slot',
                 floor_tolerance: float = 0.002, wall_margin: float = 0.01,
                 interiors: Optional[Dict[str, dict]] = None, place_clearance: float = 0.004,
                 settle_s: float = 0.5, slot_radius: float = 0.035,
                 clock: Optional[Callable[[], float]] = None, stability_tolerance_m: float = 0.002):
        self.set_transport_mode(transport_mode)
        for name, value in (('floor_tolerance', floor_tolerance), ('wall_margin', wall_margin),
                            ('place_clearance', place_clearance), ('settle_s', settle_s),
                            ('slot_radius', slot_radius), ('stability_tolerance_m', stability_tolerance_m)):
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if settle_s <= 0:
            raise ValueError('settle_s must be positive: a single pose cannot establish settling')
        self._stage, self.registry, self.grasp = stage, registry, grasp
        self._container_ids = list(container_ids) if container_ids is not None else None
        self.container_class, self.event_log, self.slot_prefix = container_class, event_log, slot_prefix
        self.floor_tolerance, self.wall_margin = float(floor_tolerance), float(wall_margin)
        self.interiors = {k: dict(v) for k, v in (interiors or {}).items()}
        self.place_clearance, self.settle_s, self.slot_radius = float(place_clearance), float(settle_s), float(slot_radius)
        self.stability_tolerance_m, self.clock = float(stability_tolerance_m), clock
        self._time = 0.0
        self._last_update = None
        self._contact_frame = None
        self._contact_stale = False
        self.placed: Dict[str, dict] = {}
        self._pending_release: Dict[str, dict] = {}
        self._settling: Dict[str, dict] = {}
        self._outside_since: Dict[str, float] = {}
        self._interior_cache: Dict[str, dict] = {}
        self.history: List[dict] = []
        if grasp is not None:
            grasp.add_listener(self._on_grasp_event)
        self._log('container_transport_mode', transport_mode='physical', containers=self.container_ids())

    @property
    def transport_mode(self) -> str:
        return 'physical'

    def set_transport_mode(self, mode: str) -> None:
        if mode != 'physical':
            raise ValueError(f'only physical container transport is supported; got {mode!r}')

    def container_ids(self) -> List[str]:
        if self._container_ids is not None:
            return [c for c in self._container_ids if self.registry.get(c) is not None]
        return self.registry.ids_by_class(self.container_class)

    def is_container(self, object_id: Optional[str]) -> bool:
        return object_id is not None and object_id in self.container_ids()

    def _now(self) -> float:
        return float(self.clock()) if self.clock is not None else self._time

    def _log(self, event: str, **data) -> dict:
        record = {'event': event, 'sim_time_s': round(self._now(), 4), **data}
        self.history.append(record)
        if self.event_log is not None:
            self.event_log.log(event, **{k: v for k, v in record.items() if k != 'event'})
        return record

    def _pose_of(self, path):
        return _pose_of(self._stage, path, getattr(self.registry, 'measured_world_transform', None))

    def _body_path(self, object_id: str) -> str:
        return self.registry.get(object_id).anchor_path()

    def slots(self, container_id: str) -> List[Tuple[str, str]]:
        """Return authored Slot<N> paths in numerical order without editing them."""
        from pxr import Usd
        obj = self.registry.get(container_id)
        pattern = re.compile(rf'^{re.escape(self.slot_prefix)}(\d+)$')
        found = {}
        for root in dict.fromkeys((obj.anchor_path(), obj.placement_path)):
            prim = self._stage.GetPrimAtPath(root)
            if not prim or not prim.IsValid():
                continue
            for child in Usd.PrimRange(prim):
                match = pattern.match(child.GetName())
                if match and child.GetName() not in found:
                    found[child.GetName()] = (int(match.group(1)), str(child.GetPath()))
        return [(name, path) for name, (_, path) in sorted(found.items(), key=lambda kv: kv[1][0])]

    def _object_local_points(self, object_id: str) -> np.ndarray:
        t, r, _ = self._pose_of(self._body_path(object_id))
        points = self.registry.surface_points(object_id)
        if points is None or not len(points):
            points = _bbox_points(self.registry, object_id)
        return (np.asarray(points, dtype=float) - t) @ r

    def interior(self, container_id: str) -> dict:
        """Interior footprint and floor height in the container's frame, in metres."""
        if container_id in self.interiors:
            cfg = self.interiors[container_id]
            return {'low': tuple(map(float, cfg['low'])), 'high': tuple(map(float, cfg['high'])),
                    'floor_z': float(cfg['floor_z'])}
        if container_id not in self._interior_cache:
            points = self._object_local_points(container_id)
            low, high = points.min(axis=0), points.max(axis=0)
            t, r, _ = self._pose_of(self._body_path(container_id))
            slot_z = [((self._pose_of(path)[0] - t) @ r)[2] for _, path in self.slots(container_id)]
            self._interior_cache[container_id] = {
                'low': tuple(low[:2] + self.wall_margin), 'high': tuple(high[:2] - self.wall_margin),
                'floor_z': float(min(slot_z)) if slot_z else float(low[2]) + 0.01}
        return self._interior_cache[container_id]

    def _geometry_points_in_frame(self, object_id, frame):
        """Conservative geometry corners in a rigid frame, shared by placement and membership."""
        from pxr import Usd, UsdGeom
        inverse = frame.GetInverse()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        prim = self._stage.GetPrimAtPath(self._body_path(object_id))
        from ..manipulation.semantics import world_transform
        points = []
        for shape in Usd.PrimRange(prim):
            if not shape.IsA(UsdGeom.Boundable):
                continue
            bound = cache.ComputeUntransformedBound(shape)
            bounds = bound.GetRange()
            if bounds.IsEmpty():
                continue
            matrix = np.asarray(bound.GetMatrix() *
                getattr(self.registry, 'measured_world_transform', world_transform)(shape) * inverse)
            low, high = bounds.GetMin(), bounds.GetMax()
            corners = np.array([[x, y, z] for x in (low[0], high[0])
                                for y in (low[1], high[1]) for z in (low[2], high[2])])
            points.extend(corners @ matrix[:3, :3] + matrix[3, :3])
        if not points:
            raise ValueError(f'{object_id} has no geometry bounds to observe')
        return np.asarray(points)

    def _rigid_frame(self, object_id):
        from pxr import Gf
        _, _, matrix = self._pose_of(self._body_path(object_id))
        transform = Gf.Transform(matrix)
        frame = Gf.Matrix4d(1.0).SetRotate(transform.GetRotation())
        frame.SetTranslateOnly(transform.GetTranslation())
        return frame

    def _item_bounds(self, container_id: str, object_id: str):
        # Transform each shape's conservative corners before combining. A world
        # AABB would spuriously enlarge an item as the carrier turns.
        points = self._geometry_points_in_frame(object_id, self._rigid_frame(container_id))
        return points.min(axis=0), points.max(axis=0)

    def _support_points_in_frame(self, object_id, frame):
        """Collision geometry for support height; decorative visuals cannot carry weight.

        Wall/footprint admission still uses the full conservative object bounds.
        Mesh extrema use every authored collision vertex, including transforms,
        so a rotated mesh's empty bounding-box corners do not become supports.
        Non-mesh collision primitives keep conservative bound corners.
        """
        from pxr import Usd, UsdGeom, UsdPhysics
        from ..manipulation.semantics import world_transform
        inverse = frame.GetInverse()
        prim = self._stage.GetPrimAtPath(self._body_path(object_id))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        points = []
        for shape in Usd.PrimRange(prim):
            if (not shape.IsA(UsdGeom.Boundable) or not shape.HasAPI(UsdPhysics.CollisionAPI)
                    or UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr().Get() is False):
                continue
            matrix = getattr(self.registry, 'measured_world_transform', world_transform)(shape) * inverse
            if shape.IsA(UsdGeom.Mesh):
                local = np.asarray(UsdGeom.Mesh(shape).GetPointsAttr().Get(), dtype=float)
                if local.ndim != 2 or local.shape[1] != 3 or not len(local) or not np.isfinite(local).all():
                    raise ValueError(f'{object_id} has invalid collision mesh points')
            else:
                bound = cache.ComputeUntransformedBound(shape)
                bounds = bound.GetRange()
                if bounds.IsEmpty():
                    continue
                matrix = bound.GetMatrix() * matrix
                low, high = bounds.GetMin(), bounds.GetMax()
                local = np.array([[x, y, z] for x in (low[0], high[0])
                                  for y in (low[1], high[1]) for z in (low[2], high[2])])
            matrix = np.asarray(matrix)
            points.extend(local @ matrix[:3, :3] + matrix[3, :3])
        if not points:
            # Retain the previous conservative rule for unsupported shapes;
            # absence of collision metadata must not relax a geometry check.
            return self._geometry_points_in_frame(object_id, frame)
        return np.asarray(points)

    def _support_bounds(self, container_id: str, object_id: str):
        points = self._support_points_in_frame(object_id, self._rigid_frame(container_id))
        return points.min(axis=0), points.max(axis=0)

    def _item_in_container_frame(self, container_id: str, object_id: str) -> Tuple[np.ndarray, float]:
        low, high = self._item_bounds(container_id, object_id)
        return (low[:2] + high[:2]) / 2, float(low[2])

    def _eligible(self, object_id):
        obj = self.registry.get(object_id)
        return obj is not None and obj.body_path is not None and not obj.articulated and obj.present

    def _grasp_observation(self):
        """Return physical contact evidence, or None for an abstract scalar gripper.

        A gripper exposing ``get_state`` must supply valid measured contact fields;
        missing or invalid evidence never falls back to ``held_object_id``.
        """
        observe = getattr(self.grasp, 'get_state', None)
        if not callable(observe):
            return None
        try:
            state = observe()
            if not isinstance(state, Mapping) or state.get('observation_valid') is not True:
                return False, None, (), ()
            held = state.get('held_object_id')
            joint = False
            if state.get('interaction_mode') == 'assisted_fixed_joint':
                from ..manipulation.assisted_grasp import observed_attachment
                joint = observed_attachment(self.grasp, state, held)
            frame, contacts = state.get('observation_frame'), state.get('bilateral_contact_ids')
            if (isinstance(frame, bool) or not isinstance(frame, int) or frame < 0
                    or not isinstance(contacts, (list, tuple))
                    or any(not isinstance(item, str) or not item for item in contacts)
                    or (held is not None and held not in contacts and not joint)
                    or (self._contact_frame is not None and frame < self._contact_frame)):
                return False, None, (), ()
            unknown = set(state.get('unobservable_contact_ids', ()))
            return True, frame, tuple(set(contacts)), tuple(unknown)
        except Exception:
            return False, None, (), ()

    def _observed_unheld(self, object_id):
        if getattr(self.grasp, 'held_object_id', None) == object_id:
            return False
        evidence = self._grasp_observation()
        if evidence is None:
            return self.grasp is None or object_id != self.grasp.held_object_id
        valid, frame, contacts, unknown = evidence
        return (valid and object_id not in unknown and len(contacts) <= 1 and object_id not in contacts
                and not (self._contact_stale and self._contact_frame is not None and frame <= self._contact_frame))

    def resting_inside(self, container_id: str, object_id: str) -> bool:
        """Geometric rest candidate on the floor or a supported stack of contents.

        Height below a rim alone is insufficient: an elevated item must touch the
        top of another eligible item whose support chain reaches the floor.
        Settling still requires later stable relative poses in ``update``.
        """
        return self._resting_inside(container_id, object_id, set())

    def _resting_inside(self, container_id, object_id, visited):
        if object_id in visited or not self.is_over(container_id, object_id, margin=0):
            return False
        if not self._observed_unheld(object_id):
            return False
        low, high = self._support_bounds(container_id, object_id)
        floor = self.interior(container_id)['floor_z']
        # The collision meshes of some objects start above their lowest point (a perfume bottle:
        # 7 cm); such an object stands on that lowest point, not on its lowest collision vertex.
        bottom = float(self._item_bounds(container_id, object_id)[0][2])
        if min(abs(float(low[2]) - floor), abs(bottom - floor)) <= self.floor_tolerance:
            return True
        visited = visited | {object_id}
        for support in self.registry.objects:
            if support == container_id or support in visited or not self._eligible(support):
                continue
            other_low, other_high = self._support_bounds(container_id, support)
            overlap = np.minimum(high[:2], other_high[:2]) - np.maximum(low[:2], other_low[:2])
            if (np.all(overlap > 0) and abs(float(low[2] - other_high[2])) <= self.floor_tolerance
                    and self._resting_inside(container_id, support, visited)):
                return True
        return False

    def is_over(self, container_id: str, object_id: str, margin: float = 0.0) -> bool:
        """The complete conservative item footprint fits above the tray interior.

        A positive margin expands this query only. ``place_into`` always uses zero
        margin, and does not use this predicate as evidence of actual placement.
        """
        if object_id == container_id or not self._eligible(object_id) or not self._eligible(container_id):
            return False
        interior = self.interior(container_id)
        low, high = self._item_bounds(container_id, object_id)
        inside = all(interior['low'][i] - margin <= low[i] and high[i] <= interior['high'][i] + margin for i in range(2))
        if not inside:
            return False
        support_low, _ = self._support_bounds(container_id, object_id)
        return bool(support_low[2] >= interior['floor_z'] - self.floor_tolerance)

    def _candidate_container(self, object_id: str) -> Optional[str]:
        if self.grasp is not None and object_id == self.grasp.held_object_id:
            return None
        return next((c for c in self.container_ids() if self.resting_inside(c, object_id)), None)

    def container_of(self, object_id: str) -> Optional[str]:
        """Settled observed membership, never a release command's intended target."""
        record = self.placed.get(object_id)
        if record and object_id in self.members(record['container']):
            return record['container']
        return None

    def members(self, container_id: str) -> List[str]:
        held = self.grasp.held_object_id if self.grasp is not None else None
        return sorted(item for item, rec in self.placed.items()
                      if rec['container'] == container_id and item != held and self.resting_inside(container_id, item))

    def slot_targets(self, container_id: str) -> List[dict]:
        """Read authored slot poses and current geometric occupancy for planning."""
        ct, cr, _ = self._pose_of(self._body_path(container_id))
        occupants = {item: self._item_in_container_frame(container_id, item)[0]
                     for item in self.registry.objects
                     if item != container_id and item != (self.grasp.held_object_id if self.grasp else None)
                     and self._eligible(item) and self.resting_inside(container_id, item)}
        out = []
        for name, path in self.slots(container_id):
            position, rotation, _ = self._pose_of(path)
            local = (position - ct) @ cr
            occupied = sorted(i for i, c in occupants.items() if np.linalg.norm(c - local[:2]) <= self.slot_radius)
            extent = self._stage.GetPrimAtPath(path).GetAttribute('hera:slot_extent').Get()
            out.append({'slot': name, 'path': path, 'position': position.tolist(),
                        'yaw_deg': math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])),
                        'extent': list(extent) if extent is not None else None,
                        'occupied_by': occupied[0] if occupied else None})
        return out

    def nearest_container(self, point) -> Optional[str]:
        ids = self.container_ids()
        return min(ids, key=lambda c: self.registry.distance(c, point, 'bbox')) if ids else None

    def slot_pose(self, container_id: str, object_id: str, slot: Optional[str] = None,
                  orientation: str = 'auto', *, allow_occupied: bool = False, near=None) -> dict:
        """Read-only target geometry for a motion planner; this never moves an object.

        Target (position, wxyz) that sets `object_id` down on a slot: footprint centred on it,
        collision bottom `place_clearance` above the floor, level. `slot=None` evaluates every free slot,
        preferring a fitting, non-overlapping endpoint, then proximity to the item. `orientation`: 'slot' (the item's axes
        along the slot's), 'keep' (its current yaw), or 'auto' (the multiple of 90 deg about the
        slot yaw whose footprint sticks out of the interior least, then overlaps the items already
        inside least, ties to the current yaw) — so an 18 cm comb is turned to lie between its
        neighbours instead of across them. `near` (world x, y) is a point to set the item down at
        instead of a slot centre: the item goes as close to it as its whole footprint stays inside
        the walls, and is preferred to a slot when it fits there without lying across other contents."""
        targets = self.slot_targets(container_id)
        if not targets:
            raise ValueError(f'container {container_id} has no {self.slot_prefix}* prims')
        current_t, current_r, _ = self._pose_of(self._body_path(object_id))
        if slot is None:
            free = [t for t in targets if allow_occupied or t['occupied_by'] in (None, object_id)]
            if not free:
                raise ValueError(f'no free slot in {container_id}')
            targets = free
        else:
            target = next((t for t in targets if t['slot'] == slot), None)
            if target is None:
                raise KeyError(f'{container_id} has no slot {slot!r}')
            targets = [target]
        if near is not None and targets:
            by = min(targets, key=lambda t: math.dist(t['position'][:2], near[:2]))
            targets = [dict(by, position=[float(near[0]), float(near[1]), by['position'][2]], near=True)] + targets
        local = self._geometry_points_in_frame(object_id, self._rigid_frame(object_id))
        support_local = self._support_points_in_frame(object_id, self._rigid_frame(object_id))
        support_low = support_local.min(axis=0)
        current_yaw = math.atan2(current_r[1, 0], current_r[0, 0])
        ct, cr, _ = self._pose_of(self._body_path(container_id))
        interior = self.interior(container_id)
        others = []  # footprints (container frame) of items already resting inside
        tops = []
        for item in self.registry.objects:
            obj = self.registry.get(item)
            if item in (object_id, container_id) or obj.body_path is None or obj.articulated or not obj.present:
                continue
            if self.resting_inside(container_id, item):
                other_low, other_high = self._item_bounds(container_id, item)
                others.append((other_low[:2], other_high[:2]))
                tops.append(float(self._support_bounds(container_id, item)[1][2]))
        if orientation not in ('keep', 'slot', 'auto'):
            raise ValueError(f'unknown orientation mode {orientation!r}')
        best = None
        for target in targets:
            slot_position = np.asarray(target['position'], dtype=float)
            slot_yaw = math.radians(target['yaw_deg'])
            candidates = ([current_yaw] if orientation == 'keep' else
                          [slot_yaw] if orientation == 'slot' else
                          [slot_yaw + k * math.pi / 2 for k in range(4)])
            distance = float(np.linalg.norm(slot_position - current_t))
            for yaw in candidates:
                rotation = _yaw_rotation(yaw)
                rotated = local @ rotation.T
                lo, hi = rotated.min(axis=0), rotated.max(axis=0)
                centre_offset = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, support_low[2]])
                origin = slot_position - centre_offset
                support = (origin + support_local @ rotation.T - ct) @ cr
                slot_height = float(((slot_position - ct) @ cr)[2])
                lift = slot_height + self.place_clearance - float(support[:, 2].min())
                origin = origin + cr @ np.array([0.0, 0.0, lift])
                footprint = ((origin + rotated - ct) @ cr)[:, :2]
                if target.get('near'):
                    # as close to the point as the walls allow, with room to settle: an item set exactly
                    # at a wall crosses it by a millimetre and no longer counts as inside
                    f_lo, f_hi = footprint.min(axis=0), footprint.max(axis=0)
                    shift = np.array([max(interior['low'][i] + self.wall_margin - f_lo[i], 0.0)
                                      or min(interior['high'][i] - self.wall_margin - f_hi[i], 0.0)
                                      for i in range(2)] + [0.0])
                    origin = origin + cr @ shift
                    footprint = footprint + shift[:2]
                protrusion = sum(max(0.0, interior['low'][i] - footprint[:, i].min()) +
                                 max(0.0, footprint[:, i].max() - interior['high'][i]) for i in range(2))
                f_lo, f_hi = footprint.min(axis=0), footprint.max(axis=0)
                overlap = sum(float(np.prod(np.clip(np.minimum(f_hi, o_hi) - np.maximum(f_lo, o_lo), 0.0, None)))
                              for o_lo, o_hi in others)
                turn = abs(math.atan2(math.sin(yaw - current_yaw), math.cos(yaw - current_yaw)))
                slot_fit = (0., 0.)
                if allow_occupied and target.get('extent') is not None:
                    # Reserve narrow slots for narrow items; a small book otherwise takes the
                    # clock strip and forces later flat contents onto an unstable tall stack.
                    extent = np.asarray(target['extent'], float)
                    slot_points = (origin + rotated - slot_position) @ _yaw_rotation(slot_yaw)
                    size = np.ptp(slot_points[:, :2], axis=0)
                    slot_fit = (round(float(np.maximum(size-extent-.002, 0).sum()), 4),
                                round(float(np.prod(extent)), 6))
                key = (round(protrusion, 4), slot_fit, round(overlap, 6), not target.get('near'), distance, turn)
                if best is None or key < best[0]:
                    best = (key, origin, yaw, target, protrusion, overlap)
        _, origin, yaw, target, protrusion, overlap = best
        # A planning target may rest on existing contents; this never moves a body.
        footprint = (origin + local @ _yaw_rotation(yaw).T - ct) @ cr
        f_lo, f_hi = footprint[:, :2].min(axis=0), footprint[:, :2].max(axis=0)
        under = [top for (o_lo, o_hi), top in zip(others, tops)
                 if np.all(np.minimum(f_hi, o_hi) - np.maximum(f_lo, o_lo) > 0.01)]
        if under:
            support = (origin + support_local @ _yaw_rotation(yaw).T - ct) @ cr
            support_bottom = float(support[:, 2].min())
            lift = max(under) + self.place_clearance - support_bottom
            if lift > 0.0:
                origin = origin + cr @ np.array([0.0, 0.0, lift])
        return {'slot': target['slot'], 'position': [float(v) for v in origin],
                'orientation_wxyz': [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
                'protrusion_m': float(protrusion), 'overlap_m2': float(overlap)}

    def place_into(self, container_id: Optional[str] = None, slot: Optional[str] = None,
                   orientation: str = 'auto', tag: str = 'container_place',
                   over_margin: float = 0.0) -> GraspResult:
        """Request physical release where the object already is; never move or align it.

        A named slot is a geometric constraint: the item must already be over that
        slot. Accepted requests remain pending until later settled observations.
        ``orientation`` and ``over_margin`` remain accepted for caller compatibility;
        release never rotates an item or relaxes the full-footprint interior gate.
        """
        if orientation not in ('auto', 'slot', 'keep'):
            return GraspResult(False, 'unknown_orientation_mode', status='rejected')
        try:
            margin = float(over_margin)
        except (TypeError, ValueError):
            return GraspResult(False, 'invalid_over_margin', status='rejected')
        if not math.isfinite(margin) or margin < 0:
            return GraspResult(False, 'invalid_over_margin', status='rejected')
        held = self.grasp.held_object_id if self.grasp is not None else None
        if held is None:
            return GraspResult(False, 'no object held')
        if self.is_container(held):
            return GraspResult(False, 'the held object is a container', held)
        if container_id is None:
            candidates = [c for c in self.container_ids() if self.is_over(c, held)]
            container_id = min(candidates, key=lambda c: self.registry.distance(c, self.registry.position(held), 'bbox')) if candidates else None
        if not self.is_container(container_id):
            return GraspResult(False, 'no valid container below the held object', held)
        if not self.is_over(container_id, held, margin=0):
            return GraspResult(False, 'move the full object footprint above the container before releasing', held)
        if slot is not None:
            target = next((t for t in self.slot_targets(container_id) if t['slot'] == slot), None)
            if target is None:
                return GraspResult(False, f'unknown slot {slot!r}', held)
            if target['occupied_by'] not in (None, held):
                return GraspResult(False, f'slot {slot!r} is occupied', held)
            ct, cr, _ = self._pose_of(self._body_path(container_id))
            target_xy = ((np.asarray(target['position']) - ct) @ cr)[:2]
            center, _ = self._item_in_container_frame(container_id, held)
            if np.linalg.norm(center - target_xy) > self.slot_radius:
                return GraspResult(False, f'move the object above slot {slot!r} before releasing', held)
        result = self.grasp.release(tag=tag)
        if not result.ok:
            return result
        self._pending_release[held] = {'container': container_id, 'slot': slot, 'requested_at': self._now(),
                                       'status': 'requested'}
        self._settling.pop(held, None)
        self._log('container_release_requested', object_id=held, container=container_id, slot=slot)
        return GraspResult(True, 'release requested; placement awaits observed settling', held,
                           status='requested', destination={'kind': 'container', 'id': container_id})

    def mark_placed(self, object_id: str, container_id: str, slot: Optional[str] = None,
                    how: str = 'preset') -> GraspResult:
        """Observe an episode's initial membership hint without placing or attaching it.

        The hint starts ordinary settling observation. It cannot immediately book
        membership, bypass the geometry gate or constrain contents to the carrier.
        """
        if not self.is_container(container_id) or not self._eligible(object_id):
            return GraspResult(False, 'unknown_container_or_object', object_id, status='rejected')
        if not self.resting_inside(container_id, object_id):
            return GraspResult(False, 'physical_containment_not_observed', object_id, status='rejected')
        if self.grasp is not None and object_id == self.grasp.held_object_id:
            return GraspResult(False, 'object_still_held', object_id, status='rejected')
        self._settling.setdefault(object_id, {'container': container_id, 'since': self._now(),
                                            'signature': self._signature(container_id, object_id)})
        return GraspResult(True, 'initial_membership_pending_measured_settling', object_id, status='requested')

    def _signature(self, container_id, object_id):
        ct, cr, _ = self._pose_of(self._body_path(container_id))
        ot, rotation, _ = self._pose_of(self._body_path(object_id))
        low, high = self._item_bounds(container_id, object_id)
        radius = max(float(np.linalg.norm(high - low)) / 2, self.stability_tolerance_m)
        return np.r_[low, high, (ot - ct) @ cr, (cr.T @ rotation).ravel() * radius]

    def _mark_placed(self, object_id, container_id):
        request = self._pending_release.pop(object_id, None)
        slot = request['slot'] if request and request['container'] == container_id else None
        self.placed[object_id] = {'container': container_id, 'slot': slot, 'sim_time': self._now(),
                                 'how': 'observed_settling', 'evidence': 'stable_geometry'}
        self._outside_since.pop(object_id, None)
        self._log('container_item_placed', object_id=object_id, **self.placed[object_id], transport_mode='physical')

    def _unplace(self, object_id, reason):
        record = self.placed.pop(object_id, None)
        self._outside_since.pop(object_id, None)
        if record is not None:
            self._log('container_item_removed', object_id=object_id, container=record['container'], reason=reason)

    def _on_grasp_event(self, event: str, object_id: Optional[str], **info) -> None:
        if object_id is None:
            return
        if event == 'grasped':
            self._settling.pop(object_id, None)
            self._pending_release.pop(object_id, None)
            self._unplace(object_id, 'observed_grasp')
            if self.is_container(object_id):
                self._log('container_picked', container=object_id, members=self.members(object_id), transport_mode='physical')
        elif event == 'released':
            self._settling.pop(object_id, None)
            if object_id in self._pending_release:
                self._pending_release[object_id]['released_at'] = self._now()
                self._pending_release[object_id]['status'] = 'settling'
            if self.is_container(object_id):
                self._log('container_released', container=object_id, members=self.members(object_id), tag=info.get('tag'))

    def update(self, sim_time: Optional[float] = None) -> None:
        """Observe advancing physics poses; never correct a pose, velocity, or contact."""
        if sim_time is not None:
            self._time = float(sim_time)
        now = self._now()
        if not math.isfinite(now):
            raise ValueError('simulation time must be finite')
        if self._last_update is not None and now < self._last_update:
            self._settling.clear()
            self._outside_since.clear()
            self._contact_frame = None
            self._contact_stale = False
        self._last_update = now
        evidence = self._grasp_observation()
        if evidence is not None:
            valid, frame, contacts, unknown = evidence
            fresh = valid and (self._contact_frame is None or frame > self._contact_frame)
            self._contact_stale = not fresh
            if fresh:
                self._contact_frame = frame
            if not fresh or len(contacts) > 1:
                # Unknown release time cannot contribute to observed settling or
                # to a failed-placement timeout. Restart once evidence recovers.
                self._settling.clear()
                self._outside_since.clear()
                for request in self._pending_release.values():
                    request.pop('released_at', None)
                    request['status'] = 'requested'
                return
        held = self.grasp.held_object_id if self.grasp is not None else None
        for item in list(self.registry.objects):
            if self.is_container(item):
                continue
            if evidence is not None and item in unknown:
                self._settling.pop(item, None)
                self._outside_since.pop(item, None)
                if item in self._pending_release:
                    self._pending_release[item].pop('released_at', None)
                    self._pending_release[item]['status'] = 'requested'
                continue
            container = self._candidate_container(item) if self._eligible(item) and item != held else None
            if container is None:
                self._settling.pop(item, None)
            else:
                signature = self._signature(container, item)
                previous = self._settling.get(item)
                if previous is None or previous['container'] != container or \
                        np.max(np.abs(signature - previous['signature'])) > self.stability_tolerance_m:
                    self._settling[item] = {'container': container, 'since': now, 'signature': signature}
                elif now - previous['since'] >= self.settle_s:
                    if self.placed.get(item, {}).get('container') != container:
                        self._mark_placed(item, container)
            record = self.placed.get(item)
            if record and (container != record['container'] or item == held):
                since = self._outside_since.setdefault(item, now)
                if item == held or now - since >= self.settle_s:
                    self._unplace(item, 'observed_grasp' if item == held else 'left_container')
            elif record:
                self._outside_since.pop(item, None)
            request = self._pending_release.get(item)
            if request and item != held:
                request.setdefault('released_at', now)
                request['status'] = 'settling'
                if now - request['released_at'] >= self.settle_s and not self.is_over(request['container'], item):
                    self._pending_release.pop(item)
                    self._log('container_placement_failed', object_id=item, container=request['container'], reason='left_container')
        for item in set(self.placed) - set(self.registry.objects):
            self._unplace(item, 'object_removed')

    def access_check(self, object_id: str) -> Optional[GraspResult]:
        """Contents remain physically accessible; membership does not block a grasp."""
        return None

    def status(self) -> dict:
        return {'transport_mode': 'physical', 'membership_evidence': 'stable_geometry',
                'pending_releases': {i: dict(r) for i, r in self._pending_release.items()},
                'containers': {c: {'placed': sorted(i for i, r in self.placed.items() if r['container'] == c),
                                   'members': self.members(c)} for c in self.container_ids()}}

    def reset(self) -> None:
        """Forget observations and requests. The scene's physical state is untouched."""
        self.placed.clear()
        self._pending_release.clear()
        self._settling.clear()
        self._outside_since.clear()
        self._interior_cache.clear()
        self._last_update = None
        self._contact_frame = None
        self._contact_stale = False
        self._log('container_reset', transport_mode='physical')

    def close(self) -> None:
        if self.grasp is not None:
            self.grasp.remove_listener(self._on_grasp_event)
