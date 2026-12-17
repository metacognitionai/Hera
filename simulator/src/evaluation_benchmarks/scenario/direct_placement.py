"""Declared direct-state Magic placement; endpoint geometry is not a motion planner.

The model chooses target/relation. Authored recipes only select a pose inside that
target. No goal predicates, scorer state, path ray or simulated settling is used.
"""
from __future__ import annotations

import itertools
import math
import numpy as np

from .explicit_placement import NEAR_GAP, corners, gap_xy
from .geometry import point_in_polygon
import os
from .static_placement_discovery import static_interior_visible
from .direct_placement_targets import declared_near, authored_spots, declared_affordance

SUPPORT_TOLERANCE_M = 0.05      # how far the measured support under a footprint point may lie from the surface plane:
                                # a sofa cushion sags 3 cm at its edge (H07@0153: 0.339 m against a 0.370 m plane)
SET_DOWN_AHEAD_M = 0.7          # where, ahead of the base centre, a set-down is preferred
CONTAINER_PROTRUSION_M = 0.15   # how far a footprint may exceed a container's authored interior (both axes summed): a book leans in a box

AUTHORED_RELEASE = dict(endpoint_semantics="authored_release_pose",
                        completion="bounded_native_release_processing")


def discover(service, cameras):
    """Known exterior identity admits its authored cavity in this Magic abstraction."""
    if not cameras or getattr(service.world, 'perception', None) is None:
        return
    from ..vla.visible_receptacles import camera_sees_support
    service._bbox_cache = None
    now = service._time()
    seen = {str(x['object_id']): x for x in service.world.known_objects()}
    cm = service.world.containers
    public_appliances = getattr(service.ctx.runtime, 'public_appliances', None)
    published = public_appliances.observation() if public_appliances is not None else []
    public_ids = {row.get('appliance_id') for row in published
                  if isinstance(row, dict) and row.get('state_available') is True}
    mechanisms = getattr(service.world, 'observed_mechanisms', None)
    observed_ids = {row['appliance_id'] for row in mechanisms.observation()} if mechanisms is not None else set()
    for oid, row in seen.items():
        relations = ['on', 'near']
        kind = 'object'
        if cm is not None and cm.is_container(oid):
            relations.append('in')
            kind = 'container'
        service._admit(oid, kind, relations, row.get('first_seen', now), row.get('last_seen', now))
    # Camera visibility remains real; no cavity floor/support-search is needed.
    from .floor_support_discovery import camera_sees_surface
    # HERA_KNOWN_FIXTURES: the robot knows its home's fixed furniture and appliances from the start
    # (only movable things have to be seen), so their surfaces and cavities need no sighting.
    fixtures = os.environ.get('HERA_KNOWN_FIXTURES') == '1'
    fixed_ids = set(getattr(getattr(service.ctx, 'appliances', None), 'objects', None) or ()) if fixtures else set()
    if fixtures:
        # ... and so is anything with a cavity that cannot be carried (a fruit basket fixed to its table).
        movable = set(service.world.perception.object_ids())
        fixed_ids |= {target for target in service._interiors(include_static=False) if target not in movable}
    for tid, g in service._surfaces().items():
        # Floors stay camera-discovered: scenes carry floor slabs under the visible floor, and one
        # that no camera could see must not become the support chosen beside a person.
        if (fixtures and not tid.startswith('surface:floor:')) or camera_sees_surface(service, g, cameras):
            service._admit(tid, 'surface', ['on'], now, now)
    from .person_placement import bindings as person_bindings, public_bounds
    people = getattr(service.world, 'observed_people', None)
    for person in sorted(people.visible_now if people is not None else ()):
        options = person_bindings(service, person)
        if options:
            tid = 'person:'+person
            service._admit(tid, 'person', ['near'], now, now)
            service.known[tid]['relation_bounds'] = {'near': public_bounds(options[0])}
    for target, regions in service._interiors(include_static=False).items():
        target_paths = service._paths(target)
        recognized = target in seen or target in public_ids or target in observed_ids or any(
            a == b or a.startswith(b.rstrip('/')+'/') or b.startswith(a.rstrip('/')+'/')
            for oid in seen for a in service._paths(oid) for b in target_paths)
        recognized = recognized or target in fixed_ids or static_interior_visible(service, target, cameras)
        if recognized and not service._door_closed(target):
            old = service.known.get(target)
            relations = list(old['relations']) if old else []
            service._admit(target, 'interior', list(dict.fromkeys(relations+['in'])), now, now)
            if (not (cm is not None and cm.is_container(target)) and
                    authored_spots(service._config(), target, 'in', region_bounds=[
                        (g['world_low'], g['world_high']) for g in regions])):
                service.known[target].setdefault('relation_bounds', {})['in'] = dict(AUTHORED_RELEASE)
    # Fixed cavities of the scene itself (a sink basin). They belong to no task object, so no
    # authored volume binds them; they are found from scene geometry once a camera has seen them.
    for target in service._static_interiors():
        old = service.known.get(target)
        service._admit(target, 'interior', list(dict.fromkeys((old['relations'] if old else [])+['in'])), now, now)
    for target, row in service.known.items():
        if target.startswith('person:'):
            continue
        if 'on' in row['relations'] and declared_affordance(service._config(), target, 'on').get('recipe'):
            row.setdefault('relation_bounds', {})['on'] = dict(AUTHORED_RELEASE)
        if 'near' in row['relations']:
            binding = _near_binding(service, target)
            if binding is not None:
                row.setdefault('relation_bounds', {})['near'] = binding['public']
            else:
                bounds = row.get('relation_bounds', {})
                bounds.pop('near', None)
                if not bounds:
                    row.pop('relation_bounds', None)



def _near_binding(service, target):
    """Bind declared near geometry only to the requested, observed anchor/support."""
    declarations = declared_near(service._config(), target)
    if not declarations:
        return None
    surfaces = service._surfaces()
    a, b = service._bounds(target)
    center = (a[:2]+b[:2])/2
    origins = getattr(service, '_direct_near_origins', None)
    if origins is None:
        origins = service._direct_near_origins = {}
    original = origins.setdefault(target, center.copy())
    for row in declarations:
        key = 'surface:' + row['surface']
        g = surfaces.get(key)
        if (g is None or key not in service.known or abs(a[2]-g['z']) >= .04
                or not point_in_polygon(center, g['poly'])):
            continue
        spots = [np.r_[np.asarray(p[:2])+center-original, g['z']]
                 for p in row['spots']
                 if np.linalg.norm(np.asarray(p[:2])-original) <= row['radius_m']+1.e-9]
        return dict(surface=g, spots=spots, center=center,
                    public=dict(measure='object_center_xy',
                                max_distance_m=row['radius_m'],
                                support_target_id=key))
    return None


def _near_disk(center, radius):
    """Bounded 2-D coverage inside an explicitly declared center-distance disk."""
    center = np.asarray(center, float)
    return [center + radius*np.array([x, y])/8.
            for x, y in itertools.product(range(-8, 9), repeat=2)
            if x*x+y*y <= 64]


def _floor_spots(service, oid, geometry, rel_low, rel_high):
    """Sample the selected physical floor near the measured robot and held item.

    Room-sized floor grids may skip the entire operable area. This bounded local
    grid only proposes endpoints; the existing footprint, collision, reach and
    physical-support checks still decide whether any endpoint is usable.
    """
    from ..manipulation.operable_area import HORIZONTAL_M
    polygon = np.asarray(geometry['poly'], float)
    half = (rel_high[:2]-rel_low[:2])/2
    held_center = (np.asarray(service.ctx.registry.position(oid), float)[:2] +
                   (rel_low[:2]+rel_high[:2])/2)
    arm_base = getattr(service.ctx.grasp, 'arm_base', None)
    anchor = np.asarray(arm_base()[0], float)[:2] if callable(arm_base) else held_center
    if not np.isfinite(anchor).all():
        return []
    # Include the half-width because the unchanged reach gate measures the
    # nearest point of the proposed object bounds, rather than its centre.
    radius = HORIZONTAL_M + half
    floor_low, floor_high = polygon.min(0)+half, polygon.max(0)-half
    if np.any(floor_high < floor_low):
        return []
    low = np.maximum(floor_low, anchor-radius)
    high = np.minimum(floor_high, anchor+radius)
    if np.any(high < low):
        # Preserve a measured reach refusal when the selected floor is distant.
        nearest = np.clip(held_center, floor_low, floor_high)
        return [(float(nearest[0]), float(nearest[1]), float(geometry['z']))]
    points = [held_center, np.clip(held_center, low, high)]
    points.extend(np.array([x, y]) for x in np.linspace(low[0], high[0], 13)
                  for y in np.linspace(low[1], high[1], 13))
    edges = np.roll(polygon, -1, axis=0)-polygon
    if np.all(np.any(np.isclose(edges, 0.), axis=1)):
        # A coarse grid over an L-shaped counter can skip its entire narrow arm.
        # Sample just inside each straight edge with room for the held footprint.
        center = np.clip(held_center, low, high)
        for vertex in polygon:
            for axis in (0, 1):
                for sign in (-1, 1):
                    point = center.copy()
                    point[axis] = vertex[axis] + sign*(half[axis]+.02)
                    if np.all(point >= low) and np.all(point <= high):
                        points.append(point)
    unique = {}
    for point in points:
        unique.setdefault(tuple(np.round(point, 9)), point)
    return [(float(point[0]), float(point[1]), float(geometry['z']))
            for point in unique.values()]



def _interior_floor_grid(geometry, rel_low, rel_high):
    """Bounded candidates on this live cavity floor, after its original centre.

    Sampling follows the measured cavity frame. Existing inverse-frame fit,
    occupancy and reach checks remain authoritative; searched poses additionally
    require positive physical support on this cavity's exact target paths.
    """
    matrix = np.asarray(geometry['matrix'], float)
    low, high = np.asarray(geometry['low'], float), np.asarray(geometry['high'], float)
    relative = corners(rel_low, rel_high) - (rel_low+rel_high)/2
    local = (np.linalg.inv(matrix[:3, :3]) @ relative.T).T
    half = np.max(np.abs(local[:, :2]), axis=0)
    start, stop = low[:2]+half, high[:2]-half
    if np.any(stop < start):
        return []
    return [(matrix @ np.array([x, y, low[2], 1.]))[:3]
            for x in np.linspace(start[0], stop[0], 9)
            for y in np.linspace(start[1], stop[1], 9)]


def _live_surface_spots(service, oid, geometry, rel_low, rel_high):
    """Search the selected furniture when its authored patch misses usable support."""
    bounds = [service._live_bounds(path) for path in geometry['paths']]
    bounds = [bound for bound in bounds if bound is not None]
    if not bounds:
        return []
    low = np.min([bound[0] for bound in bounds], axis=0)
    high = np.max([bound[1] for bound in bounds], axis=0)
    patch = dict(geometry, poly=np.array([[low[0], low[1]], [high[0], low[1]],
                                        [high[0], high[1]], [low[0], high[1]]]))
    return _floor_spots(service, oid, patch, rel_low, rel_high)


def _leveled_geometry(service, oid, preserve_heading=False):
    """Relative bounds of the endpoint orientation, computed once without raycasts."""
    registry = service.ctx.registry
    origin = np.asarray(registry.position(oid), float)
    low, high = service._bounds(oid)
    orientation = None
    getter = getattr(service.ctx.grasp, '_current_orientation', None)
    if callable(getter):
        from scipy.spatial.transform import Rotation
        from ..manipulation.legacy_joint_grasp import level_rotation
        current = Rotation.from_quat(getter(oid), scalar_first=True)
        pickup = getattr(service.ctx.grasp, '_pick_pose', None)
        # Transport can turn the base; a set-down on a support retains the
        # object's pickup heading rather than inheriting those base turns.
        heading = Rotation.from_quat(pickup[1], scalar_first=True) if preserve_heading and pickup else current
        endpoint = level_rotation(heading)
        points_getter = getattr(registry, 'surface_points', None)
        points = points_getter(oid) if callable(points_getter) else None
        if points is None or len(points) == 0:
            points = corners(low, high)
        points = endpoint.apply(current.inv().apply(np.asarray(points, float)-origin))
        low, high = points.min(0), points.max(0)
        orientation = endpoint.as_quat(scalar_first=True)
    else:
        low, high = low-origin, high-origin
    if not np.isfinite([low, high]).all() or np.any(high <= low):
        raise ValueError('invalid held geometry')
    return low, high, orientation


def _move_registered_spots(service, target, spots):
    """Follow the selected target's measured rigid pose from its authored placement."""
    from scipy.spatial.transform import Rotation
    placement = service._config().get('placements', {}).get(target, {})
    original = np.asarray(placement.get('xyz'), float)
    current = np.asarray(service.world.frame_matrix({'object': target}), float)
    angles = placement.get('rpy_deg', [0., 0., placement.get('yaw_deg', 0.)])
    rotation = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
    scale = np.asarray(placement.get('scale', [1., 1., 1.]), float)
    if scale.ndim == 0:
        scale = np.repeat(scale, 3)
    initial = np.eye(4)
    initial[:3,:3] = rotation @ np.diag(scale)
    initial[:3,3] = original
    if current.shape != (4,4) or not np.isfinite(current).all():
        raise ValueError('missing target frame')
    transform = current @ np.linalg.inv(initial)
    return [(transform @ np.r_[np.asarray(point, float), 1.])[:3] for point in spots]



def _private_log(service, event, **data):
    """Native audit only; never enters public receipts and never advances physics."""
    logger = getattr(service.ctx, 'event_log', None)
    if logger is None:
        return
    def clean(value):
        if isinstance(value, np.ndarray):
            return clean(value.tolist())
        if isinstance(value, np.generic):
            return clean(value.item())
        if isinstance(value, dict):
            return {str(k): clean(v) for k,v in value.items()}
        if isinstance(value, (list,tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    try:
        logger.log(event, privileged=True, **clean(data))
    except Exception:
        pass


def record_endpoint(service):
    """Measure only the explicitly selected pair after native release processing."""
    receipt = service.receipt or {}
    target, oid = receipt.get('target_id'), receipt.get('object_id')
    if (receipt.get('status') != 'completed' or service.ctx.registry.get(target) is None
            or service.ctx.registry.get(oid) is None):
        return
    try:
        object_bounds = np.asarray(service._bounds(oid), float)
        target_bounds = np.asarray(service._bounds(target), float)
        object_center, target_center = object_bounds.mean(0), target_bounds.mean(0)
        if not np.isfinite([object_bounds,target_bounds]).all():
            return
        _private_log(service, 'direct_placement_measured_endpoint',
            schema='hera.direct-placement-measured-endpoint/v1',
            placement_id=receipt.get('id'), object_id=oid, target_id=target,
            relation=receipt.get('relation'), episode_time_s=service._time(),
            episode_step=getattr(service.ctx,'step',None),
            object_bounds=object_bounds, target_bounds=target_bounds,
            object_center=object_center, target_center=target_center,
            center_distance_xy_m=float(np.linalg.norm(object_center[:2]-target_center[:2])),
            held_object_id=service.ctx.grasp.held_object_id,
            release_processing=receipt.get('release_processing'))
    except Exception:
        pass

KNOWN_SLOT_Z_M = 0.1         # a known release point this far above or below a slot's floor is not in that container as it stands
PILE_M = 0.15                # in a cavity, an object may be set this far up on what already lies there
KNOWN_DROP_M = 0.3           # a known release point may be this far above what the object comes to rest on
BESIDE_GRID_M = 0.05         # `beside`: candidate spots on the support are this far apart ...
SEAT_HALF_M = 0.2           # a seat counts as a square of this half-width round where its occupant sits
BESIDE_WITHIN_M = 1.2        # ... and are taken up to this far from the thing to be beside


def _beside_box(service, beside):
    """World bounds (low, high) of the thing a set-down should be beside: a registered object, a
    surface, or a fixed part of the scene named by its prim path."""
    if beside.startswith('seat:'):
        # One seat of a chair or a sofa: the place where a person sits, not the whole sofa.
        seat = dict(service._config().get('seats') or {}).get(beside.split(':', 1)[1]) or {}
        if not seat.get('xy'):
            return None
        xy, z = np.asarray(seat['xy'][:2], float), float(seat.get('height') or 0.45)
        return np.r_[xy - SEAT_HALF_M, z], np.r_[xy + SEAT_HALF_M, z]
    if service.ctx.registry.get(beside) is not None:
        return service._bounds(beside)
    surfaces = service._surfaces()
    if beside in surfaces:
        poly, z = np.asarray(surfaces[beside]['poly'], float), float(surfaces[beside]['z'])
        return np.r_[poly.min(0), z], np.r_[poly.max(0), z]
    for path in (*service._paths(beside), beside.split(':')[-1] if beside.startswith('static:') else beside):
        try:
            box = service._live_bounds(service._path(path))
        except Exception:
            box = None
        if box is not None:
            return box
    return None


def _onto_contents(service, oid, low, high, target):
    """How far to raise a box so that it rests on the things it would overlap; None if that is
    more than PILE_M or it still overlaps something."""
    from .assembly import carried_ids
    if not hasattr(service.ctx.registry, 'dynamic_ids'):
        return None
    ignored = carried_ids(service.ctx, oid) | {oid, target}
    tops = [float(b[2]) for a, b in (service._bounds(other) for other in service.ctx.registry.dynamic_ids()
                                     if other not in ignored)
            if np.all(np.minimum(high, b) - np.maximum(low, a) > .002)]
    lift = max(tops) + .003 - float(low[2]) if tops else None
    if lift is None or not 0. < lift <= PILE_M:
        return None
    return lift if service._free(oid, low + [0., 0., lift], high + [0., 0., lift], target) else None


def _box_distance(xy, box):
    low, high = np.asarray(box[0][:2], float), np.asarray(box[1][:2], float)
    return float(np.linalg.norm(np.maximum(np.maximum(low - xy, xy - high), 0.0)))


def solve(service, oid, target, relation, beside=None, spots=None):
    """Return a single target-bound endpoint; all checks here are zero-tick geometry.

    `beside` names another thing: among the free spots of the target, the one nearest to that
    thing is taken, instead of the one in front of the robot. `spots` are release poses already
    known to work for this very set-down (where the episode's reference let go): they are tried
    first, in order, under the same checks as any other spot."""
    known_spots = [tuple(map(float, s)) for s in spots or ()]   # `spots` is reused below for the candidates
    if relation == 'in' and service._door_closed(target):
        return None, 'target_closed'
    cm = service.world.containers
    if relation == 'in' and cm is not None and cm.is_container(target):
        try:
            floors = {t['slot']: float(t['position'][2]) for t in cm.slot_targets(target)}
            near = None
            if known_spots and floors:
                # Where in the container the reference set this object, if the container is still
                # where the reference had it: the known point lies within it, at the height of its floor.
                low, high = service._bounds(target)
                spot = np.asarray(known_spots[0], float)
                if (np.all(low[:2] <= spot[:2]) and np.all(spot[:2] <= high[:2])
                        and abs(spot[2] - min(floors.values())) <= KNOWN_SLOT_Z_M):
                    near = spot[:2]
            pose = cm.slot_pose(target, oid, near=near)
            # The slot pose is worked out from the object's support points, which for some objects
            # start above their lowest point (the perfume bottle: 7 cm). Whatever the object, its
            # lowest point is not set below the floor of the slot it goes to.
            origin = np.asarray(pose['position'], float)
            sunk = floors[pose['slot']] + .003 - (origin[2] + float(_leveled_geometry(service, oid)[0][2]))
            if sunk > 0.:
                pose = dict(pose, position=[float(v) for v in origin + np.array([0., 0., sunk])])
            # `slot_pose` already lifts the object onto contents it would overlap, so a container
            # that holds something is not full; only an object that cannot fit its opening is refused.
            try:
                # Private record of the geometry a slot placement was decided on.
                c_low, c_high = service._bounds(target)
                r_low, r_high, _ = _leveled_geometry(service, oid)
                paths = service._paths(target)
                _private_log(service, 'container_slot_audit', object_id=oid, container=target, pose=pose,
                             container_bounds=[c_low, c_high], object_relative_bounds=[r_low, r_high],
                             slots=[dict(slot=t['slot'], position=t['position'], occupied_by=t.get('occupied_by'),
                                         support_z=service._support(t['position'][:2], float(c_high[2]), paths,
                                                                    vertical_span=2*float(c_high[2]-c_low[2])+.1))
                                    for t in cm.slot_targets(target)],
                             contents={other: service._bounds(other) for other in service.ctx.registry.dynamic_ids()
                                       if other not in (oid, target) and np.all(
                                           np.minimum(c_high, service._bounds(other)[1]) -
                                           np.maximum(c_low, service._bounds(other)[0]) > 0.)})
            except Exception as error:
                _private_log(service, 'container_slot_audit', object_id=oid, container=target, error=repr(error))
            if pose.get('protrusion_m', 0.) > CONTAINER_PROTRUSION_M:
                return None, 'no_free_endpoint'
            reach = service.ctx.grasp.set_down_reach(oid, pose['position'])
            if not reach.ok:
                service.receipt['reach'] = reach.record() if hasattr(reach, 'record') else None
                service.receipt['unreached'] = [float(v) for v in pose['position'][:2]]
                return None, 'outside_operable_area'
            return ('container', pose), None
        except (KeyError, ValueError):
            return None, 'unsupported_geometry'
    try:
        rel_low, rel_high, orientation = _leveled_geometry(service, oid, preserve_heading=relation == 'on')
    except (KeyError, ValueError, RuntimeError):
        return None, 'unsupported_object_geometry'
    half = (rel_high[:2]-rel_low[:2])/2
    surfaces = service._surfaces()
    choices = []
    near_binding = None
    person_binding = None
    if target.startswith('person:') and relation == 'near':
        from .person_placement import bindings, choices as person_choices, public_bounds
        options = bindings(service, target[len('person:'):])
        if not options:
            return None, 'no_observed_support'
        person_binding = options[0]
        service.receipt['relation_bounds'] = {'near': public_bounds(person_binding)}
        g = person_binding['surface']
        choices = [(xy, float(g['z']), g, 'observed_person_relative_support')
                   for xy in person_choices(person_binding)]
    elif relation == 'in':
        regions = service._interiors(include_static=False).get(target, [])
        if not regions and target.startswith('static:'):
            regions = service._static_interiors().get(target, [])
        if not regions:
            return None, 'unsupported_geometry'
        for g in regions:
            lo, hi = g['world_low'], g['world_high']
            if g.get('static'):
                # A fixed scene cavity has no authored floor: measure it, and keep the points
                # that are walled in on all four sides.
                for x in np.linspace(lo[0], hi[0], 9)[1:-1]:
                    for y in np.linspace(lo[1], hi[1], 9)[1:-1]:
                        cavity_floor = service._scan_floor((x, y), lo[2], hi[2], g['paths'])
                        if cavity_floor is not None and service._enclosed_floor((x, y), cavity_floor, lo, hi, g['paths']):
                            choices.append((np.array([x, y], float), float(cavity_floor), g,
                                            'static_cavity_measured_floor'))
                continue
            spots = authored_spots(service._config(), target, relation, region_bounds=[(lo, hi)])
            source = 'target_bound_authored_release_pose' if spots else 'target_cavity_geometry'
            if spots:
                service.receipt['relation_bounds'] = {'in': dict(AUTHORED_RELEASE)}
            if not spots:
                spots = [(float((lo[0]+hi[0])/2), float((lo[1]+hi[1])/2), float(lo[2]))]
            # Recipes can be occupied or miss the live fit after a grasp changes
            # the object's yaw. Search the same cavity after those poses fail.
            choices.extend((point[:2], float(point[2]), g, 'target_cavity_floor_grid')
                           for point in _interior_floor_grid(g, rel_low, rel_high)
                           if not any(np.allclose(point, spot, atol=1.e-9, rtol=0.) for spot in spots))
            for spot in spots:
                choices.append((np.asarray(spot[:2], float), float(spot[2]), g,
                                source))
    elif target in surfaces and relation == 'on':
        g = surfaces[target]
        if g.get('floor_patch_discovery') is True:
            spots = _floor_spots(service, oid, g, rel_low, rel_high)
            source = 'selected_floor_local_geometry'
        else:
            spots = authored_spots(service._config(), target, relation)
            if not spots:
                lo, hi = g['poly'].min(0), g['poly'].max(0)
                # Fallback only within this selected support, never across task targets.
                spots = [(x, y, g['z']) for x in np.linspace(lo[0], hi[0], 9)
                         for y in np.linspace(lo[1], hi[1], 9)]
            source = 'selected_surface_geometry'
        choices = [(np.asarray(p[:2], float), float(p[2]), g, source) for p in spots]
        if g.get('floor_patch_discovery') is not True:
            # Authored spots can all be taken or out of reach while free surface remains beside the
            # robot. After them, propose a local grid on this same surface within the arm's reach;
            # the footprint, overlap, reach and support checks below still decide.
            choices.extend((np.asarray(p[:2], float), float(p[2]), g, 'selected_surface_local_grid')
                           for p in _floor_spots(service, oid, g, rel_low, rel_high))
            choices.extend((np.asarray(p[:2], float), float(p[2]), g, 'selected_surface_measured_grid')
                           for p in _live_surface_spots(service, oid, g, rel_low, rel_high))
    elif service.ctx.registry.get(target) is not None:
        a, b = service._bounds(target)
        if relation == 'on':
            g = dict(kind='object', paths=service._paths(target), target=target)
            spots = authored_spots(service._config(), target, 'on')
            if spots:
                # Registered seating coordinates use the original Magic body-origin
                # convention; align them with the target's current translation.
                try:
                    spots = _move_registered_spots(service, target, spots)
                except (KeyError, ValueError, np.linalg.LinAlgError):
                    return None, 'unsupported_target_geometry'
                # Start above the live top so a slightly low seating recipe cannot
                # interpenetrate the support and throw the object off during release.
                choices = [(p[:2], max(float(p[2]), float(b[2])+.003-float(rel_low[2])),
                            g, 'target_bound_authored_seating_pose')
                           for p in spots]
                service.receipt['relation_bounds'] = {'on': dict(AUTHORED_RELEASE)}
            else:
                own = [surface for surface in surfaces.values()
                       if surface.get('floor_patch_discovery') is not True
                       and set(surface.get('paths') or ()) & set(g['paths'] or ())]
                if own:
                    # "On" an object that has registered support surfaces means its top one: a
                    # shelf unit's or a stand's top, not whatever lies under its bounding-box centre.
                    top = max(own, key=lambda surface: surface['z'])
                    lo, hi = top['poly'].min(0), top['poly'].max(0)
                    choices = [(np.array([x, y], float), float(top['z']), top, 'target_registered_top_surface')
                               for x in np.linspace(lo[0], hi[0], 5) for y in np.linspace(lo[1], hi[1], 5)]
                else:
                    choices = [((a[:2]+b[:2])/2, float(b[2]), g, 'live_target_top')]
        elif relation == 'near':
            supports = [g for key, g in surfaces.items() if key in service.known
                        and abs(a[2]-g['z']) < .04
                        and point_in_polygon((a[:2]+b[:2])/2, g['poly'])]
            if not supports:
                return None, 'no_observed_support'
            near_binding = _near_binding(service, target)
            if declared_near(service._config(), target) and near_binding is None:
                return None, 'no_observed_support'
            g = near_binding['surface'] if near_binding else min(supports, key=lambda v: abs(a[2]-v['z']))
            if near_binding:
                bounds = {'near': near_binding['public']}
                service.receipt['relation_bounds'] = bounds
                service.known[target]['relation_bounds'] = bounds
                choices.extend((p[:2], float(p[2]), g, 'target_bound_authored_near_spot')
                               for p in near_binding['spots'])
            for gap in (.05, .09, .13):
                for x, y in itertools.product(
                        (a[0]-half[0]-gap, (a[0]+b[0])/2, b[0]+half[0]+gap),
                        (a[1]-half[1]-gap, (a[1]+b[1])/2, b[1]+half[1]+gap)):
                    proposed = (np.r_[np.array([x, y])-half, g['z']],
                                np.r_[np.array([x, y])+half, g['z']+rel_high[2]-rel_low[2]])
                    if near_binding or NEAR_GAP[0] <= gap_xy((a,b), proposed) <= NEAR_GAP[1]:
                        choices.append((np.array([x,y]), float(g['z']), g, 'live_target_near_on_observed_surface'))
            if near_binding:
                # Axis-only offsets miss off-axis pockets beside holes or edges.
                # All added endpoints retain the same footprint/support/reach checks.
                choices.extend((xy, float(g['z']), g, 'live_target_near_on_observed_surface')
                               for xy in _near_disk(near_binding['center'],
                                                    near_binding['public']['max_distance_m']))
        else:
            return None, 'unsupported_relation'
    else:
        return None, 'unsupported_geometry'
    beside_box = None
    if beside is not None:
        if relation != 'on' or near_binding or person_binding or not choices:
            return None, 'unsupported_relation'
        beside_box = _beside_box(service, beside)
        if beside_box is None:
            return None, 'no_observed_support'
        support = choices[0][2]
        if support.get('kind') == 'surface' and support.get('poly') is not None:
            # A fine grid over the support, near the thing: a coarse one can miss the strip of a
            # table that lies in front of one seat.
            poly = np.asarray(support['poly'], float)
            lo, hi = poly.min(0), poly.max(0)
            for x in np.arange(lo[0] + BESIDE_GRID_M / 2, hi[0], BESIDE_GRID_M):
                for y in np.arange(lo[1] + BESIDE_GRID_M / 2, hi[1], BESIDE_GRID_M):
                    xy = np.array([x, y], float)
                    if _box_distance(xy, beside_box) <= BESIDE_WITHIN_M and point_in_polygon(xy, poly):
                        choices.append((xy, float(support['z']), support, 'selected_surface_geometry'))
        service.receipt['beside'] = dict(thing=beside, bounds=[list(map(float, beside_box[0])), list(map(float, beside_box[1]))])
    here = np.asarray(service.ctx.registry.position(oid), float)
    try:
        # Among free spots, prefer the one in front of the robot: a robot that faces what it sets
        # something down on puts it straight ahead. The scripted references let go a median
        # 0.71 m ahead of the base centre (529 set-downs), where the held object itself is
        # carried beside the mast.
        (rx, ry, _rz), ryaw = service.world.robot_pose()
        here = np.array([rx + SET_DOWN_AHEAD_M*math.cos(ryaw), ry + SET_DOWN_AHEAD_M*math.sin(ryaw), here[2]])
        if (relation == 'on' and target in surfaces and not near_binding and not person_binding
                and beside_box is None and surfaces[target].get('floor_patch_discovery') is not True):
            # The preferred spot itself, not only the nearest point of a coarse grid: a 9 x 9 grid
            # over a dining table has points 10 to 20 cm apart, which is enough to miss a delivery
            # zone (M10@0109: 1.27 m from the person against 1.25 m). The usual checks still decide.
            # ... and a 5 cm patch round it, so that when the spot itself overhangs an edge the
            # next choice is centimetres away rather than at the next coarse grid point.
            choices.extend((here[:2] + np.array([dx, dy]) * .05, float(surfaces[target]['z']), surfaces[target],
                            'selected_surface_geometry')
                           for dx in range(-3, 4) for dy in range(-3, 4))
    except Exception:
        pass
    if beside_box is not None:
        centre = (np.asarray(beside_box[0][:2], float) + np.asarray(beside_box[1][:2], float)) / 2
        choices.sort(key=lambda row: (round(_box_distance(np.asarray(row[0], float), beside_box), 2),
                                      float(np.linalg.norm(np.asarray(row[0], float) - centre))))
    elif near_binding:
        choices.sort(key=lambda row: (row[3] != 'target_bound_authored_near_spot',
                    float(np.linalg.norm(np.asarray(row[0])-near_binding['center']))))
    elif person_binding:
        center = np.asarray(person_binding['segment'], float).mean(axis=0)
        choices.sort(key=lambda row: (float(np.linalg.norm(np.asarray(row[0])-center)),
                                     float(np.linalg.norm(np.asarray(row[0])-here[:2]))))
    elif relation == 'near':
        # Near an object means the closest free spot on its support, even when the
        # robot faces a farther corner. The usual endpoint checks still decide.
        low, high = service._bounds(target)
        center = (np.asarray(low[:2]) + np.asarray(high[:2])) / 2
        choices.sort(key=lambda row: (float(np.linalg.norm(np.asarray(row[0])-center)),
                                     float(np.linalg.norm(np.asarray(row[0])-here[:2]))))
    else:
        # Existing authored/centre candidates retain priority. The additional
        # cavity floor grid only runs after those exact endpoints are refused.
        choices.sort(key=lambda row: (2 if row[3] == 'selected_surface_measured_grid' else
                                     int(row[3] in ('target_cavity_floor_grid', 'selected_surface_local_grid')),
                                     float(np.linalg.norm(np.asarray(row[0])-here[:2]))))
    if known_spots and choices:
        support = choices[0][2]
        # A known spot is where the bottom of the object came to rest: the object is set on it like
        # on any other spot (levelled, a few millimetres above the support), not sunk in to its origin.
        choices = [(np.asarray(s[:2], float), float(s[2]), support, 'known_release_spot')
                   for s in known_spots] + choices
    saw_reach_failure = False
    taken = None                 # the first spot refused only because something already lies there
    rejection_counts, examples = {}, {}
    examined = 0
    target_bounds = service._bounds(target) if service.ctx.registry.get(target) is not None else None
    def reject(reason, **details):
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        if reason not in examples:
            examples[reason] = dict(candidate_xy=xy, floor_z=floor, source=source,
                                    support_paths=g.get('paths'), **details)
    def audit(selected=None):
        _private_log(service, 'direct_placement_candidate_audit',
            schema='hera.direct-placement-candidate-audit/v1',
            placement_id=(service.receipt or {}).get('id'), object_id=oid,
            target_id=target, relation=relation, episode_time_s=service._time(),
            episode_step=getattr(service.ctx,'step',None),
            target_bounds=target_bounds, relative_object_bounds=[rel_low,rel_high],
            generated_candidates=len(choices), examined_candidates=examined,
            rejection_counts=rejection_counts, first_examples=examples, selected=selected)
    for xy, floor, g, source in choices[:512]:
        examined += 1
        if not np.isfinite(xy).all() or not math.isfinite(floor):
            reject('nonfinite_pose')
            continue
        measured_surface = source == 'selected_surface_measured_grid'
        measured_cavity = source == 'target_cavity_floor_grid'
        if measured_surface or measured_cavity:
            # A patch can cover a pillow rather than the mattress. Measure the
            # same furniture near its authored height before checking the pose.
            span = .6 if measured_surface else max(.12, float(g['world_high'][2]-g['world_low'][2]))
            support_z = service._support(xy, floor, g['paths'], vertical_span=span)
            if support_z is None or not math.isfinite(support_z):
                reject('physical_support', point=xy, measured_support_z=support_z)
                continue
            floor = support_z
        if source == 'known_release_spot':
            # The reference let go at this point, sometimes on the support and sometimes above it
            # (over a sink: it drops in). The object is set on what lies under the point when that
            # is close below, and at the point itself when nothing is found (an oven rack).
            under = service._support(xy, floor, g['paths'], vertical_span=2*KNOWN_DROP_M)
            if under is not None and math.isfinite(under) and floor - KNOWN_DROP_M <= under <= floor + 0.02:
                floor = under
        authored_release = source in ('target_bound_authored_release_pose',
                                      'target_bound_authored_seating_pose')
        # A historical recipe is the native Magic body-origin release pose.
        # In particular a jar-rim drop is not a settled support-top height.
        position = (np.r_[xy, floor] if authored_release else
                    np.r_[xy-(rel_low[:2]+rel_high[:2])/2, floor+.003-rel_low[2]])
        low, high = position+rel_low, position+rel_high
        if near_binding:
            center = (low[:2]+high[:2])/2
            if (np.linalg.norm(center-near_binding['center']) >
                    near_binding['public']['max_distance_m']+1.e-9):
                reject('near_distance', center=center, target_center=near_binding['center'],
                       distance_m=float(np.linalg.norm(center-near_binding['center'])),
                       limit_m=near_binding['public']['max_distance_m'])
                continue
            target_low, target_high = service._bounds(target)
            if np.all(np.minimum(high, target_high)-np.maximum(low, target_low) > .002):
                reject('selected_target_overlap', object_bounds=[low,high])
                continue
        footprint = np.array([[x,y] for x in (low[0],high[0]) for y in (low[1],high[1])])
        if person_binding:
            from .person_placement import distance_xy
            center = (low[:2]+high[:2])/2
            if (distance_xy(center, person_binding['segment']) > person_binding['radius']+1.e-9
                    or not all(point_in_polygon(p, person_binding['polygon']) for p in footprint)):
                reject('person_support_region', object_bounds=[low,high])
                continue
        resting = footprint
        # A known release spot is where this very object was physically set down before: the
        # authored outline of the support and the support ray do not decide it (a bed's edge, an
        # oven rack above the floor the caller named). Whether it is free and within reach still does.
        proven = source == 'known_release_spot'
        if g['kind'] == 'surface' and not measured_surface and not proven:
            poly = np.asarray(g['poly'], float)
            if np.any((high-low)[:2] > poly.max(0)-poly.min(0)):
                # Wider than the surface itself (a large toy on a narrow bench): it overhangs
                # wherever it is put, so only the middle half of its footprint must be supported.
                resting = (footprint + (low[:2]+high[:2])/2) / 2
            if not all(point_in_polygon(p,g['poly']) for p in resting):
                reject('support_polygon', footprint=footprint, polygon=g['poly'])
                continue
        if relation == 'in':
            points = (np.linalg.inv(g['matrix']) @ np.c_[corners(low,high),np.ones(8)].T).T[:,:3]
            too_tall = (high[2]-low[2]) > (g['high'][2]-g['low'][2])
            if authored_release or too_tall:
                # The chosen release projects into this cavity, then follows the
                # original native drop. Do not demand pre-drop vertical containment.
                # The same holds for something held upright that is taller than the cavity
                # (chopsticks into a drawer): it is let go inside the opening and lies down.
                if (np.any(points[:, :2] < g['low'][:2]-.005) or
                        np.any(points[:, :2] > g['high'][:2]+.005)):
                    reject('interior_xy', object_points=points, region_low=g['low'],region_high=g['high'])
                    continue
            elif np.any(points < g['low']-.005) or np.any(points > g['high']+.005):
                reject('interior_volume', object_points=points,region_low=g['low'],region_high=g['high'])
                continue
        if not service._free(oid,low,high,target):
            if taken is None and (relation == 'in' or proven):
                taken = (position, low, high, source, g)
            reject('occupied_endpoint', object_bounds=[low,high])
            continue
        reach = service.ctx.grasp.set_down_reach(oid,position)
        if not reach.ok:
            saw_reach_failure = True
            service.receipt['reach'] = reach.record() if hasattr(reach,'record') else None
            # The first spot that is free and supported but beyond the arm: where the robot would
            # have to stand by to set the object down there.
            service.receipt.setdefault('unreached', [float(position[0]), float(position[1])])
            reject('reach', reach=service.receipt['reach'],object_bounds=[low,high])
            continue
        if g['kind'] == 'surface' and not proven:
            # Surfaces can include holes, so check their entire footprint.
            # Cavities already have measured centre support and containment:
            # a curved bowl need not support every corner of an item's AABB.
            # Authored recipes and the original centre keep their semantics.
            # These static rays do not advance physics or render images.
            supported = True
            for point in [xy, *resting]:
                support_z = service._support(point, floor, g['paths'],
                                             ignore_object=target if relation == 'near' else None)
                if (support_z is None or not math.isfinite(support_z) or
                        abs(support_z-floor) > SUPPORT_TOLERANCE_M):
                    supported = False
                    reject('physical_support', point=point, measured_support_z=support_z,
                           object_bounds=[low,high],footprint=footprint)
                    break
            if not supported:
                continue
        # The receipt describes the selected endpoint, not an earlier refusal.
        service.receipt['reach'] = reach.record() if hasattr(reach, 'record') else None
        audit(dict(position=position, object_bounds=[low,high],source=source,
                   reach=service.receipt['reach'],support_paths=g.get('paths')))
        return ('pose', (position, dict(orientation_wxyz=orientation, source=source))), None
    if taken is not None:
        # A cavity that already holds things is not full: what fits nowhere beside them lies on
        # them (the third fruit in a basket), as far as PILE_M above the first spot that was taken.
        # The same for a known spot that is taken: the reference set this object on what lies there.
        position, low, high, source, g = taken
        lift = _onto_contents(service, oid, low, high, target)
        if lift is not None:
            position = position + np.array([0., 0., lift])
            reach = service.ctx.grasp.set_down_reach(oid, position)
            if reach.ok:
                service.receipt['reach'] = reach.record() if hasattr(reach, 'record') else None
                audit(dict(position=position, object_bounds=[low + [0., 0., lift], high + [0., 0., lift]],
                           source=source + '_on_contents', reach=service.receipt['reach'], support_paths=g.get('paths')))
                return ('pose', (position, dict(orientation_wxyz=orientation, source=source))), None
    audit()
    return None, 'outside_operable_area' if saw_reach_failure else 'no_free_endpoint'
