"""Private authored support points for an explicitly selected Magic target.

The caller owns target admission and passes only that target's current world
regions. This helper never selects a target, reads goals, or changes scene state.
Surface z values are support-top coordinates; historical interior spots retain
the original native Magic body-origin release-pose semantics.
"""
from collections.abc import Mapping
import math
import numpy as np
from .assembly import zone_spots
from .geometry import point_in_polygon


def _array(value, shape):
    try:
        value=np.asarray(value,dtype=float)
    except (TypeError,ValueError):
        return None
    return value if value.shape==shape and np.isfinite(value).all() else None


def _regions(values):
    regions=[]
    for value in values:
        box=_array(value,(2,3))
        if box is not None and np.all(box[1]>box[0]):
            regions.append(box)
    return regions


def declared_affordance(config, target_id, relation):
    """Physical metadata for the model-selected target/relation; no goal lookup."""
    catalog = config.get('placement_affordances', {}) if isinstance(config, Mapping) else {}
    target = catalog.get(target_id, {}) if isinstance(catalog, Mapping) else {}
    row = target.get(relation, {}) if isinstance(target, Mapping) else {}
    return dict(row) if isinstance(row, Mapping) else {}


def authored_spots(config, target_id, relation, *, region_bounds=()):
    """Return finite ordered-unique support points bound to the selected target.

    surface:<key>/on uses only recipes whose surface equals key. Interior
    recipes are admitted geometrically inside region_bounds=((low,high),...),
    supplied from the selected target. An exact target-keyed rim-drop recipe
    may start above that cavity, but must project inside its XY bounds and not
    below its floor. Unbound recipes retain the full 3D membership requirement.
    Ordinary object on/near uses live geometry elsewhere and returns no recipe.
    """
    if not isinstance(config,Mapping) or not isinstance(target_id,str) or not target_id:
        return []
    recipes=config.get('set_down_targets') or {}
    if not isinstance(recipes,Mapping):
        return []
    points=[]
    binding = declared_affordance(config, target_id, relation)
    selected_recipe = binding.get('recipe')
    if relation == 'on' and not target_id.startswith('surface:'):
        spec = recipes.get(selected_recipe, {}) if isinstance(selected_recipe, str) else {}
        for value in spec.get('spots', ()) if isinstance(spec, Mapping) else ():
            point = _array(value, (3,))
            if point is not None:
                points.append(tuple(map(float, point)))
    elif relation=='in' and not target_id.startswith('surface:'):
        regions=_regions(region_bounds)
        if not regions:
            return []
        for recipe_id, spec in recipes.items():
            if selected_recipe is not None and recipe_id != selected_recipe:
                continue
            if not isinstance(spec,Mapping):
                continue
            spots=spec.get('spots') or ()
            if not isinstance(spots,(list,tuple)):
                continue
            for value in spots:
                point=_array(value,(3,))
                if point is None:
                    continue
                bound_release = recipe_id == target_id or recipe_id == selected_recipe
                if any(np.all(point[:2] >= box[0, :2]) and
                       np.all(point[:2] <= box[1, :2]) and point[2] >= box[0, 2] and
                       (bound_release or point[2] <= box[1, 2]) for box in regions):
                    points.append(tuple(map(float, point)))
    elif relation=='on' and target_id.startswith('surface:'):
        key=target_id[len('surface:'):]
        surfaces=config.get('surfaces') or {}
        surface=surfaces.get(key) if isinstance(surfaces,Mapping) else None
        if not isinstance(surface,Mapping):
            return []
        try:
            top=float(surface['top_z'])
        except (KeyError,TypeError,ValueError):
            return []
        if not math.isfinite(top):
            return []
        polygon=None
        if surface.get('polygon') is not None:
            try:
                polygon=np.asarray(surface['polygon'],dtype=float)
            except (TypeError,ValueError):
                return []
            if (polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3
                    or not np.isfinite(polygon).all()):
                return []
            area=abs(float(np.dot(polygon[:,0],np.roll(polygon[:,1],1))
                           -np.dot(polygon[:,1],np.roll(polygon[:,0],1))))
            if area<=1.e-12:
                return []
        default=surface.get('aabb')
        if default is None and polygon is not None:
            default=[polygon.min(0),polygon.max(0)]
        for spec in recipes.values():
            if not isinstance(spec,Mapping) or spec.get('surface')!=key:
                continue
            box=_array(spec.get('aabb',default),(2,2))
            if box is None or not np.all(box[1]>box[0]):
                continue
            try:
                inset=float(spec.get('inset_m',.08))
                spacing=float(spec.get('spacing_m',.10))
            except (TypeError,ValueError):
                continue
            if not math.isfinite(inset) or inset<0 or not math.isfinite(spacing) or spacing<=0:
                continue
            explicit = []
            for value in spec.get('spots') or ():
                point = _array(value, (3,))
                if (point is not None and np.all(point[:2] >= box[0]) and np.all(point[:2] <= box[1])
                        and (polygon is None or point_in_polygon(point[:2], polygon))):
                    # A surface recipe names support points, even if its release was authored higher.
                    explicit.append((float(point[0]), float(point[1]), top))
            if explicit:
                points.extend(explicit)
                continue
            for point in zone_spots({'aabb':box,'top_z':top},inset_m=inset,spacing_m=spacing):
                if polygon is None or point_in_polygon(point[:2],polygon):
                    points.append(tuple(map(float,point)))
    seen=set()
    result=[]
    for point in points:
        if all(math.isfinite(v) for v in point) and point not in seen:
            seen.add(point)
            result.append(point)
    return result


def declared_near(config, target_id):
    """Geometry declared for this explicitly selected object anchor, never goal state.

    Historical set-down spots are bound by the declaration's selected support
    and radius. A recipe elsewhere cannot select another model target.
    """
    if not isinstance(config, Mapping):
        return []
    deliveries = config.get('deliveries') or {}
    surfaces = config.get('surfaces') or {}
    recipes = config.get('set_down_targets') or {}
    if not all(isinstance(v, Mapping) for v in (deliveries, surfaces, recipes)):
        return []
    by_surface = {}
    declared = declared_affordance(config, target_id, 'near')
    if declared:
        key = declared.get('surface')
        surface = surfaces.get(key) if isinstance(key, str) else None
        try:
            radius = float(declared['max_distance_m'])
            top = float(surface['top_z'])
        except (KeyError, TypeError, ValueError):
            return []
        if not math.isfinite(radius) or radius <= 0 or not math.isfinite(top):
            return []
        by_surface[key] = dict(surface=key, radius_m=radius, top_z=top, spots=[])
    for spec in (() if declared else deliveries.values()):
        if not isinstance(spec, Mapping) or spec.get('anchor') != {'object': target_id}:
            continue
        key = spec.get('surface')
        surface = surfaces.get(key) if isinstance(key, str) else None
        if not isinstance(surface, Mapping):
            continue
        try:
            radius, top = float(spec['radius_m']), float(surface['top_z'])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(radius) or radius <= 0 or not math.isfinite(top):
            continue
        if key not in by_surface or radius < by_surface[key]['radius_m']:
            by_surface[key] = dict(surface=key, radius_m=radius, top_z=top, spots=[])
    for key, row in by_surface.items():
        surface = surfaces[key]
        polygon = surface.get('polygon')
        if polygon is None:
            box = _array(surface.get('aabb'), (2, 2))
            if box is None:
                continue
            polygon = [box[0], [box[1, 0], box[0, 1]], box[1],
                       [box[0, 0], box[1, 1]]]
        try:
            polygon = np.asarray(polygon, float)
        except (TypeError, ValueError):
            continue
        if polygon.ndim != 2 or polygon.shape[1] != 2 or not np.isfinite(polygon).all():
            continue
        for spec in recipes.values():
            if not isinstance(spec, Mapping) or spec.get('surface', key) != key:
                continue
            values = spec.get('spots') or ()
            if not isinstance(values, (list, tuple)):
                continue
            for value in values:
                point = _array(value, (3,))
                if (point is not None and abs(point[2]-row['top_z']) <= .02
                        and point_in_polygon(point[:2], polygon)):
                    spot = tuple(map(float, point))
                    if spot not in row['spots']:
                        row['spots'].append(spot)
    return list(by_surface.values())
