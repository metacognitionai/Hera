"""Positive current-camera visibility for source-bound named assisted supports.

Only public destination IDs are returned. Calibration and geometry remain private;
unknown geometry fails closed. There is no nearest-geometry/name guessing.
"""
import math


def support_binding(config, destination):
    """Exact case-schema bindings, including explicit aliases in qualified recipes."""
    target = config.get('set_down_targets', {}).get(destination, {})
    surface = config.get('surfaces', {}).get(target.get('surface', destination))
    if surface and isinstance(surface.get('object'), str):
        return {'path': surface['object'], 'surface': surface}
    if destination in config.get('placements', {}):
        return {'path': 'HERA/Objects/' + destination}
    frame = config.get('volumes', {}).get(destination, {}).get('frame', {})
    if frame.get('object'):
        return {'path': 'HERA/Objects/' + frame['object']}
    if frame.get('prim'):
        suffix = '/machine/colliders/tray' if destination == 'drip_tray' else ''
        return {'path': frame['prim'] + suffix}
    explicit = {'plant_stand_top': 'plant_stand', 'pan': 'frying_pan'}
    if destination in explicit and explicit[destination] in config.get('placements', {}):
        return {'path': 'HERA/Objects/' + explicit[destination]}
    if destination == 'sink' and frame.get('world'):
        inst = config.get('instantiation', {})
        counter = inst.get('coffee_machine', {}).get('counter')
        basin = inst.get('sink')
        if isinstance(counter, str) and isinstance(basin, str) and '/' not in basin:
            return {'path': counter.rsplit('/', 1)[0] + '/' + basin,
                    'volume': config['volumes']['sink'], 'height_slack': .22}
    # These names are authored floor destinations in the imported E15 case, not
    # object IDs or arbitrary names inferred from English descriptions.
    if (config.get('case_id') == 'E15' and config.get('episode') == 'E15_shoe_shelf'
            and config.get('layout') == 'kujiale_0055'
            and destination in ('floor_by_shelf', 'p2_feet')
            and isinstance(config.get('floor'), dict) and config['floor'].get('objects')):
        spots = target.get('spots')
        if (isinstance(spots, list) and spots
                and all(isinstance(p, (list, tuple)) and len(p) == 3
                        and all(type(v) in (int, float) and math.isfinite(v) for v in p)
                        and p[2] == 0 for p in spots)):
            return {'path': 'Meshes/floor', 'floor_spots': spots}
    return None


def camera_sees_floor_spot(tracker, support, spots, valid_cameras):
    """Recognize an authored spot plus a real camera footprint on its live floor.

    The nine sample rays use the camera's existing pixel recognition scale. Their
    world intersections use the authored floor height, not an invented placement
    region, a source object's future pose, or the room-wide floor bounding box.
    """
    import numpy as np
    from ..scenario.geometry import hit_belongs_to
    from .visible_receptacles import camera_sees_support
    for camera in tracker.cameras:
        if camera.name not in valid_cameras:
            continue
        pose = camera.pose(); origin, rotation = map(np.asarray, pose)
        fx, fy = camera.focal_px(); width, height = camera.resolution
        extent = max(1., float(tracker.min_extent_px))
        for spot in spots:
            point = np.asarray(spot, dtype=float)
            if not camera.in_frustum([point], pose, tracker.max_range_m)[0]:
                continue
            direction = point-origin; length = float(np.linalg.norm(direction))
            if length < 1.e-5:
                continue
            hit = tracker.raycaster.cast(origin, direction/length, length+.40, tracker.ignore_prefixes)
            # The authored target itself must be visible. Seeing neighbouring floor
            # around an occluding body must not expose the hidden destination.
            if not (hit is not None and hit_belongs_to(hit, (support,))
                    and len(hit.position) == 3 and math.dist(hit.position, point) <= .06):
                continue
            pixel = camera.project([point], pose)[0]; samples = []
            for du in (-extent, 0., extent):
                for dv in (-extent, 0., extent):
                    ray = rotation @ np.array([(pixel[0]+du-width/2)/fx,
                                               -(pixel[1]+dv-height/2)/fy, -1.])
                    if abs(ray[2]) < 1.e-12:
                        continue
                    distance = (point[2]-origin[2])/ray[2]
                    sample = origin+distance*ray
                    if distance > 0 and np.isfinite(sample).all() and math.dist(sample, point) <= .40:
                        samples.append(sample)
            # Retain the existing nine-point support visibility thresholds. A
            # grazing view cannot enlarge the target to distant floor geometry.
            if len(samples) == 9 and camera_sees_support(
                    tracker, support, np.asarray(samples), {camera.name}):
                return True
    return False


def scene_path(root, path):
    if path.startswith('/Root/'):
        return root + path[len('/Root'):]
    if not path.startswith('/'):
        return root.rstrip('/') + '/' + path
    return path if path.startswith(root.rstrip('/') + '/') else None


def visible_destinations(ctx, operations, valid_cameras, local_range):
    if not valid_cameras:
        return set()
    import numpy as np
    from .visible_receptacles import camera_sees_support
    from pxr import Usd, UsdGeom
    world = ctx.runtime.world
    tracker = getattr(world, 'perception', None)
    if tracker is None or not getattr(tracker, 'raycaster', None):
        return set()
    robot, _ = world.robot_pose(); result = set()
    for op in operations:
        if op.operation != 'place' or math.dist(robot[:2], op.entry_base[:2]) > local_range:
            continue
        name = op.destination_id; binding = support_binding(ctx.runtime.config, name)
        if not binding:
            continue
        path = scene_path(ctx.scene_root, binding['path'])
        if path is None:
            continue
        prim = ctx.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid() or not prim.IsActive():
            continue
        try:
            if 'floor_spots' in binding:
                if camera_sees_floor_spot(tracker, path, binding['floor_spots'], valid_cameras):
                    result.add(name)
                continue
            if 'surface' in binding:
                surface = binding['surface']; low, high = np.asarray(surface['aabb'], dtype=float); z = float(surface['top_z'])
            elif 'volume' in binding:
                low, high = np.asarray(binding['volume']['box'], dtype=float); z = float((low[2]+high[2])/2)
            else:
                cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render','proxy','guide'])
                box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if box.IsEmpty():continue
                low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax()); z = float(high[2])
            if not (np.isfinite(low).all() and np.isfinite(high).all() and math.isfinite(z) and np.all(high[:2] > low[:2])):
                continue
            points = np.array([[low[0]+u*(high[0]-low[0]),low[1]+v*(high[1]-low[1]),z]
                               for u in (.18,.5,.82) for v in (.18,.5,.82)], dtype=float)
            if camera_sees_support(tracker,path,points,valid_cameras,binding.get('height_slack',.06)):
                result.add(name)
        except (KeyError,ValueError,RuntimeError):
            continue
    return result
