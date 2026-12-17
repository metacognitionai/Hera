"""Recognize nearby assisted placement supports with the robot's real camera rays."""
import math

import numpy as np

from ..scenario.geometry import hit_belongs_to

# Composed M14 geometry, including the specific tray collider (not the entire appliance).
SUPPORTS = {
    'sink': 'Meshes/kitchen_363/basin_0000',
    'drip_tray': 'HERA/Objects/coffee_machine/machine/colliders/tray',
    'p1_desk': 'Meshes/studyroom_857/desk_0000',
}


def _patch(ctx, name, prim):
    from pxr import Usd, UsdGeom
    cfg = ctx.runtime.config
    if name == 'sink':
        volume = cfg['volumes'][name]
        if not volume['frame'].get('world'):
            return None
        low, high = np.asarray(volume['box'], dtype=float)
        z = (low[2] + high[2]) / 2
    elif name == 'p1_desk':
        surface = cfg['surfaces'][name]
        low, high = np.asarray(surface['aabb'], dtype=float)
        z = float(surface['top_z'])
    else:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide'])
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if bounds.IsEmpty():
            return None
        low, high = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
        z = high[2]
    if not (np.isfinite(low).all() and np.isfinite(high).all() and math.isfinite(z)
            and np.all(high[:2] > low[:2])):
        return None
    # Sample the physical surface rather than handing its dimensions or pose to the policy.
    return np.array([[low[0]+u*(high[0]-low[0]), low[1]+v*(high[1]-low[1]), z]
                     for u in (.18, .50, .82) for v in (.18, .50, .82)], dtype=float)


def camera_sees_support(tracker, support, points, valid_cameras, height_slack=.06):
    """Use the usual angular-size/frustum thresholds; at least three rays must hit THIS support."""
    support_paths = (support,) if isinstance(support, str) else tuple(support)
    center = points.mean(axis=0)
    for camera in tracker.cameras:
        if camera.name not in valid_cameras:
            continue
        pose = camera.pose()
        origin = np.asarray(pose[0])
        distance = float(np.linalg.norm(center-origin))
        limit = camera.recognition_range_m or tracker.max_recognition_distance_m
        if limit is not None and distance > limit:
            continue
        inside = points[camera.in_frustum(points, pose, tracker.max_range_m)]
        hits = []
        needed = max(3, int(tracker.min_visible_points),
                     math.ceil(tracker.min_visible_fraction * len(points)))
        if len(inside) < needed:
            continue
        for point in inside:
            direction = point-origin
            length = float(np.linalg.norm(direction))
            if length < 1.e-5:
                continue
            # A clear ray into empty space cannot identify a surface. Extend a short
            # distance into a basin so the first actual inside wall can be recognized.
            hit = tracker.raycaster.cast(origin, direction/length, length+.40, tracker.ignore_prefixes)
            if (hit is not None and hit_belongs_to(hit, support_paths) and len(hit.position)==3
                    and abs(hit.position[2]-point[2]) <= height_slack
                    and math.dist(hit.position, point) <= .40):
                hits.append(hit.position)
        if len(hits) >= needed:
            pixels = camera.project(np.asarray(hits), pose)
            if np.isfinite(pixels).all() and np.ptp(pixels,axis=0).max() >= tracker.min_extent_px:
                return True
    return False


def visible_supports(ctx, place_clips, valid_cameras, local_range):
    if not valid_cameras:
        return set()
    world = ctx.runtime.world
    tracker = getattr(world, 'perception', None)
    if tracker is None or not getattr(tracker, 'raycaster', None):
        return set()
    robot, _ = world.robot_pose()
    result = set()
    for clip in place_clips:
        name = clip['target']
        if name not in SUPPORTS or math.dist(robot[:2], clip['entry_base'][:2]) > local_range:
            continue
        path = f"{ctx.scene_root}/{SUPPORTS[name]}"
        prim = ctx.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid() or not prim.IsActive():
            continue
        try:
            points = _patch(ctx, name, prim)
            seen = points is not None and camera_sees_support(
                tracker, path, points, valid_cameras, .22 if name == 'sink' else .06)
        except (KeyError, ValueError, RuntimeError):
            # Missing geometry or unavailable live queries cannot prove a support is visible.
            seen = False
        if seen:
            result.add(name)
    return result
