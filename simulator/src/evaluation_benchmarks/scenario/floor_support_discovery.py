"""Discover a visible part of a physical floor without publishing task regions.

Large floor meshes span multiple camera views. Their full bounding-box centre
and a sparse grid over the whole room are not a useful visibility test. Test
bounded nearby patches of that same mesh using the unchanged camera/ray rules.
"""
import math
import numpy as np

from .geometry import point_in_polygon

PATCH_SIZE_M = 1.0
MAX_PATCHES_PER_CAMERA = 12


def floor_point_sets(geometry, tracker, valid_cameras):
    """Yield at most twelve physical patch candidates per current camera."""
    polygon = np.asarray(geometry["poly"], float)
    z = float(geometry["z"])
    if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
            or not np.isfinite(polygon).all() or not math.isfinite(z)):
        return
    low, high = polygon.min(0), polygon.max(0)
    if np.any(high <= low):
        return
    counts = np.maximum(1, np.ceil((high-low)/PATCH_SIZE_M).astype(int))
    for camera in tracker.cameras:
        if camera.name not in valid_cameras:
            continue
        pose = camera.pose()
        origin = np.asarray(pose[0], float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            continue
        limit = camera.recognition_range_m or tracker.max_recognition_distance_m
        if limit is None:
            limit = tracker.max_range_m
        if limit is None or not math.isfinite(float(limit)) or float(limit) <= 0:
            continue
        limit = float(limit)
        first = np.maximum(0, np.floor((origin[:2]-limit-low)/PATCH_SIZE_M).astype(int))
        last = np.minimum(counts-1, np.floor((origin[:2]+limit-low)/PATCH_SIZE_M).astype(int))
        candidates = []
        for ix in range(int(first[0]), int(last[0])+1):
            for iy in range(int(first[1]), int(last[1])+1):
                a = low + PATCH_SIZE_M*np.array([ix, iy])
                b = np.minimum(a+PATCH_SIZE_M, high)
                points = np.asarray([
                    [a[0]+u*(b[0]-a[0]), a[1]+v*(b[1]-a[1]), z]
                    for u in np.linspace(.1, .9, 5)
                    for v in np.linspace(.1, .9, 5)
                    if point_in_polygon((a[0]+u*(b[0]-a[0]), a[1]+v*(b[1]-a[1])), polygon)
                ], float)
                if len(points) < 3:
                    continue
                distance = float(np.linalg.norm(points.mean(0)-origin))
                if distance > limit:
                    continue
                needed = max(3, int(tracker.min_visible_points),
                             math.ceil(tracker.min_visible_fraction*len(points)))
                if np.count_nonzero(camera.in_frustum(points, pose, tracker.max_range_m)) < needed:
                    continue
                candidates.append((distance, ix, iy, points))
        candidates.sort(key=lambda item: item[:3])
        for _, _, _, points in candidates[:MAX_PATCHES_PER_CAMERA]:
            yield points, {camera.name}


def camera_sees_surface(service, geometry, cameras):
    """Apply existing positive support-ray, range and pixel guards to candidates."""
    from ..vla.visible_receptacles import camera_sees_support
    tracker = getattr(service.world, "perception", None)
    if tracker is None or not cameras:
        return False
    if geometry.get("floor_patch_discovery") is True:
        point_sets = floor_point_sets(geometry, tracker, set(cameras))
    else:
        point_sets = ((service._surface_points(geometry), set(cameras)),)
    return any(len(points) >= 3 and camera_sees_support(
        tracker, geometry["paths"][0], points, valid)
        for points, valid in point_sets)
