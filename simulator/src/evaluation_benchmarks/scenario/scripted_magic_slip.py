"""Bounded, measured floor endpoints for authored all-Magic slip events.

This is environment event setup, not a policy placement affordance. It retains
native release listeners and requires ordinary floor monitoring after release.
"""
from __future__ import annotations

import math
import numpy as np


def floor_endpoint(world, object_id, room_m=0.0):
    """Find one supported patch outside the base; at most 8 x 5 native rays.

    No physics, renderer, goal predicates, or episode scoring are consulted.
    The original native magic_place performs levelling, landing correction and
    zero-velocity release. If no patch is measured, retain the normal slip.
    """
    from ..manipulation.operable_area import robot_arm_base
    ctx = world.ctx
    grasp = ctx.grasp
    placement = world.explicit_placement
    low, high = placement._bounds(object_id)
    low, high = np.asarray(low, float), np.asarray(high, float)
    if low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all():
        return None
    base, yaw = world.robot_pose()
    base = np.asarray(base, float)
    _, floor_z = robot_arm_base(ctx.robot)
    if not np.isfinite([*base, yaw, floor_z]).all():
        return None
    half = (high[:2] - low[:2]) / 2
    # Rfranka's base half diagonal is < .40m. Extra room is authored clearance
    # from the object's footprint, not an arbitrary displacement of the robot.
    radius = max(.60, .42 + float(np.linalg.norm(half)) + max(0., float(room_m)))
    ignored = tuple(world.ignore_prefixes()) + placement._paths(object_id)
    z_start = max(float(high[2]) + .10, float(floor_z) + 1.0)
    query_count = 0
    # Prefer either side (clear of the front-mounted arm), then diagonals/back.
    for degrees in (90, -90, 135, -135, 180, 45, -45, 0):
        angle = float(yaw) + math.radians(degrees)
        xy = base[:2] + radius * np.array([math.cos(angle), math.sin(angle)])
        points = [xy, *placement._footprint(object_id, xy)]
        heights, paths = [], []
        for point in points:
            query_count += 1
            hit = world.raycaster.cast(
                np.array([point[0], point[1], z_start]), np.array([0., 0., -1.]),
                z_start - float(floor_z) + .10, ignored)
            if hit is None or abs(float(hit.position[2]) - float(floor_z)) > .06:
                break
            heights.append(float(hit.position[2]))
            paths.append(str(getattr(hit, 'path', '') or getattr(hit, 'collision', '') or
                             getattr(hit, 'rigid_body', '')))
        if len(heights) != 5 or max(heights) - min(heights) > .03:
            continue
        pose = placement._origin_for_bottom(object_id, xy, max(heights))
        reach = grasp.set_down_reach(object_id, pose)
        if not reach.ok:
            continue
        return {'position': [float(x) for x in pose], 'support_z': max(heights),
                'support_paths': paths, 'query_count': query_count,
                'candidate_count': 1 + (90, -90, 135, -135, 180, 45, -45, 0).index(degrees),
                'operable_area': reach.record()}
    return None


def release_on_floor(world, object_id, trigger, room_m=0.0):
    from ..manipulation.events import SLIP_TAG
    from ..manipulation.all_magic import _reported
    endpoint = floor_endpoint(world, object_id, room_m)
    if endpoint is None:
        return None
    result = world.ctx.grasp.magic_place(position=endpoint['position'], tag=SLIP_TAG,
                                        trigger=trigger, scripted_floor_endpoint=endpoint)
    return _reported(result), endpoint
