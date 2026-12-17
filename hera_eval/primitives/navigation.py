"""Base navigation for the planning interface: plan on a live occupancy map, then follow the path.

`PlannerNavigator.go_to` builds an occupancy map of the scene as it is now (open doors and moved
objects included) and finds the shortest collision-free path with A*. With `HERA_BASE_MOTION=path`
(what `environment_settings()` sets) the base is then moved along that path kinematically, a few
centimetres per control step, so it passes through every room and across every line on the way
and takes the time the distance takes, but is neither pushed nor stopped by contact. Without the
setting the path is followed with the environment's own base controller (`HeraEnv.navigate`).

The goal is a base pose from which the target can be worked on: for an entity, the nearest free
standing spot in a ring around it, facing it; for a room, the nearest free spot inside the room.
An evaluator replaying a scripted reference may supply the reference's own working pose instead
(`pose_hint`); an agent never does.
"""
from __future__ import annotations

import math
import os
from collections import deque
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

STEP_M = 1.9                 # stay inside the controller's 2 m bound
ARRIVE_M = 0.06
CLOSE_ENOUGH_M = 0.10       # the base controller creeps and can report a stall a few cm short
ARRIVE_RAD = math.radians(4.0)
TURN_CLOSE_RAD = math.radians(8.0)
MAX_CALLS = 400
RESOLUTION_M = 0.05
ROBOT_RADIUS_M = 0.275       # with the map's half-cell margin this is 0.30 m: the chassis' swept radius is
                             # 0.277 m and the folded arm reaches about 0.30 m. More would close 0.7 m doorways.
FLOOR_TOLERANCE_M = 0.06     # a rug or a raised threshold this far from floor level still counts as floor ...
GROUND_CLEARANCE_M = 0.06    # ... and nothing lower than this above the floor blocks the base
BODY_HEIGHT_M = 1.40         # the arm's travel posture reaches 1.42 m at the chassis centre
STAND_RING_M = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)   # distances from an entity at which to try standing
STAND_ANGLES = 36
NEAREST_STAND_M = 1.6        # with no spot in the rings, the closest free spot within this distance
START_SNAP_M = 1.5           # the robot may stand where the map is occupied (a spawn between furniture): a path
                             # starts from the nearest free cell within this distance
HINT_SNAP_M = 0.5            # a reference pose that is not free on the map snaps to a free cell this near
# Closing in. The map treats the robot as a disc, which keeps it further from furniture than its
# body requires when it faces the furniture squarely, and go_to stops at a distance that leaves
# room for doors to swing. When a skill then finds its target just out of reach, the base creeps
# straight towards it for as long as its real, oriented body stays clear (`closer`).
APPROACH_STEP_M = 0.04
APPROACH_MAX_M = 0.45
APPROACH_STOP_M = 0.30       # never closer than this to the target point itself
STOPPED_FOR_REQUEST = "stopped_for_request"
SPEED_M_S = 1.0              # base motion along a planned path (a brisk walking pace)
TURN_RAD_S = 1.5
FACE_TRAVEL_MIN_M = 0.4      # a leg at least this long is travelled facing forwards
PLAN_RADII_M = (ROBOT_RADIUS_M, 0.20, 0.12)   # the disc planned for; narrower ones only when the full one finds no way
FRONTIER_MIN_M = 0.25
# Body boxes in the base frame, from per-link extents measured in the simulator with the arm in
# its travel posture: (centre forward, centre left, centre z, half length, half width, half height).
BODY_BOXES = ((0.0, 0.0, 0.19, 0.285, 0.255, 0.15),        # chassis, 0.04..0.34 m, with 1.5 cm margin
              (0.0, 0.025, 0.89, 0.26, 0.32, 0.54))        # mast, folded arm and head, 0.35..1.43 m
BACK_OUT_PROBE_M = 0.45      # how far ahead counts as "standing against something"
BACK_OUT_M = 0.35
ROBOT_ROOT = "/World/env_0/robots"

Pose = Tuple[float, float, Optional[float]]     # x, y, yaw (None: keep the arrival heading)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _maps() -> Any:
    from evaluation_benchmarks.runtime_api import maps

    return maps()


def place_base(env: Any, x: float, y: float, yaw: float, held: Optional[str] = None) -> Tuple[float, float]:
    """Put the robot's base at a world pose, taking a held object along rigidly. `go_to` calls it
    once per control step along a planned path. Returns the position and heading errors measured afterwards (m, rad).

    The base is three joints (x, y, heading) from a fixed spawn frame, which is recovered from
    the measured pose and the joint values."""
    import numpy as np
    from evaluation_benchmarks.isaac_runtime.articulation import ArticulationAction

    def heading(q: Any) -> float:
        w, qx, qy, qz = (float(v) for v in q)
        return math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    def wrap(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    ctx = env.ctx
    robot, art, joints = ctx.robot, ctx.robot.articulation, ctx.robot._base_indices
    jx, jy, jyaw = (float(v) for v in art.get_joint_positions(joints))
    position, orientation = robot.get_pose()
    bx, by, byaw = float(position[0]), float(position[1]), heading(orientation)
    spawn_yaw = byaw - jyaw
    c, s = math.cos(spawn_yaw), math.sin(spawn_yaw)
    spawn_x, spawn_y = bx - (c * jx - s * jy), by - (s * jx + c * jy)
    dx, dy, turn = x - spawn_x, y - spawn_y, wrap(yaw - byaw)
    carried = []
    for object_id in _load_ids(env, held):
        obj = ctx.registry.get(object_id)
        handle = ctx.handles.get(obj.anchor_path()) if obj is not None else None
        if handle is None:
            continue
        # Move attached contents in the same step as their support. Otherwise
        # their joints stretch during each base move and can throw cargo off.
        carried.append(handle)
    poses = []
    for handle in carried:
        p, q = (np.asarray(v, dtype=float) for v in handle.get_world_pose())
        ct, st = math.cos(turn), math.sin(turn)
        rx, ry = p[0] - bx, p[1] - by
        p = np.array([x + ct * rx - st * ry, y + st * rx + ct * ry, p[2]])
        hw, hz = math.cos(turn / 2.0), math.sin(turn / 2.0)        # a turn about the vertical, applied first
        q = np.array([hw * q[0] - hz * q[3], hw * q[1] - hz * q[2], hw * q[2] + hz * q[1], hw * q[3] + hz * q[0]])
        poses.append((handle, p, q))
    art.set_joint_positions(np.array([c * dx + s * dy, -s * dx + c * dy, jyaw + turn]), joints)
    art.set_joint_velocities(np.zeros(len(joints)), joints)
    art.apply_action(ArticulationAction(joint_velocities=np.zeros(len(joints)), joint_indices=joints))
    for handle, p, q in poses:
        handle.set_world_pose(p, q)
        if hasattr(handle, "set_linear_velocity"):
            # The runtime facade doesn't expose this rigid-body reset helper.
            from evaluation_benchmarks.manipulation.grasp import zero_velocities
            zero_velocities(handle)
    control = getattr(ctx, "control", None)
    if control is not None and hasattr(control, "resync"):
        control.resync()
    position, orientation = robot.get_pose()
    return math.hypot(float(position[0]) - x, float(position[1]) - y), abs(wrap(heading(orientation) - yaw))


def _glide(env: Any, x: float, y: float, theta: float, should_stop: Optional[Callable[[], bool]] = None) -> str:
    """One relative goal, moved kinematically: each control step the base is put a little further
    along the straight line (and turn) to the goal, at `SPEED_M_S` and `TURN_RAD_S`. The path was
    planned free of obstacles; contact forces neither move nor stop the base."""
    bx, by, byaw = env._base_pose()
    c, s = math.cos(byaw), math.sin(byaw)
    dx, dy = c * x - s * y, s * x + c * y
    period = 1.0 / float(env.config.control_hz)
    steps = max(1, int(math.ceil(max(math.hypot(x, y) / SPEED_M_S, abs(theta) / TURN_RAD_S) / period)))
    for i in range(1, steps + 1):
        if env.episode_over is not None:
            return "episode_over"
        if should_stop is not None and should_stop():
            return STOPPED_FOR_REQUEST
        f = i / steps
        held = getattr(getattr(env.ctx, "grasp", None), "held_object_id", None)
        place_base(env, bx + f * dx, by + f * dy, byaw + f * theta, held=held)
        env.step({"base": [0.0, 0.0, 0.0]}, capture="state")
    return "reached"


def _navigate(env: Any, x: float, y: float, theta: float, should_stop: Optional[Callable[[], bool]] = None) -> str:
    """One relative goal. With `HERA_BASE_MOTION=path` (the planning interface's setting) the base
    is moved along it kinematically (`_glide`); otherwise the simulator's base controller drives
    it, continued until the controller stops. Returns the final status.
    `should_stop` is polled between control segments; when it says so, the drive is cancelled."""
    if os.environ.get("HERA_BASE_MOTION") == "path":
        return _glide(env, x, y, theta, should_stop)
    if should_stop is not None and should_stop():
        return STOPPED_FOR_REQUEST
    reply = env.navigate(x=x, y=y, theta=theta)
    calls = 1
    while reply["navigation"]["status"] == "running" and calls < MAX_CALLS and env.episode_over is None:
        if should_stop is not None and should_stop():
            env.cancel_navigation(reply["navigation"]["id"])
            return STOPPED_FOR_REQUEST
        reply = env.navigate(navigation_id=reply["navigation"]["id"])
        calls += 1
    return str(reply["navigation"]["status"])


def surroundings(env: Any, margin: float = 0.12) -> str:
    """Evaluator-side diagnosis after a stall: colliders within `margin` of the chassis envelope,
    split into those the map covers (up to body height) and those above it (arm and load height)."""
    try:
        import carb
        import omni.physx

        _field = _maps()._field
        query = omni.physx.get_physx_scene_query_interface()
        x, y, _yaw = env._base_pose()
        half, parts = ROBOT_RADIUS_M + margin, []
        for label, low, high in (("at body height", 0.03, BODY_HEIGHT_M), ("above body height", BODY_HEIGHT_M, 1.9)):
            seen: List[str] = []

            def hit(h: Any, seen: List[str] = seen) -> bool:
                path = str(_field(h, "collision") or _field(h, "rigid_body") or _field(h, "rigidBody") or "")
                name = "/".join(path.split("/")[-3:])
                if path and not path.startswith(ROBOT_ROOT) and name not in seen:
                    seen.append(name)
                return True

            query.overlap_box(carb.Float3(half, half, (high - low) / 2), carb.Float3(x, y, (low + high) / 2),
                              carb.Float4(0.0, 0.0, 0.0, 1.0), hit, False)
            parts.append(f"{label}: {', '.join(seen[:6]) or 'nothing'}")
        try:                                         # the robot's real extent, arm and load included
            from pxr import Usd, UsdGeom
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)
            box = cache.ComputeWorldBound(env.ctx.stage.GetPrimAtPath(ROBOT_ROOT)).ComputeAlignedRange()
            low, high = box.GetMin(), box.GetMax()
            parts.append(f"robot spans x {low[0] - x:+.2f}..{high[0] - x:+.2f}, y {low[1] - y:+.2f}..{high[1] - y:+.2f}, "
                         f"top {high[2]:.2f} (yaw {math.degrees(_yaw):.0f})")
        except Exception as error:
            parts.append(f"robot extent unavailable ({type(error).__name__})")
        return "; ".join(parts)
    except Exception as error:                       # diagnosis must never break a run
        return f"surroundings unavailable ({type(error).__name__})"


def floor_under(env: Any) -> str:
    """Evaluator-side diagnosis: every collider straight below the base, with its height."""
    try:
        import carb
        import omni.physx

        _field = _maps()._field
        x, y, _yaw = env._base_pose()
        hits: List[str] = []

        def hit(h: Any) -> bool:
            path = str(_field(h, "collision") or _field(h, "rigid_body") or _field(h, "rigidBody") or "")
            position, normal = _field(h, "position"), _field(h, "normal")
            if path and not path.startswith(ROBOT_ROOT):
                hits.append(f"{'/'.join(path.split('/')[-3:])} z={float(position[2]):+.3f} up={float(normal[2]):.2f}")
            return True

        omni.physx.get_physx_scene_query_interface().raycast_all(carb.Float3(x, y, 0.6), carb.Float3(0.0, 0.0, -1.0), 1.0, hit)
        return "; ".join(hits[:8]) or "nothing"
    except Exception as error:                       # diagnosis must never break a run
        return f"unavailable ({type(error).__name__})"


def back_out(env: Any, grid: Any) -> float:
    """How every drive starts, the planner's and a navigation model's alike. The base stands
    against something when the map is occupied `BACK_OUT_PROBE_M` straight ahead of it; if the map
    is free `BACK_OUT_M` straight behind it, it backs straight out by that much, keeping its
    heading. Returns the distance it backed (0.0 when it stayed)."""
    x, y, yaw = env._base_pose()
    ahead = (x + BACK_OUT_PROBE_M * math.cos(yaw), y + BACK_OUT_PROBE_M * math.sin(yaw))
    behind = (x - BACK_OUT_M * math.cos(yaw), y - BACK_OUT_M * math.sin(yaw))
    if grid.free(grid.cell(ahead)) or not grid.free(grid.cell(behind)):
        return 0.0
    _navigate(env, -BACK_OUT_M, 0.0, 0.0)
    nx, ny, _yaw = env._base_pose()
    return math.hypot(nx - x, ny - y)


def _turn_to(env: Any, yaw: float, should_stop: Optional[Callable[[], bool]] = None) -> Tuple[bool, str]:
    """Turn in place to a world heading. The controller wants 2 cm and 2 degrees at rest and
    reports a stall when a turn drifts the base past that, so the heading itself is checked."""
    status = "reached"
    for _ in range(2):
        turn = _wrap(yaw - env._base_pose()[2])
        if abs(turn) <= ARRIVE_RAD:
            return True, status
        status = _navigate(env, 0.0, 0.0, turn, should_stop)
        if status == STOPPED_FOR_REQUEST:
            return False, status
    left = _wrap(yaw - env._base_pose()[2])
    return abs(left) <= TURN_CLOSE_RAD, f"{status}, {math.degrees(left):+.0f} deg left"


def drive_route(env: Any, waypoints: Sequence[Sequence[float]], final_yaw: Optional[float],
                should_stop: Optional[Callable[[], bool]] = None) -> Tuple[bool, str]:
    """Drive through world `waypoints` ([x, y] metres), then turn to `final_yaw` (radians, world).
    Returns (ok, detail); `detail` is evaluator-side diagnosis, never shown to an agent."""
    facing = os.environ.get("HERA_BASE_MOTION") == "path"
    for index, goal in enumerate(waypoints):
        if facing:
            # Face the way it travels, as a driven robot does: the head camera then shows what is
            # ahead, and what happens on the way (someone walking into a room) is in view.
            x, y, _yaw = env._base_pose()
            dx, dy = float(goal[0]) - x, float(goal[1]) - y
            if math.hypot(dx, dy) >= FACE_TRAVEL_MIN_M:
                ok, how = _turn_to(env, math.atan2(dy, dx), should_stop)
                if how == STOPPED_FOR_REQUEST:
                    return False, how
        elif final_yaw is not None and len(waypoints) > 1 and index == len(waypoints) - 1:
            # Face the way it will work before the last stretch: turning beside furniture can
            # catch the folded arm, so the base turns in the open and then slides in.
            ok, how = _turn_to(env, final_yaw, should_stop)
            if how == STOPPED_FOR_REQUEST:
                return False, how
            if not ok:
                return False, f"turn before the approach: {how} [{surroundings(env)}]"
        for _ in range(MAX_CALLS):
            x, y, yaw = env._base_pose()
            dx, dy = float(goal[0]) - x, float(goal[1]) - y
            distance = math.hypot(dx, dy)
            if distance <= ARRIVE_M:
                break
            scale = min(1.0, STEP_M / distance)
            c, s = math.cos(yaw), math.sin(yaw)
            status = _navigate(env, scale * (c * dx + s * dy), scale * (-s * dx + c * dy), 0.0, should_stop)
            if status == STOPPED_FOR_REQUEST:
                return False, status
            if status == "interrupted":
                continue                 # the controller's own interruption (the load changed): aim again
            if status != "reached":
                x, y, _ = env._base_pose()
                left = math.hypot(float(goal[0]) - x, float(goal[1]) - y)
                if left <= CLOSE_ENOUGH_M:
                    break                # stopped a few centimetres short: that is arrival
                if left < distance - 0.05:
                    continue             # it moved: aim again from where it is
                return False, (f"{status} at ({x:.2f}, {y:.2f}) heading for ({goal[0]:.2f}, {goal[1]:.2f}) "
                               f"[{surroundings(env)}]")
        else:
            return False, "too many segments"
    if final_yaw is not None:
        ok, how = _turn_to(env, final_yaw, should_stop)
        if how == STOPPED_FOR_REQUEST:
            return False, how
        if not ok:
            return False, f"final turn: {how} [{surroundings(env)}]"
    return True, "arrived"


def shorten(grid: Any, path: Sequence[Sequence[float]]) -> List[List[float]]:
    """Drop intermediate points wherever the straight segment between two points is free."""
    points = [list(p[:2]) for p in path]
    out, i = [], 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and not grid.segment_free(points[i], points[j]):
            j -= 1
        out.append(points[j])
        i = j
    return out


def nearest_free(grid: Any, point: Sequence[float], max_m: float = 0.6,
                 accept: Optional[Callable[[float, float], bool]] = None) -> Optional[List[float]]:
    """The free cell centre closest to `point`, searched outwards on rings up to `max_m`."""
    best, best_d = None, float("inf")
    steps = int(max_m / grid.resolution) + 1
    cx, cy = grid.cell(point)
    for dy in range(-steps, steps + 1):
        for dx in range(-steps, steps + 1):
            cell = (cx + dx, cy + dy)
            if not grid.free(cell):
                continue
            wx, wy = grid.world(cell)[:2]
            d = math.hypot(wx - point[0], wy - point[1])
            if d <= max_m and d < best_d and (accept is None or accept(wx, wy)):
                best, best_d = [wx, wy], d
    return best


def _closest_reachable_spot(grid: Any, start: Sequence[float],
                            aim_xy: Sequence[float]) -> Optional[Tuple[float, float]]:
    """Find the free cell nearest the aim within the start cell's connected component."""
    cell = grid.cell(start)
    if not grid.free(cell):
        return None
    best = grid.world(cell)
    best_distance = math.dist(best, aim_xy)
    pending, seen = deque([cell]), {cell}
    while pending:
        cell = pending.popleft()
        point = grid.world(cell)
        distance = math.dist(point, aim_xy)
        if distance < best_distance:
            best, best_distance = point, distance
        for neighbour, _cost in grid.neighbours(cell):
            if neighbour not in seen:
                seen.add(neighbour)
                pending.append(neighbour)
    return best


def standing_pose(grid: Any, target_xy: Sequence[float], robot_xy: Sequence[float],
                  accept: Optional[Callable[[float, float], bool]] = None) -> Optional[Pose]:
    """A free spot in a ring around the target, the one closest to the robot, facing the target.
    `accept` narrows the spots (to the room the target is in: the nearest free spot to a thing by
    a wall can be on the other side of that wall)."""
    best, best_d = None, float("inf")
    for radius in STAND_RING_M:
        for k in range(STAND_ANGLES):
            a = 2 * math.pi * k / STAND_ANGLES
            x, y = target_xy[0] + radius * math.cos(a), target_xy[1] + radius * math.sin(a)
            if not grid.free(grid.cell((x, y))) or (accept is not None and not accept(x, y)):
                continue
            d = math.hypot(x - robot_xy[0], y - robot_xy[1])
            if d < best_d:
                best, best_d = (x, y, math.atan2(target_xy[1] - y, target_xy[0] - x)), d
        if best is not None:
            return best                      # prefer the nearest ring that has any free spot
    # Nothing within working distance is free: get as close as the map allows, facing the target.
    spot = nearest_free(grid, target_xy, max_m=NEAREST_STAND_M, accept=accept)
    if spot is None:
        return None
    return spot[0], spot[1], math.atan2(target_xy[1] - spot[1], target_xy[0] - spot[0])


def live_body_clear(env: Any, x: float, y: float, yaw: float, exclude: Sequence[str] = ()) -> bool:
    """Whether the robot's real body, at this base pose, overlaps nothing."""
    return not live_body_blockers(env, x, y, yaw, exclude, first=True)


def live_body_blockers(env: Any, x: float, y: float, yaw: float, exclude: Sequence[str] = (),
                       first: bool = False) -> List[str]:
    """What the robot's real body overlaps at this base pose (only the first box that overlaps
    anything, with `first`). Native overlap queries with the measured body boxes turned to `yaw`;
    the robot itself and `exclude` are ignored."""
    import carb
    import omni.physx

    _field = _maps()._field
    query = omni.physx.get_physx_scene_query_interface()
    skip = [ROBOT_ROOT, *[p for p in exclude if p]]
    c, s = math.cos(yaw), math.sin(yaw)
    blockers: List[str] = []
    for forward, left, z, half_x, half_y, half_z in BODY_BOXES:
        def hit(h: Any) -> bool:
            path = str(_field(h, "collision") or _field(h, "rigid_body") or _field(h, "rigidBody") or "")
            if path and not any(path == p or path.startswith(p + "/") for p in skip):
                blockers.append(path)
            return True

        query.overlap_box(carb.Float3(half_x, half_y, half_z),
                          carb.Float3(x + c * forward - s * left, y + s * forward + c * left, z),
                          carb.Float4(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), hit, False)
        if blockers and first:
            break
    return sorted(set(blockers))


def approach(env: Any, toward: Sequence[float], stop_m: float, body_clear: Callable[[float, float, float], bool],
             should_stop: Optional[Callable[[], bool]] = None, limit: float = APPROACH_MAX_M) -> Tuple[float, str]:
    """Creep straight towards `toward` while the body stays clear. Returns the distance covered
    and why it stopped (evaluator-side diagnosis)."""
    covered, why = 0.0, "went the full approach distance"
    while covered < limit - 1e-9:
        x, y, yaw = env._base_pose()
        dx, dy = float(toward[0]) - x, float(toward[1]) - y
        left = math.hypot(dx, dy)
        step = min(APPROACH_STEP_M, left - stop_m, limit - covered)
        if step < 0.01:
            why = f"{left:.2f} m from its aim"
            break
        ux, uy = dx / left, dy / left
        if not body_clear(x + step * ux, y + step * uy, yaw):
            why = f"body would touch, {left:.2f} m from its aim"
            break
        c, s = math.cos(yaw), math.sin(yaw)
        status = _navigate(env, step * (c * ux + s * uy), step * (-s * ux + c * uy), 0.0, should_stop)
        nx, ny, _ = env._base_pose()
        moved = math.hypot(nx - x, ny - y)
        covered += moved
        if status == STOPPED_FOR_REQUEST or moved < 0.01:
            why = "stopped for a request" if status == STOPPED_FOR_REQUEST else "the base did not move"
            break
    return covered, why


def _load_ids(env: Any, held: Optional[str]) -> List[str]:
    if held is None:
        return []
    grasp = getattr(env.ctx, "grasp", None)
    carried = getattr(getattr(grasp, "workspace_access", None), "carried_ids", None)
    try:
        ids = list(carried(held)) if callable(carried) else []
    except Exception:
        ids = []
    return list(dict.fromkeys([held, *ids]))


def carried_paths(env: Any) -> List[str]:
    """Scene paths of everything the robot is carrying: the held object, with every collider it
    has, and whatever lies in it when it is a container. A map that kept any of them would wall
    the robot in with its own load."""
    grasp = getattr(env.ctx, "grasp", None)
    held = getattr(grasp, "held_object_id", None)
    if held is None:
        path = getattr(grasp, "held_object_path", None)
        return [path] if path else []
    paths: List[str] = [getattr(grasp, "held_object_path", None)]
    for object_id in _load_ids(env, held):
        obj = env.ctx.registry.get(object_id)
        if obj is None:
            continue
        paths += [getattr(obj, "body_path", None), getattr(obj, "placement_path", None)]
        anchor = getattr(obj, "anchor_path", None)
        paths.append(anchor() if callable(anchor) else None)
    return [path for path in dict.fromkeys(paths) if path]


def floor_support_cells(faces: Sequence[Any], bounds: Sequence[float], resolution: float,
                        tolerance: float = FLOOR_TOLERANCE_M) -> set:
    """Rasterize horizontal floor faces near zero without filling holes between faces."""
    import numpy as np

    x0, y0, x1, y1 = bounds
    width, height = math.ceil((x1 - x0) / resolution), math.ceil((y1 - y0) / resolution)
    cells = set()
    for face in faces:
        face = np.asarray(face, dtype=float)
        if len(face) < 3 or not np.isfinite(face).all() or np.max(np.abs(face[:, 2])) > tolerance:
            continue
        low, high = face.min(axis=0), face.max(axis=0)
        # A slab's vertical sides are not walkable surfaces.
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        if abs(normal[2]) < .9 * float(np.linalg.norm(normal)) or abs(normal[2]) < 1e-12:
            continue
        ix = np.arange(max(0, math.floor((low[0] - x0) / resolution)),
                       min(width, math.ceil((high[0] - x0) / resolution)))
        iy = np.arange(max(0, math.floor((low[1] - y0) / resolution)),
                       min(height, math.ceil((high[1] - y0) / resolution)))
        xx, yy = np.meshgrid(x0 + (ix + .5) * resolution, y0 + (iy + .5) * resolution)
        inside = np.zeros(xx.shape, dtype=bool)
        previous = face[-1]
        for vertex in face:
            if vertex[1] != previous[1]:
                inside ^= ((vertex[1] > yy) != (previous[1] > yy)) & (
                    xx < (previous[0] - vertex[0]) * (yy - vertex[1]) / (previous[1] - vertex[1]) + vertex[0])
            previous = vertex
        rows, columns = np.nonzero(inside)
        cells.update(zip(ix[columns].tolist(), iy[rows].tolist()))
    return cells


def scene_floor_support(env: Any, bounds: Sequence[float]) -> set:
    """The scene's floor meshes also support the fixed-height base when they lack colliders."""
    import numpy as np
    from pxr import Usd, UsdGeom

    stage = env.ctx.stage
    root = stage.GetPrimAtPath("/World/env_0/scene/Meshes/floor")
    if not root:
        return set()
    cache, faces = UsdGeom.XformCache(Usd.TimeCode.Default()), []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        if not len(points):
            continue
        world = (np.c_[points, np.ones(len(points))] @ np.asarray(cache.GetLocalToWorldTransform(prim)))[:, :3]
        indices, offset = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int), 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            faces.append(world[indices[offset:offset + count]])
            offset += count
    return floor_support_cells(faces, bounds, RESOLUTION_M)


def live_grid(env: Any, bounds: Sequence[float], exclude: Sequence[str] = (), radius: float = ROBOT_RADIUS_M) -> Any:
    """Occupancy map of the scene as it is now, from native collision queries."""
    import carb
    import omni.physx

    from_physx = _maps().from_physx
    floors = scene_floor_support(env, bounds)
    support = lambda x, y: (math.floor((x - bounds[0]) / RESOLUTION_M),
                            math.floor((y - bounds[1]) / RESOLUTION_M)) in floors
    return from_physx(omni.physx.get_physx_scene_query_interface(), bounds, RESOLUTION_M, radius,
                      floor_z=0.0, body_height=BODY_HEIGHT_M, exclude_paths=[ROBOT_ROOT, *exclude],
                      support_tolerance=FLOOR_TOLERANCE_M, ground_clearance=GROUND_CLEARANCE_M,
                      support_fallback=support,
                      vector=lambda v: carb.Float3(*v), quaternion=lambda q: carb.Float4(*q))


class PlannerNavigator:
    # How far a skill may drive the base to the stance it works from (`PlanningSession._stand_at`).
    # None: as far as it takes; the planner is the navigation, so the skill's drive is part of it.
    skills_drive_m: Optional[float] = None

    def __init__(self, episode: Mapping[str, Any], *, grid_factory: Callable[..., Any] = live_grid,
                 body_clear: Optional[Callable[..., bool]] = None, mask_obstacles: Optional[bool] = None) -> None:
        self.episode = episode
        self.grid_factory = grid_factory
        if mask_obstacles is None:
            mask_obstacles = os.environ.get("HERA_NAV_MASK_OBSTACLES", "1").lower() not in ("0", "false", "no")
        self.mask_obstacles = bool(mask_obstacles)
        # The final approach needs the simulator's collision queries; without them it is skipped.
        self.body_clear = body_clear if body_clear is not None else (live_body_clear if grid_factory is live_grid else None)
        self.pose_hint: Optional[Mapping[str, Any]] = None   # evaluator only: a reference working pose
        self.should_stop: Optional[Callable[[], bool]] = None  # set by a steer-delivery session
        self.last_detail = ""                                 # evaluator-side diagnosis of the last go_to
        rooms = ((episode.get("zones") or {}).get("rooms") or {})
        xs = [p[0] for z in rooms.values() for p in z["polygon"]]
        ys = [p[1] for z in rooms.values() for p in z["polygon"]]
        self.bounds = (min(xs) - 0.3, min(ys) - 0.3, max(xs) + 0.3, max(ys) + 0.3) if xs else None

    # -- where things are (evaluator side) ------------------------------------------------
    def _entity_xy(self, env: Any, internal: str) -> Optional[List[float]]:
        """The point of the entity nearest the robot: for a long counter that is its near edge,
        not its centre, so the robot ends up within reach of where it will work."""
        x, y, _yaw = env._base_pose()
        if internal.startswith("point:"):           # a spot a skill wants to stand by: "point:x,y"
            return [float(v) for v in internal.split(":", 1)[1].split(",")]
        if internal.startswith("seat:"):
            seat = (self.episode.get("seats") or {}).get(internal.split(":", 1)[1]) or {}
            return [float(v) for v in seat["xy"][:2]] if seat.get("xy") else None
        try:
            low, high = env.ctx.registry.bbox(internal)
            return [min(max(x, float(low[0])), float(high[0])), min(max(y, float(low[1])), float(high[1]))]
        except Exception:
            pass
        if internal.startswith("static:"):          # a fixed part of the scene: bounds from the placement geometry
            try:
                from hera_eval.reference.conversion import placement_service
                region = placement_service(env)._static_interiors()[internal][0]
                low, high = region["world_low"], region["world_high"]
                return [min(max(x, float(low[0])), float(high[0])), min(max(y, float(low[1])), float(high[1]))]
            except Exception:
                return None
        surfaces = self.episode.get("surfaces") or {}
        key = internal.split(":", 1)[1] if internal.startswith("surface:") else None
        for name, surface in surfaces.items():
            if name == key or surface.get("object") == internal:
                poly = surface.get("polygon") or []
                if poly:
                    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                    return [min(max(x, min(xs)), max(xs)), min(max(y, min(ys)), max(ys))]
        placement = (self.episode.get("placements") or {}).get(internal) or {}
        return list(placement["xyz"][:2]) if placement.get("xyz") else None

    def _same_room(self, xy: Sequence[float]) -> Optional[Callable[[float, float], bool]]:
        """Whether a spot is in the room `xy` is in; None when `xy` is in no room (a doorway)."""
        from hera_eval.interface.session import _inside
        for zone in ((self.episode.get("zones") or {}).get("rooms") or {}).values():
            if _inside(zone["polygon"], xy[0], xy[1]):
                return lambda x, y, polygon=zone["polygon"]: _inside(polygon, x, y)
        return None

    def _room_goals(self, grid: Any, room_key: str, robot_xy: Sequence[float]) -> List[Pose]:
        """Free spots inside a room to try in turn: the one nearest its middle, then the one nearest
        the robot, then one between. A room is reached when the robot stands anywhere inside it."""
        from hera_eval.interface.session import _inside
        polygon = self.episode["zones"]["rooms"][room_key]["polygon"]
        xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
        centre = (sum(xs) / len(xs), sum(ys) / len(ys))
        stride = 4 * grid.resolution
        spots = []
        y = min(ys) + stride / 2
        while y < max(ys):
            x = min(xs) + stride / 2
            while x < max(xs):
                if _inside(polygon, x, y) and grid.free(grid.cell((x, y))):
                    spots.append(tuple(grid.world(grid.cell((x, y)))[:2]))
                x += stride
            y += stride
        if not spots:
            return []
        by_centre = sorted(spots, key=lambda s: math.hypot(s[0] - centre[0], s[1] - centre[1]))
        by_robot = sorted(spots, key=lambda s: math.hypot(s[0] - robot_xy[0], s[1] - robot_xy[1]))
        picks = [by_centre[0], by_robot[0], by_centre[len(by_centre) // 2]]
        return [(s[0], s[1], None) for s in dict.fromkeys(picks)]

    def closer(self, env: Any, entity: str, distance: float) -> bool:
        """Creep up to `distance` towards an entity while the body stays clear. True if it moved."""
        aim = self._entity_xy(env, entity)
        if aim is None or self.body_clear is None:
            return False
        skip = carried_paths(env)
        crept, why = approach(env, aim, APPROACH_STOP_M, lambda bx, by, byaw: self.body_clear(env, bx, by, byaw, skip),
                              self.should_stop, limit=distance)
        self.last_detail = f"closed in {crept:.2f} m ({why})"
        return crept >= 0.01

    def farther(self, env: Any, entity: str, distance: float) -> bool:
        """Back away from the fixed body, escaping an already touching door while checking other obstacles."""
        aim = self._entity_xy(env, entity)
        if aim is None or self.body_clear is None:
            return False
        appliance = getattr(getattr(env.ctx, "appliances", None), "get", lambda _key: None)(entity)
        try:
            if appliance is not None:
                from evaluation_benchmarks.manipulation.semantics import world_bbox
                low, high = world_bbox(env.ctx.stage.GetPrimAtPath(appliance.body0_path))
            else:
                low, high = env.ctx.registry.bbox(entity)
            # The nearest point of an open appliance's box can be the base itself.
            aim = [(float(low[i]) + float(high[i])) / 2 for i in (0, 1)]
        except Exception:
            try:
                low, high = env.ctx.registry.bbox(entity)
                aim = [(float(low[i]) + float(high[i])) / 2 for i in (0, 1)]
            except Exception:
                pass
        x, y, yaw = env._base_pose()
        gap = math.hypot(x - aim[0], y - aim[1])
        if gap < 1e-6:
            self.last_detail = "cannot back away from the target centre"
            return False
        away = (x + (x - aim[0]) / gap * distance, y + (y - aim[1]) / gap * distance)
        skip = carried_paths(env)
        moving = getattr(appliance, "body1_path", None)
        # A door stalled against the base must be allowed to lose that contact as the base
        # leaves its swing. Only that already touching leaf is ignored, never other obstacles.
        if moving and not self.body_clear(env, x, y, yaw, skip) and self.body_clear(env, x, y, yaw, [*skip, moving]):
            skip.append(moving)
        crept, why = approach(env, away, 0.0, lambda bx, by, byaw: self.body_clear(env, bx, by, byaw, skip),
                              self.should_stop, limit=distance)
        self.last_detail = f"backed off {crept:.2f} m ({why})"
        return crept >= 0.01

    # -- the skill ------------------------------------------------------------------------
    def route(self, env: Any, *, entity: Optional[str] = None, room: Optional[str] = None) -> Optional[List[List[float]]]:
        """The way this planner would drive to the target from where the robot stands, as map points
        starting at the robot; None when it finds none. Nothing moves. It is the reference path of
        a navigation model's leg (shortest length for SPL, the path nDTW compares with)."""
        if self.bounds is None:
            return None
        held = carried_paths(env)
        x, y, _yaw = env._base_pose()
        for radius in (PLAN_RADII_M if self.grid_factory is live_grid else (None,)):
            grid = self.grid_factory(env, self.bounds, list(held)) if radius is None else \
                self.grid_factory(env, self.bounds, list(held), radius)
            if room is not None:
                goals = self._room_goals(grid, room, (x, y))
            else:
                target = self._entity_xy(env, entity) if entity else None
                if target is None:
                    return None
                same_room = self._same_room(target)
                goal = standing_pose(grid, target, (x, y), same_room)
                if goal is None and same_room is not None:
                    goal = standing_pose(grid, target, (x, y))
                goals = [goal] if goal is not None else []
            start = nearest_free(grid, (x, y), START_SNAP_M)
            if start is None:
                continue
            for goal in goals:
                try:
                    path = grid.shortest_path(start, goal[:2])["path"]
                except ValueError:
                    continue
                return [[float(x), float(y)], *([float(q[0]), float(q[1])] for q in shorten(grid, [start, *path]))]
        return None

    def go_to(self, env: Any, *, entity: Optional[str], room: Optional[str]) -> Tuple[bool, Optional[str]]:
        hint, self.pose_hint = self.pose_hint, None
        if self.bounds is None:
            self.last_detail = "the episode defines no rooms"
            return False, "path_blocked"
        held = carried_paths(env)
        # The map treats the robot as a disc. Where the full disc finds no standing spot or no way
        # through (a narrow doorway, a spot between furniture), plan again with a narrower one.
        radii = PLAN_RADII_M if self.grid_factory is live_grid else (None,)
        notes: List[str] = []
        frontier_grids = []
        found_route = False
        # A replay's reference pose (`hint`) is tried on every map before the planner's own
        # standing spot: the reference chose it so that what comes next works from there.
        attempts = [(hint, None, None)] if hint is not None else []
        attempts.append((None, entity, room))
        for aim, to_entity, to_room in attempts:
            if aim is None and to_entity is None and to_room is None:
                continue
            for radius in radii:
                exclude = list(held)
                grid = self.grid_factory(env, self.bounds, exclude) if radius is None else \
                    self.grid_factory(env, self.bounds, exclude, radius)
                ok, reason, stopped = self._go(env, grid, aim, held, to_entity, to_room)
                label = ("reference pose, " if aim is not None else "") + ("" if radius in (None, ROBOT_RADIUS_M) else f"disc {radius:.2f} m, ")
                notes.append(f"{label}{self.last_detail}".strip())
                self.last_detail = "; ".join(notes)
                if ok or stopped:
                    return ok, reason
                if self.mask_obstacles and aim is None:
                    frontier_grids.append(grid)
                    found_route |= reason == "action_failed"
        if not self.mask_obstacles:
            return False, "path_blocked"
        if not found_route:
            self._approach_frontier(env, frontier_grids, entity, room)
        return False, "action_failed"

    def _approach_frontier(self, env: Any, grids: Sequence[Any], entity: Optional[str], room: Optional[str]) -> None:
        if room is not None:
            polygon = self.episode["zones"]["rooms"][room]["polygon"]
            edges = [(a, b, a[0] * b[1] - b[0] * a[1]) for a, b in zip(polygon, polygon[1:] + polygon[:1])]
            twice_area = sum(cross for _, _, cross in edges)
            aim_xy = [sum((a[i] + b[i]) * cross for a, b, cross in edges) / (3 * twice_area) for i in (0, 1)] \
                if twice_area else [sum(p[i] for p in polygon) / len(polygon) for i in (0, 1)]
        else:
            aim_xy = self._entity_xy(env, entity) if entity else None
        if aim_xy is None:
            return
        if env.episode_over is not None or (self.should_stop is not None and self.should_stop()):
            self.last_detail += f"; frontier approach: {STOPPED_FOR_REQUEST}"
            return
        start = env._base_pose()[:2]
        # Prefer the full footprint. Try a narrower grid only when it is needed to start.
        grid = next((grid for grid in grids if grid.free(grid.cell(start))), None)
        if grid is None:
            return
        spot = _closest_reachable_spot(grid, start, aim_xy)
        if spot is None or math.dist(start, spot) < FRONTIER_MIN_M or math.dist(spot, aim_xy) >= math.dist(start, aim_xy):
            return
        try:
            path = grid.shortest_path(start, spot)["path"]
        except ValueError:
            return
        yaw = math.atan2(aim_xy[1] - spot[1], aim_xy[0] - spot[0])
        ok, detail = drive_route(env, shorten(grid, path), yaw, self.should_stop)
        if ok:
            self.last_detail += "; drove to the closest reachable frontier and faced the target"
        else:
            self.last_detail += f"; frontier approach: {detail}"

    def _go(self, env: Any, grid: Any, hint: Optional[Mapping[str, Any]], held: Sequence[str],
            entity: Optional[str], room: Optional[str]) -> Tuple[bool, Optional[str], bool]:
        """One planning attempt on one map. Returns (ok, reason, stopped for a request)."""
        back_out(env, grid)                           # standing against something: back straight out first
        x, y, yaw = env._base_pose()
        goals: List[Pose] = []
        toward: List[List[Tuple[Sequence[float], float]]] = []   # per goal: where to creep to in turn, and how near
        entity_xy = self._entity_xy(env, entity) if entity else None
        if hint is not None:
            # A reference stands closer than this planner allows (it raises its arm over the
            # furniture): use its pose if free on the map, else the nearest free cell to it.
            spot = hint["xy"] if grid.free(grid.cell(hint["xy"])) else nearest_free(grid, hint["xy"], HINT_SNAP_M)
            hint_yaw = hint.get("yaw_deg")
            if spot is not None:
                goals.append((float(spot[0]), float(spot[1]), None if hint_yaw is None else math.radians(float(hint_yaw))))
                toward.append([(hint["xy"], 0.0)])      # on to the reference pose itself, if it was snapped
        target = None
        if room is not None:
            planned = self._room_goals(grid, room, (x, y))
        else:
            target = entity_xy
            same_room = self._same_room(target) if target else None
            goal = standing_pose(grid, target, (x, y), same_room) if target else None
            if goal is None and same_room is not None:
                goal = standing_pose(grid, target, (x, y))      # nowhere to stand in its room: as near as the map allows
            planned = [goal] if goal is not None else []
        for goal in planned:
            goals.append(goal)
            toward.append([])
        if not goals:
            self.last_detail = "no free standing spot for the target"
            return False, "path_blocked", False
        details = []
        found_route = False
        for goal, final in zip(goals, toward):   # a hinted pose first, then the planner's own choice
            x, y, _yaw = env._base_pose()
            start = nearest_free(grid, (x, y), START_SNAP_M)
            if start is None:
                details.append(f"the robot is boxed in [{surroundings(env)}; below the base: {floor_under(env)}]")
                continue
            try:
                path = grid.shortest_path(start, goal[:2])["path"]
            except ValueError:
                details.append("no collision-free path")
                continue
            found_route = True
            ok, detail = drive_route(env, [start] + shorten(grid, [start, *path]), goal[2], self.should_stop)
            details.append(detail)
            if detail == STOPPED_FOR_REQUEST:
                break
            if ok:
                skip = list(held)
                for aim, near in (final if self.body_clear is not None else []):
                    crept, why = approach(env, aim, near, lambda bx, by, byaw: self.body_clear(env, bx, by, byaw, skip),
                                          self.should_stop)
                    details.append(f"approached {crept:.2f} m ({why})")
                self.last_detail = "; ".join(details)
                return True, None, False
        self.last_detail = "; ".join(details)
        reason = "action_failed" if self.mask_obstacles and found_route else "path_blocked"
        return False, reason, STOPPED_FOR_REQUEST in details
