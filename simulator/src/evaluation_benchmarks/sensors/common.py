"""Shared helpers for HERA's robot-mounted sensors (path resolution, link-fixed frames, sim time).

Each `BaseSensor` subclass authors USD in `__init__` before physics starts. The runtime calls
`post_reset()` to acquire handles after resets, `runner.physics_edit()` and Stop/Play, so it must
be idempotent. The robot calls `get_data()` on every env step.
Imports of pxr / omni are deferred so this package imports before SimulationApp.
"""
from __future__ import annotations

import sys
from typing import Optional

import numpy as np


def resolve_robot_prim(stage, robot_prim_path: str, spec: str) -> str:
    """Absolute prim path for `spec`: an absolute path, a path relative to the robot prim, or the
    unique name of a prim below the robot (robot assets nest links deeply)."""
    from pxr import Usd

    if not spec:
        raise ValueError('sensor prim_path must be given')
    if spec.startswith('/'):
        return spec
    candidate = f'{robot_prim_path}/{spec}'
    if stage.GetPrimAtPath(candidate).IsValid():
        return candidate
    if '/' in spec:
        raise KeyError(f'no prim at {candidate}')
    root = stage.GetPrimAtPath(robot_prim_path)
    matches = [str(p.GetPath()) for p in Usd.PrimRange(root) if p.GetName() == spec]
    if len(matches) != 1:
        raise KeyError(f'expected one prim named {spec!r} under {robot_prim_path}, found {len(matches)}')
    return matches[0]


def _matrix(gf_matrix) -> np.ndarray:
    """Gf.Matrix4d (row-vector convention) -> 4x4 numpy (column-vector convention)."""
    return np.array(gf_matrix, dtype=float).T


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat_wxyz(rotation) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(np.asarray(rotation, dtype=float)).as_quat(scalar_first=True)


class LinkFrame:
    """A frame rigidly attached to a robot link: world pose = link rigid-body pose x fixed offset.

    The link is the nearest ancestor carrying `PhysicsRigidBodyAPI`; the offset (frame in the link,
    optionally composed with `mount_offset` / `mount_rotation`) is measured once from USD before
    physics starts. At runtime the link pose comes from the robot's rigid-body handle (tensor API,
    valid on physics-only steps). The handle map is looked up on every call because the runtime
    recreates the handles after a physics re-init. Without a handle it falls back to the USD
    transform, which PhysX writes back when `use_fabric=False` (HERA's setting)."""

    def __init__(self, robot, frame_path: str, mount_offset=(0.0, 0.0, 0.0), mount_rotation=None):
        from pxr import Usd, UsdGeom, UsdPhysics

        self.robot = robot
        self.stage = robot._scene.stage if getattr(robot, '_scene', None) is not None else None
        if self.stage is None:
            import omni.usd

            self.stage = omni.usd.get_context().get_stage()
        self.frame_path = frame_path
        prim = self.stage.GetPrimAtPath(frame_path)
        if not prim.IsValid():
            raise KeyError(f'no prim at {frame_path}')
        body = prim
        while body.IsValid() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        self.body_path = str(body.GetPath()) if body.IsValid() else None
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        frame_world = _matrix(cache.GetLocalToWorldTransform(prim))
        mount = np.eye(4)
        mount[:3, 3] = np.asarray(mount_offset, dtype=float)
        if mount_rotation is not None:
            mount[:3, :3] = np.asarray(mount_rotation, dtype=float)
        frame_world = frame_world @ mount
        # strip scale (robot assets are metre-scale; keep the offset orthonormal)
        u, _, vt = np.linalg.svd(frame_world[:3, :3])
        frame_world[:3, :3] = u @ vt
        if self.body_path is not None:
            body_world = _matrix(cache.GetLocalToWorldTransform(body))
            u, _, vt = np.linalg.svd(body_world[:3, :3])
            body_world[:3, :3] = u @ vt
            self.local = np.linalg.inv(body_world) @ frame_world
        else:
            self.local = frame_world
        self._mount = mount

    def body_handle(self):
        rigid = getattr(self.robot, '_rigid_body_map', {}) or {}
        return rigid.get(self.body_path) if self.body_path else None

    def body_world(self) -> np.ndarray:
        handle = self.body_handle()
        m = np.eye(4)
        if handle is not None:
            p, q = handle.get_world_pose()
            m[:3, :3] = quat_wxyz_to_matrix(q)
            m[:3, 3] = np.asarray(p, dtype=float)
            return m
        from pxr import Usd, UsdGeom

        path = self.body_path or self.frame_path
        m = _matrix(UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        u, _, vt = np.linalg.svd(m[:3, :3])
        m[:3, :3] = u @ vt
        return m

    def world(self) -> np.ndarray:
        """4x4 world pose of the frame (with the mount offset)."""
        if self.body_path is None:
            from pxr import Usd, UsdGeom

            m = _matrix(UsdGeom.Xformable(self.stage.GetPrimAtPath(self.frame_path)).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()))
            return m @ self._mount
        return self.body_world() @ self.local


def _covers(path: str, prefixes) -> bool:
    """Path-boundary prefix test (`prefix` covers `prefix` and `prefix/...`, not `prefix_1`)."""
    return bool(path) and any(path == p or path.startswith(p + '/') for p in prefixes)


class _LocalSceneRaycaster:
    """Fallback with the `scenario.geometry.PhysxRaycaster.distances` contract, used only when that
    shared helper is unavailable (it is the one HERA scene-query filter, R12)."""

    def __init__(self, scene_query=None):
        self._sq = scene_query

    def distances(self, origin, directions, max_distance, ignore_prefixes=()) -> np.ndarray:
        if self._sq is None:
            from omni.physx import get_physx_scene_query_interface

            self._sq = get_physx_scene_query_interface()
        prefixes = tuple(p.rstrip('/') for p in ignore_prefixes if p)
        out = np.full(len(directions), np.inf, dtype=float)
        origin = tuple(float(v) for v in origin)
        for i, direction in enumerate(directions):
            nearest = [np.inf]

            def report(hit):
                if hit.distance < nearest[0] and not (_covers(str(hit.rigid_body or ''), prefixes)
                                                      or _covers(str(hit.collision or ''), prefixes)):
                    nearest[0] = float(hit.distance)
                return True

            self._sq.raycast_all(origin, tuple(float(v) for v in direction), float(max_distance), report)
            out[i] = nearest[0]
        return out


def scene_raycaster(scene_query=None):
    """The shared filtered PhysX raycast (`scenario.geometry.PhysxRaycaster`: nearest hit whose
    collider / body is not under an ignored prefix, path-boundary aware), or an equivalent local
    fallback. Either has `distances(origin, directions, max_distance, ignore_prefixes) -> ndarray`
    (`inf` = nothing within range). Prefixes are prim paths without a trailing '/'."""
    try:
        from evaluation_benchmarks.scenario.geometry import PhysxRaycaster

        caster = PhysxRaycaster(scene_query) if scene_query is not None else PhysxRaycaster()
        if callable(getattr(caster, 'distances', None)):
            return caster
    except ImportError:
        pass
    return _LocalSceneRaycaster(scene_query)


def _loaded_simulation_manager():
    """Observe the SDK loaded by the runner without initializing Isaac from a clock query.

    SimulatorRunner.create_world imports this module before sensors collect data. Importing
    it here in an offline process can start SDK bootstrap (including its license prompt).
    """
    module = sys.modules.get('isaacsim.core.simulation_manager')
    return getattr(module, 'SimulationManager', None)


def simulation_time() -> Optional[float]:
    manager = _loaded_simulation_manager()
    if manager is None:
        return None
    try:
        return float(manager.get_simulation_time())
    except Exception:
        return None


def physics_dt(default: float = 1 / 60) -> float:
    manager = _loaded_simulation_manager()
    if manager is None:
        return default
    try:
        return float(manager.get_physics_dt())
    except Exception:
        return default
