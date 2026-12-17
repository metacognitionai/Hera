"""`HeraScanLidar`: a planar 2-D scan from PhysX scene-query raycasts (no sensor plugin).

Isaac 6's `isaacsim.sensors.experimental.physics.Raycast` crashes when the runner reinitialises
physics and its `depths` output repeats ray 0. The RTX lidar needs a render
product and hits render geometry. This sensor casts `num_rays` rays from the scan origin (a frame fixed to a
robot link) through HERA's shared filtered scene query (`scenario.geometry.PhysxRaycaster.distances`:
`raycast_all`, nearest hit not under an ignored prim path, path-boundary aware) and so keeps the
nearest hit that does not belong to the robot: measured 4 ms per 360-ray scan, 1e-5 m error against
analytic walls, unchanged over two `physics_edit()` cycles. Scene queries see colliders only,
are valid on physics-only steps, and see kinematic character capsules and held objects as a real lidar would.

Output (sensor frame, like a ROS LaserScan): `angles` (rad, about the frame's +z from its +x),
`ranges` (m; `inf` = no return within `max_range`, `nan` = blocked closer than `min_range`),
`origin` / `orientation` (world pose of the scan frame at scan time), `time`, `fresh`, `valid`.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np

from evaluation_benchmarks.isaac_runtime.config import SensorCfg
from evaluation_benchmarks.isaac_runtime.sensors import BaseSensor

from .common import LinkFrame, matrix_to_quat_wxyz, resolve_robot_prim, scene_raycaster, simulation_time


class HeraScanLidarCfg(SensorCfg):
    type: str = 'HeraScanLidar'
    prim_path: str                                          # scan frame: robot-relative path or unique prim name
    mount_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # scan origin in that frame
    num_rays: int = 720
    angle_min: float = -np.pi
    angle_max: float = np.pi                                # exclusive when it closes the circle
    min_range: float = 0.15
    max_range: float = 12.0
    scan_hz: Optional[float] = 10.0                         # None: scan on every get_data()
    exclude_robot: bool = True                              # drop hits on the robot's own colliders
    exclude_prefixes: Tuple[str, ...] = ()                  # further prim-path prefixes to ignore


@BaseSensor.register('HeraScanLidar')
class HeraScanLidar(BaseSensor):
    def __init__(self, config: HeraScanLidarCfg, robot, scene):
        super().__init__(config, robot, scene)
        if config.num_rays <= 0 or not (0 < config.min_range < config.max_range):
            raise ValueError('scan lidar needs num_rays > 0 and 0 < min_range < max_range')
        self.path = resolve_robot_prim(scene.stage, robot.config.prim_path, config.prim_path)
        self.frame = LinkFrame(robot, self.path, mount_offset=config.mount_offset)
        span = config.angle_max - config.angle_min
        closed = abs(span - 2 * np.pi) < 1e-9
        self.angles = np.linspace(config.angle_min, config.angle_max, config.num_rays, endpoint=not closed)
        self.directions_local = np.stack([np.cos(self.angles), np.sin(self.angles), np.zeros_like(self.angles)], 1)
        # prim paths (no trailing '/'): the robot prim covers every robot collider, not a sibling
        # '<robot>_1' (path-boundary rule of the shared raycaster)
        prefixes = [p.rstrip('/') for p in config.exclude_prefixes]
        if config.exclude_robot:
            prefixes.append(robot.config.prim_path.rstrip('/'))
        self.exclude_prefixes = tuple(prefixes)
        self._raycaster = None
        self._last = None
        self._last_time = None
        self.scans = 0

    def post_reset(self):
        self._last_time = None  # physics was re-initialised: scan again on the next read

    def scan(self) -> OrderedDict:
        if self._raycaster is None:
            self._raycaster = scene_raycaster()
        pose = self.frame.world()
        origin = pose[:3, 3]
        directions = self.directions_local @ pose[:3, :3].T
        cfg = self.config
        d = np.asarray(self._raycaster.distances(origin, directions, float(cfg.max_range), self.exclude_prefixes), dtype=float)
        ranges = np.where(d <= cfg.max_range, d, np.inf).astype(np.float32)
        ranges[d < cfg.min_range] = np.nan
        self.scans += 1
        return OrderedDict(angles=self.angles.astype(np.float32), ranges=ranges, origin=origin.copy(),
                           orientation=matrix_to_quat_wxyz(pose[:3, :3]), frame=self.path.rsplit('/', 1)[-1],
                           min_range=float(cfg.min_range), max_range=float(cfg.max_range))

    def get_data(self) -> OrderedDict:
        now = simulation_time()
        period = None if not self.config.scan_hz else 1.0 / float(self.config.scan_hz)
        due = (self._last is None or self._last_time is None or now is None or period is None
               or now < self._last_time or now - self._last_time >= period - 1e-9)
        if due:
            try:
                self._last = self.scan()
                self._last_time = now
            except Exception as exc:  # physics not ready (before the first reset)
                out = OrderedDict(angles=self.angles.astype(np.float32),
                                  ranges=np.full(len(self.angles), np.inf, np.float32), valid=False, fresh=False,
                                  time=now, error=repr(exc))
                return out
        out = OrderedDict(self._last)
        out['time'] = self._last_time
        out['fresh'] = bool(due)
        out['valid'] = True
        return out
