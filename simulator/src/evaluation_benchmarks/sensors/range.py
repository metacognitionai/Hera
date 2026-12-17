"""`HeraRangeSensor`: a single-ray range finder (IR / ToF distance sensor) from a PhysX scene query.

Same machinery as `HeraScanLidar` (a frame fixed to a robot link, HERA's shared filtered raycast
`scenario.geometry.PhysxRaycaster.distances`, robot colliders ignored on a path boundary), one ray
along `direction` (in the mount frame). Made for downward cliff sensors, which report the distance
to the floor relative to a calibrated nominal height (Hello Robot's Stretch pimu: 0 = correct floor
height, negative = a drop such as a stair edge, positive = an obstacle such as a threshold); any other
single-beam distance sensor fits too.

Output: `range` (m; `inf` = nothing within `max_range`, `nan` = blocked closer than `min_range`),
`origin` / `direction` (world, at read time), `time`, `fresh`, `valid`; with `nominal_range`:
`deviation` = nominal_range - range (m; 0 on a flat floor, < 0 over a drop, -inf when nothing is
seen, > 0 over a raised surface) and, with `drop_threshold`, `drop` = deviation < -drop_threshold.
Scene queries see colliders only (as the rest of HERA's sensors), are valid on physics-only steps
and survive `runner.physics_edit()`.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np

from evaluation_benchmarks.isaac_runtime.config import SensorCfg
from evaluation_benchmarks.isaac_runtime.sensors import BaseSensor

from .common import LinkFrame, resolve_robot_prim, scene_raycaster, simulation_time


class HeraRangeSensorCfg(SensorCfg):
    type: str = 'HeraRangeSensor'
    prim_path: str                                               # mount frame: robot-relative path or unique prim name
    mount_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # ray origin in that frame
    direction: Tuple[float, float, float] = (0.0, 0.0, -1.0)    # beam direction in that frame (normalised)
    min_range: float = 0.02
    max_range: float = 0.15
    rate_hz: Optional[float] = None                              # None: measure on every get_data()
    nominal_range: Optional[float] = None                        # calibrated reading on a flat floor
    drop_threshold: Optional[float] = None                       # deviation below -threshold -> drop
    exclude_robot: bool = True
    exclude_prefixes: Tuple[str, ...] = ()


def range_reading(distance: float, min_range: float, max_range: float, nominal_range: Optional[float] = None,
                  drop_threshold: Optional[float] = None) -> OrderedDict:
    """Sensor-model part of `HeraRangeSensor` (pure; unit-tested): raw nearest-hit distance ->
    `range` / `deviation` / `drop` as documented in the module docstring."""
    d = float(distance)
    if d < min_range:
        value = float('nan')
    elif d <= max_range:
        value = d
    else:
        value = float('inf')
    out = OrderedDict(range=value)
    if nominal_range is not None:
        if np.isnan(value):
            deviation = float(nominal_range) - float(min_range)   # something closer than the sensor can see
        elif np.isinf(value):
            deviation = -float('inf')
        else:
            deviation = float(nominal_range) - value
        out['deviation'] = deviation
        if drop_threshold is not None:
            out['drop'] = bool(deviation < -float(drop_threshold))
    return out


@BaseSensor.register('HeraRangeSensor')
class HeraRangeSensor(BaseSensor):
    def __init__(self, config: HeraRangeSensorCfg, robot, scene):
        super().__init__(config, robot, scene)
        if not (0 <= config.min_range < config.max_range):
            raise ValueError('range sensor needs 0 <= min_range < max_range')
        direction = np.asarray(config.direction, dtype=float)
        if np.linalg.norm(direction) < 1e-9:
            raise ValueError('range sensor direction must be non-zero')
        self.direction_local = direction / np.linalg.norm(direction)
        self.path = resolve_robot_prim(scene.stage, robot.config.prim_path, config.prim_path)
        self.frame = LinkFrame(robot, self.path, mount_offset=config.mount_offset)
        prefixes = [p.rstrip('/') for p in config.exclude_prefixes]
        if config.exclude_robot:
            prefixes.append(robot.config.prim_path.rstrip('/'))
        self.exclude_prefixes = tuple(prefixes)
        self._raycaster = None
        self._last = None
        self._last_time = None
        self.readings = 0

    def post_reset(self):
        self._last_time = None

    def measure(self) -> OrderedDict:
        if self._raycaster is None:
            self._raycaster = scene_raycaster()
        pose = self.frame.world()
        origin = pose[:3, 3]
        direction = pose[:3, :3] @ self.direction_local
        cfg = self.config
        d = float(np.asarray(self._raycaster.distances(origin, direction[None, :], float(cfg.max_range),
                                                       self.exclude_prefixes)).reshape(-1)[0])
        out = range_reading(d, cfg.min_range, cfg.max_range, cfg.nominal_range, cfg.drop_threshold)
        out.update(origin=origin.copy(), direction=direction, frame=self.path.rsplit('/', 1)[-1])
        self.readings += 1
        return out

    def get_data(self) -> OrderedDict:
        now = simulation_time()
        period = None if not self.config.rate_hz else 1.0 / float(self.config.rate_hz)
        due = (self._last is None or self._last_time is None or now is None or period is None
               or now < self._last_time or now - self._last_time >= period - 1e-9)
        if due:
            try:
                self._last = self.measure()
                self._last_time = now
            except Exception as exc:  # physics not ready (before the first reset)
                return OrderedDict(range=float('inf'), valid=False, fresh=False, time=now, error=repr(exc))
        out = OrderedDict(self._last)
        out['time'] = self._last_time
        out['fresh'] = bool(due)
        out['valid'] = True
        return out
