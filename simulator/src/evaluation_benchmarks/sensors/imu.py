"""`HeraImu`: accelerometer + gyroscope from the state of the rigid link carrying the IMU frame.

Isaac 6's `IsaacImuSensor` / `isaacsim.sensors.experimental.physics.IMUSensor` segfault when
the runner reinitialises physics, so HERA computes the IMU measurements itself.

* specific force  f = R^T (a_point - g),  g = (0, 0, -9.81): +9.81 along 'up' at rest, like a real IMU;
  a_point is the second finite difference (over simulation time) of the IMU point's world position,
  which includes the centripetal and tangential terms of a mounting offset without any assumption
  about where the physics engine measures body velocity;
* angular rate  w = R^T w_world  (rigid-body angular velocity, frame independent);
* orientation   wxyz of the output axes in the world frame.

`output_axes='body'` reports in the carrying link's axes (for the Stretch: base_link, x forward,
y left, z up); `'frame'` in the IMU frame's own axes (Stretch base_imu: z down). A chip that has no
frame of its own in the asset is placed with `mount_offset` (m) / `mount_orient` (wxyz) relative to
`prim_path` (the Stretch wrist accelerometer inside `link_arm_l0`). `outputs` selects what the part
really measures: an accelerometer-only chip (ADXL343) reports `linear_acceleration` only, a 6-axis
IMU (BMI055) adds `angular_velocity`; `orientation` (ground truth of the output axes) is for fused
9-axis parts (BNO085). The first two reads after a reset have no acceleration history
(`valid = False`). Repeated reads without a physics step return the cached sample.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np

from evaluation_benchmarks.isaac_runtime.config import SensorCfg
from evaluation_benchmarks.isaac_runtime.sensors import BaseSensor

from .common import LinkFrame, matrix_to_quat_wxyz, quat_wxyz_to_matrix, resolve_robot_prim, simulation_time


IMU_OUTPUTS = ('linear_acceleration', 'angular_velocity', 'orientation')


class HeraImuCfg(SensorCfg):
    type: str = 'HeraImu'
    prim_path: str                  # IMU frame: robot-relative path or unique prim name
    output_axes: str = 'body'       # 'body' (carrying link axes) or 'frame' (IMU frame axes)
    gravity: float = 9.81
    mount_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)          # chip origin in prim_path's frame
    mount_orient: Optional[Tuple[float, float, float, float]] = None     # chip axes in that frame (wxyz)
    outputs: Tuple[str, ...] = IMU_OUTPUTS                              # what the part measures


@BaseSensor.register('HeraImu')
class HeraImu(BaseSensor):
    def __init__(self, config: HeraImuCfg, robot, scene):
        super().__init__(config, robot, scene)
        if config.output_axes not in ('body', 'frame'):
            raise ValueError("output_axes must be 'body' or 'frame'")
        unknown = set(config.outputs) - set(IMU_OUTPUTS)
        if unknown or not config.outputs:
            raise ValueError(f'IMU outputs must be a non-empty subset of {IMU_OUTPUTS}, got {config.outputs}')
        self.path = resolve_robot_prim(scene.stage, robot.config.prim_path, config.prim_path)
        rotation = quat_wxyz_to_matrix(config.mount_orient) if config.mount_orient is not None else None
        self.frame = LinkFrame(robot, self.path, mount_offset=config.mount_offset, mount_rotation=rotation)
        self._reset_history()

    def _reset_history(self):
        self._history = []   # [(time, point_world)]
        self._velocity = None
        self._cached: Optional[OrderedDict] = None
        self._cached_time = None

    def post_reset(self):
        self._reset_history()

    def get_data(self) -> OrderedDict:
        now = simulation_time()
        if self._cached is not None and now is not None and now == self._cached_time:
            return self._cached
        try:
            body = self.frame.body_world()
        except Exception as exc:  # physics not ready yet
            blank = {'linear_acceleration': np.zeros(3), 'angular_velocity': np.zeros(3), 'orientation': np.array([1.0, 0, 0, 0])}
            return OrderedDict([(k, blank[k]) for k in self.config.outputs] + [('time', now), ('valid', False),
                                                                                ('error', repr(exc))])
        pose = body @ self.frame.local
        axes = body[:3, :3] if self.config.output_axes == 'body' else pose[:3, :3]
        point = pose[:3, 3].copy()
        if self._history and (now is None or now <= self._history[-1][0] or now - self._history[-1][0] > 0.5):
            self._reset_history()   # time went backwards (reset) or jumped: restart the differences
        self._history.append((now if now is not None else 0.0, point))
        self._history = self._history[-3:]
        valid = len(self._history) == 3
        accel_world = np.zeros(3)
        if valid:
            (t0, p0), (t1, p1), (t2, p2) = self._history
            v01, v12 = (p1 - p0) / (t1 - t0), (p2 - p1) / (t2 - t1)
            accel_world = (v12 - v01) / (0.5 * (t2 - t0))
        handle = self.frame.body_handle()
        omega_world = np.zeros(3)
        if handle is not None:
            omega_world = np.asarray(handle.get_angular_velocity(), dtype=float).reshape(-1)[:3]
        gravity = np.array([0.0, 0.0, -float(self.config.gravity)])
        values = {'linear_acceleration': axes.T @ (accel_world - gravity) if valid else axes.T @ (-gravity),
                  'angular_velocity': axes.T @ omega_world, 'orientation': matrix_to_quat_wxyz(axes)}
        out = OrderedDict((k, values[k]) for k in self.config.outputs)
        out.update(time=now, valid=bool(valid), frame=self.path.rsplit('/', 1)[-1], axes=self.config.output_axes)
        self._cached, self._cached_time = out, now
        return out
