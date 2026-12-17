"""HERA robot-mounted sensors, registered with `BaseSensor` on import.

* `HeraCamera`      link-mounted RGB-D (or monochrome IR) camera through Replicator and `ICamera`
                    (clipping range authored, invalid first frames flagged, RealSense-style depth masking).
* `HeraScanLidar`   planar lidar from PhysX scene-query raycasts, robot self-hits filtered.
* `HeraRangeSensor` single-beam range finder (cliff sensor) from the same scene query.
* `HeraImu`         specific force / angular rate / orientation from the carrying link's state.

None of them uses Isaac 6's experimental physics sensor plugins, which segfault when the runner
reinitialises physics. All are embodiment-agnostic: `prim_path` is resolved relative to
the robot prim (or by unique prim name below it). The scene-query sensors share HERA's filtered
raycast (`scenario.geometry.PhysxRaycaster`, via `common.scene_raycaster`). The Stretch 3 suite is
built from `robots/stretch3/config/stretch3.yaml` by
`evaluation_benchmarks.robots.stretch3.make_stretch3_sensor_cfgs`.
"""
from .camera import HeraCamera, HeraCameraCfg
from .imu import HeraImu, HeraImuCfg
from .lidar import HeraScanLidar, HeraScanLidarCfg
from .range import HeraRangeSensor, HeraRangeSensorCfg

__all__ = ['HeraCamera', 'HeraCameraCfg', 'HeraImu', 'HeraImuCfg', 'HeraRangeSensor', 'HeraRangeSensorCfg',
           'HeraScanLidar', 'HeraScanLidarCfg']
