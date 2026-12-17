"""Robot recovery primitive: snap a fallen articulation back upright.

After resetting the pose and velocities through `IArticulation`, the caller should hold
a stand-still locomotion command for ~1 s so the balance policy re-stabilizes.

Single-env usage: positions are true world coordinates (no env-offset
handling).
"""

from __future__ import annotations

from typing import Sequence


def uprightness(orientation_wxyz: Sequence[float]) -> float:
    """World-z component of the body's up axis: ~1 standing, ~0 lying down."""
    _, x, y, _ = (float(v) for v in orientation_wxyz)
    return 1.0 - 2.0 * (x * x + y * y)


def heading_quat(orientation_wxyz: Sequence[float]):
    """Heading-only (upright) quaternion from a (w, x, y, z) orientation."""
    import numpy as np

    w, x, y, z = (float(v) for v in orientation_wxyz)
    heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [float(np.cos(heading / 2)), 0.0, 0.0, float(np.sin(heading / 2))]


def recover_upright(robot, position, orientation_wxyz: Sequence[float]):
    """Teleport the robot upright to `position` (world, (x, y, z)) with the
    given orientation, zeroing joint state and root velocity."""
    import numpy as np

    articulation = robot.articulation
    articulation.set_world_pose(np.array(position, dtype=float), np.array(orientation_wxyz, dtype=float))
    zeros = np.zeros(articulation.num_dof)
    articulation.set_joint_positions(zeros)
    articulation.set_joint_velocities(zeros)
    articulation.set_linear_velocity(np.zeros(3))
    articulation.set_angular_velocity(np.zeros(3))
