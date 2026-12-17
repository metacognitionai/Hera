"""Measured actuator residuals, adapted from RoboDojo's wrapper/actions.py.

This module only compares robot targets and measurements. It cannot move the
robot, inspect task objects, infer possession, or change an episode verdict.
See docs/evaluation/ROBODOJO_HARNESS_REUSE.md for source pins and frame changes.
"""
from __future__ import annotations

import math
import numpy as np


def quaternion_matrix(wxyz):
    q = np.asarray(wxyz, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('expected a finite nonzero wxyz quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def native_tool_in_base(robot):
    """Read native TCP and chassis poses; return the TCP in the current base.

    No world coordinates leave this function. The TCP is the robot's calibrated
    fingertip point, not the wrist/flange or an object bounding-box centre.
    """
    bp, bq = robot.get_pose()
    tp, tq = robot.tool_pose()
    bp, tp = np.asarray(bp, float), np.asarray(tp, float)
    if bp.shape != (3,) or tp.shape != (3,) or not np.isfinite([bp, tp]).all():
        raise ValueError('invalid native pose')
    base_rotation = quaternion_matrix(bq)
    return base_rotation.T @ (tp-bp), base_rotation.T @ quaternion_matrix(tq)


def pose_residual(target_p, target_r, actual_p, actual_r,
                  position_tolerance_m=0.005, rotation_tolerance_rad=0.05):
    """Signed TCP remainder and geodesic angle; both tolerances must pass."""
    if not (math.isfinite(position_tolerance_m) and position_tolerance_m > 0
            and math.isfinite(rotation_tolerance_rad) and rotation_tolerance_rad > 0):
        raise ValueError('motion tolerances must be finite and positive')
    target_p, actual_p = np.asarray(target_p, float), np.asarray(actual_p, float)
    target_r, actual_r = np.asarray(target_r, float), np.asarray(actual_r, float)
    if (target_p.shape != (3,) or actual_p.shape != (3,)
            or target_r.shape != (3, 3) or actual_r.shape != (3, 3)
            or not all(np.isfinite(v).all() for v in (target_p, actual_p, target_r, actual_r))):
        raise ValueError('invalid target or measured TCP frame')
    for rotation in (target_r, actual_r):
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)):
            raise ValueError('TCP rotation must be a proper orthonormal matrix')
    delta = target_p - actual_p
    position = float(np.max(np.abs(delta)))
    rotation = float(np.arccos(np.clip((np.trace(target_r @ actual_r.T)-1)/2, -1, 1)))
    normalized = max(position/position_tolerance_m, rotation/rotation_tolerance_rad)
    return {'frame': 'current_robot_base', 'point': 'calibrated_fingertip_tcp',
            'target_tcp_m': target_p.tolist(), 'actual_tcp_m': actual_p.tolist(),
            'target_rotation_matrix': target_r.tolist(), 'actual_rotation_matrix': actual_r.tolist(),
            'tcp_remainder_m': delta.tolist(), 'position_error_m': position,
            'rotation_error_rad': rotation, 'normalized_error': normalized,
            'position_tolerance_m': position_tolerance_m,
            'rotation_tolerance_rad': rotation_tolerance_rad,
            'within_tolerance': bool(normalized <= 1.0)}
