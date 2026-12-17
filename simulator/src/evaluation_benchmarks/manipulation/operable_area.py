"""The operable area of all-magic manipulation (``manipulation_mode='all_magic'``; simulator-free).

In all-magic mode a grasp, a set-down (place, put_back, deliver, place_in_container) and an operate / open / close take
effect when their target lies in the operable area of the arm where the robot stands, wherever the hand is: no arm
positioning is needed. The recognition, access, pickable and container checks are unchanged and decide first. The area
is a vertical cylinder round the arm base (Rfranka's ``panda_link0``, its live world position):

* horizontal: the distance in the floor plane from the arm base to the nearest point of the target's world bounding box
  is at most `HORIZONTAL_M` (0 when the arm base is under or over the box);
* height: the box's vertical range, measured from the floor the robot stands on (the base origin), overlaps `HEIGHT_M`.

The target's box: for a grasp, the object's; for a set-down, the held object's box moved to where it is set down (a
``drop_m`` lets it fall from up to that much above the spot, so the box reaches that far up); for an operate, the
appliance's handle or its moving panel, whichever is in the area (else the nearer one). A refusal is the public typed
reason `OUTSIDE_OPERABLE_AREA` with the measured values against the limits (``'outside_operable_area: <detail>'``,
`manipulation_mode.public_rejection`).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

RULE = 'operable_area'
#: the public typed refusal of a target outside the operable area
OUTSIDE_OPERABLE_AREA = 'outside_operable_area'

# The limits are Rfranka's (the evaluation robot: a Franka Panda on the shrunk Ridgeback), from its kinematics.
#: Horizontal reach (m) from the arm base. The Panda's rated maximum reach is 855 mm (Franka Emika datasheet).
#: Rfranka's reach table (`rfranka_plan.ReachTable` over `robots.franka_kinematics.rfranka_arm_model`: the Panda URDF
#: chain with the real joint limits, the tool point 0.10335 m along panda_hand, approach pitches from straight down to
#: level) reaches >= 0.84 m from panda_link0 at every height from 0.25 to 1.09 m above the floor and 0.88-0.92 m from
#: 0.33 to 1.01 m; the chain's own envelope (forward kinematics over the joint limits) is 0.95 m at shoulder height.
#: The planning interface sets ``HERA_REACH_M``: the scripted references physically reach set-down spots up to
#: 1.11 m from the arm base (nearest box point) from the poses they work at, by leaning the object in.
HORIZONTAL_M = float(os.environ.get('HERA_REACH_M', 0.85))
#: Height band (m above the floor the robot stands on). Low: the floor - straight down, the tool point reaches 0.07 m
#: below floor level from the 0.33 m deck (the reach table's lowest row, 0.32-0.48 m out). High: the highest tool
#: position, about 1.41 m (panda_link0 at 0.33 m + 1.08 m: the reach table's top row, still 0.48 m out with the hand
#: level; the 2026-10-24 handover's Rfranka reach notes; forward kinematics with the hand level or lower: 1.47 m).
HEIGHT_M = (0.0, 1.41)
#: Where the arm base sits on Rfranka (base_link frame, m): robots/rfranka/config/rfranka.yaml ``arm_mount_x`` on the
#: deck (0.28 m x ``chassis.scale_z``), exactly as `robots.franka_kinematics.rfranka_arm_model` mounts panda_link0.
ARM_BASE_IN_BASE_M = (0.08, 0.0, 0.33)
_EPS = 1e-9

#: () -> (world position of the arm base (3,), height of the floor the robot stands on)
ArmBase = Callable[[], Tuple[Sequence[float], float]]


@dataclass(frozen=True)
class Reach:
    """One operable-area measurement: a target's box against the limits."""

    ok: bool
    target: str                    # what was measured: 'object', 'set-down spot', 'handle', 'moving panel'
    horizontal_m: float            # arm base to the nearest point of the box, in the floor plane
    height_m: Tuple[float, float]  # the box's vertical range above the floor
    limit_m: float = HORIZONTAL_M
    band_m: Tuple[float, float] = HEIGHT_M

    @property
    def in_band(self) -> bool:
        low, high = self.height_m
        return high >= self.band_m[0] - _EPS and low <= self.band_m[1] + _EPS

    def rank(self) -> Tuple[int, float]:
        """Sort key of 'nearest in the operable-area sense': inside the height band first, then horizontally nearest."""
        return (0 if self.in_band else 1, self.horizontal_m if math.isfinite(self.horizontal_m) else math.inf)

    @property
    def detail(self) -> str:
        (low, high), (band_low, band_high) = self.height_m, self.band_m
        if self.target == 'set-down spot':
            # The delivery target's position is not public; a refusal must not let repeated delivers locate it.
            return (f'{self.target} is outside the operable area (limit {self.limit_m:.2f} m from the arm base '
                    f'horizontally, reach band {band_low:.2f}-{band_high:.2f} m above the floor)')
        return (f'{self.target} {self.horizontal_m:.2f} m from the arm base horizontally (limit {self.limit_m:.2f} m), '
                f'height {low:.2f}-{high:.2f} m above the floor (reach band {band_low:.2f}-{band_high:.2f} m)')

    def reason(self) -> str:
        """The public typed refusal (`manipulation_mode.public_rejection` splits it into code and detail)."""
        return f'{OUTSIDE_OPERABLE_AREA}: {self.detail}'

    def record(self) -> Dict[str, Any]:
        return {'ok': self.ok, 'target': self.target, 'horizontal_m': round(self.horizontal_m, 4),
                'height_m': [round(v, 4) for v in self.height_m], 'limit_m': self.limit_m, 'band_m': list(self.band_m)}


def measure(arm_base: Sequence[float], floor_z: float, low: Sequence[float], high: Sequence[float], target: str,
            horizontal_m: float = HORIZONTAL_M, height_m: Tuple[float, float] = HEIGHT_M) -> Reach:
    """The world box [`low`, `high`] against the operable area of an arm based at `arm_base` over a floor at `floor_z`.
    A box without finite bounds is outside."""
    base = np.asarray(arm_base, dtype=float)
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    gap = np.maximum(np.maximum(low[:2] - base[:2], base[:2] - high[:2]), 0.0)
    horizontal = float(math.hypot(float(gap[0]), float(gap[1])))
    heights = (float(low[2]) - float(floor_z), float(high[2]) - float(floor_z))
    limit, band = float(horizontal_m), (float(height_m[0]), float(height_m[1]))
    ok = (all(math.isfinite(v) for v in (horizontal, *heights)) and horizontal <= limit + _EPS
          and heights[1] >= band[0] - _EPS and heights[0] <= band[1] + _EPS)
    return Reach(ok, target, horizontal, heights, limit, band)


def robot_arm_base(robot) -> Tuple[np.ndarray, float]:
    """(world position of the arm base, floor height) from the live robot: the arm base body (Rfranka's panda_link0,
    `get_robot_ik_base`), and the base origin's height for the floor (Rfranka's base_link stands on it). Without that
    body, Rfranka's mount (`ARM_BASE_IN_BASE_M`) on the live base pose."""
    position, orientation = robot.get_pose()
    position = np.asarray(position, dtype=float)
    arm = getattr(robot, 'get_robot_ik_base', None)
    if callable(arm):
        try:
            return np.asarray(arm().get_world_pose()[0], dtype=float), float(position[2])
        except (KeyError, AttributeError):  # no physics view of the arm base: its fixed mount on the base
            pass
    w, x, y, z = (float(v) for v in orientation)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    mx, my, mz = ARM_BASE_IN_BASE_M
    offset = np.array([math.cos(yaw) * mx - math.sin(yaw) * my, math.sin(yaw) * mx + math.cos(yaw) * my, mz])
    return position + offset, float(position[2])


def public_spec() -> Dict[str, Any]:
    """spec()['manipulation']['reach'] of an all-magic server: the rule, its limits and what is measured."""
    return {
        'rule': RULE, 'horizontal_m': HORIZONTAL_M, 'height_m': list(HEIGHT_M), 'from': 'arm base',
        'arm_base': 'panda_link0, the arm mount on the deck', 'arm_base_in_base_m': list(ARM_BASE_IN_BASE_M),
        'height_reference': 'the floor the robot stands on',
        'measure': ("a target is in the operable area when the horizontal distance from the arm base to the nearest "
                    "point of its bounding box is at most horizontal_m and the box's height range overlaps height_m"),
        'targets': {'grasp': "the object's bounding box",
                    'set_down': ("the held object's bounding box where it is set down: deliver, the nearest delivery "
                                 'target; place_in_container, the slot; put_back, where it was picked'),
                    'operate': "the appliance's handle or moving panel"},
        'arm_positioning': 'not needed: the hand may be anywhere; only where the robot stands matters',
        'refusal': OUTSIDE_OPERABLE_AREA,
    }


def nearest(reaches: Sequence[Tuple[str, Reach]]) -> Tuple[Optional[str], Optional[Reach]]:
    """The (id, reach) of `reaches` nearest in the operable-area sense (`Reach.rank`), (None, None) for none."""
    best = min(reaches, key=lambda item: (item[1].rank(), item[0]), default=None)
    return (None, None) if best is None else best
