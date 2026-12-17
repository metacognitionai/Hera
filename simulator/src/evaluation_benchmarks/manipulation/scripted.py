"""Scripted reference driver: motion primitives that act on a `DemoContext` only as a policy would.

Headless reference rollouts need to drive a robot along
pre-planned routes and move its joints to hinted configurations *without* teleporting anything.
`ScriptedDriver` does exactly what an operator at the keyboard does, only precisely:

* every control step is one `ctx.tick(base=[v, 0, w], joint_rates={...})` — the same call the
  interactive loop makes from key axes, so the robot adapter's speed caps, rate limits and joint
  limits, the teleop session's lead clamp, the scheduler and the episode
  runtime all run unchanged;
* joint goals are reached by joint *rates* into the teleop session
  (`manipulation.teleop.RfrankaJointSession`): rate = clip((goal - session target) / dt, max);
  goals persist across calls (the arm is held while the base drives);
* base motion is differential drive: turn in place to a segment heading, then drive the straight
  segment with a heading + cross-track correction (backward segments drive in reverse with the
  robot facing the segment heading), accelerations limited (`max_accel`, `max_yaw_accel`) so a
  held object is not shaken by step changes of the velocity command.

Routes use the episode JSON's `robot_routes` form (`scene_build.FootprintPlanner` output):
``{'waypoints': [[x, y], ...], 'segments': [{'mode': 'forward'|'backward', 'heading_deg'}], 'final_yaw_deg'}``.
Waypoints are fixtures, not a navigation policy: nothing here plans or perceives.

Hooks (`add_hook(fn)`) run after every tick with the driver (recorders, frame captures, timing
probes). Nothing in this module imports Isaac; it works with any object exposing the `DemoContext`
surface used here (unit-tested with a kinematic fake in tests/test_scripted_driver.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

DEFAULT_JOINT_TOLERANCE = {'head_pan': 0.03, 'head_tilt': 0.03}


def servo_joint_names(robot) -> Tuple[str, ...]:
    """Logical joints controlled by the robot's joint-space session."""
    return tuple(getattr(robot, 'servo_joints', ()) or ())


def robot_joint_rates(robot) -> Dict[str, float]:
    """Per-joint rate caps from the robot config. Unspecified joints use one unit per second."""
    rates = getattr(getattr(robot, 'config', None), 'rates', None)
    if not isinstance(rates, Mapping):
        rates = {}
    return {name: float(rates[name]) if rates.get(name) is not None else 1.0
            for name in servo_joint_names(robot)}


def joint_rates_toward(goals: Mapping[str, float], targets: Optional[Mapping[str, float]], dt: float,
                       caps: Mapping[str, float], default_cap: float = 1.0) -> Dict[str, float]:
    """Compute rates toward each goal over one tick, clipped to the joint's rate cap."""
    targets = targets or {}
    rates = {}
    for name, goal in goals.items():
        current = targets.get(name)
        if current is None:
            continue
        cap = float(caps.get(name, default_cap))
        rates[name] = float(np.clip((float(goal) - float(current)) / float(dt), -cap, cap))
    return rates


class DriveError(RuntimeError):
    """A scripted motion did not complete (blocked base, joint goal not reached, timeout)."""

    def __init__(self, message: str, **detail):
        super().__init__(message)
        self.detail = detail


def wrap(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def yaw_of_wxyz(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclass
class SegmentRecord:
    """What one drive primitive did (for the rollout report)."""
    kind: str
    target: Any
    ticks: int = 0
    sim_s: float = 0.0
    max_cross_track_m: float = 0.0
    final_error_m: float = 0.0
    final_yaw_error_deg: float = 0.0
    ok: bool = True
    detail: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {'kind': self.kind, 'target': self.target, 'ticks': self.ticks, 'sim_s': round(self.sim_s, 3),
                'max_cross_track_m': round(self.max_cross_track_m, 4), 'final_error_m': round(self.final_error_m, 4),
                'final_yaw_error_deg': round(self.final_yaw_error_deg, 3), 'ok': self.ok, **self.detail}


class ScriptedDriver:
    """Motion primitives over `ctx.tick` (module docstring).

    `max_speed` / `max_yaw_rate` default to the robot config's caps (`max_base_speed`,
    `max_base_yaw_speed`), the joint-rate caps to its `rates` (`joint_rates` overrides single groups);
    the robot adapter clamps again. `stall_s`: a drive primitive that makes no progress for this long
    raises `DriveError` (the base is blocked by something)."""

    def __init__(self, ctx, max_speed: Optional[float] = None, max_yaw_rate: Optional[float] = None,
                 max_accel: float = 0.6, max_yaw_accel: float = 2.0, joint_rates: Optional[Mapping[str, float]] = None,
                 stall_s: float = 3.0):
        self.ctx = ctx
        config = getattr(getattr(ctx, 'robot', None), 'config', None)
        self.max_speed = float(max_speed if max_speed is not None else getattr(config, 'max_base_speed', 0.3))
        self.max_yaw_rate = float(max_yaw_rate if max_yaw_rate is not None else getattr(config, 'max_base_yaw_speed', 1.0))
        self.max_accel = float(max_accel)
        self.max_yaw_accel = float(max_yaw_accel)
        self.joint_rate_caps = {**robot_joint_rates(getattr(ctx, 'robot', None)), **dict(joint_rates or {})}
        self.stall_s = float(stall_s)
        self.goals: Dict[str, float] = {}
        self.hooks: List[Callable[['ScriptedDriver'], None]] = []
        self.records: List[SegmentRecord] = []
        self._v = 0.0
        self._w = 0.0
        self.ticks = 0
        self.last_command = (0.0, 0.0)
        # sideways base motion per tick (m/s): a differential drive cannot move sideways, so anything
        # above noise is an external push (a contact the reference route should not have)
        self.last_slip = 0.0
        self.max_slip = (0.0, None)  # (m/s, (x, y, sim time))

    # ------------------------------------------------------------------ state
    @property
    def dt(self) -> float:
        return float(self.ctx.dt)

    @property
    def sim_time(self) -> float:
        return float(self.ctx.step) * self.dt

    def pose(self) -> Tuple[float, float, float]:
        position, orientation = self.ctx.robot.get_pose()
        return float(position[0]), float(position[1]), yaw_of_wxyz(orientation)

    def joints(self) -> Dict[str, float]:
        state = self.ctx.robot.joint_state()
        return {k: float(state[k]) for k in servo_joint_names(self.ctx.robot) if k in state}

    def add_hook(self, fn: Callable[['ScriptedDriver'], None]) -> None:
        self.hooks.append(fn)

    def remove_hook(self, fn) -> None:
        if fn in self.hooks:
            self.hooks.remove(fn)

    # ------------------------------------------------------------------ one control step
    def _joint_rates(self) -> Dict[str, float]:
        control = self.ctx.control
        target = getattr(getattr(control, 'target', None), 'positions', None) or {}
        active = getattr(getattr(self.ctx, 'robot', None), 'gripper_command_active', None)
        if callable(active) and active():
            # A later physical aperture/force command owns the fingers. An old
            # arm-driver goal must not cancel it during unrelated base/arm ticks.
            self.goals.pop('gripper', None)
        return joint_rates_toward(self.goals, target, self.dt, self.joint_rate_caps)

    def tick(self, v: float = 0.0, w: float = 0.0) -> None:
        """One control step with acceleration-limited base command (v forward m/s, w yaw rad/s)."""
        dv = self.max_accel * self.dt
        dw = self.max_yaw_accel * self.dt
        v = float(np.clip(v, -self.max_speed, self.max_speed))
        w = float(np.clip(w, -self.max_yaw_rate, self.max_yaw_rate))
        self._v = float(np.clip(v, self._v - dv, self._v + dv))
        self._w = float(np.clip(w, self._w - dw, self._w + dw))
        self.last_command = (self._v, self._w)
        x0, y0, yaw0 = self.pose()
        if not self.ctx.tick(base=(self._v, 0.0, self._w), joint_rates=self._joint_rates()):
            raise DriveError('physics did not step', step=int(self.ctx.step))
        self.ticks += 1
        x1, y1, yaw1 = self.pose()
        mid = yaw0 + 0.5 * wrap(yaw1 - yaw0)
        self.last_slip = abs(-math.sin(mid) * (x1 - x0) + math.cos(mid) * (y1 - y0)) / self.dt
        if self.last_slip > self.max_slip[0]:
            self.max_slip = (self.last_slip, (round(x1, 3), round(y1, 3), round(self.sim_time, 3)))
        for hook in list(self.hooks):
            hook(self)

    def hold(self, seconds: float) -> None:
        """Stand still (joint goals keep being servoed) for `seconds` of simulation time."""
        for _ in range(max(1, int(round(float(seconds) / self.dt)))):
            self.tick(0.0, 0.0)

    def stop(self, max_s: float = 2.0) -> None:
        """Decelerate to rest (velocity command and measured motion)."""
        for _ in range(int(max_s / self.dt)):
            if abs(self._v) < 1e-9 and abs(self._w) < 1e-9:
                break
            self.tick(0.0, 0.0)
        self.tick(0.0, 0.0)

    def wait_until(self, predicate: Callable[[], bool], timeout_s: float, label: str = 'condition') -> float:
        """Tick (standing still) until `predicate()`; returns the sim seconds waited. DriveError on timeout."""
        start = self.sim_time
        while not predicate():
            if self.sim_time - start > timeout_s:
                raise DriveError(f'timed out after {timeout_s:.1f} s waiting for {label}', label=label)
            self.tick(0.0, 0.0)
        return self.sim_time - start

    # ------------------------------------------------------------------ joints
    def set_goals(self, **goals: Optional[float]) -> None:
        """Persistent joint goals (None removes a goal: the joint is then left where the session holds it)."""
        for name, value in goals.items():
            if value is None:
                self.goals.pop(name, None)
            else:
                if name == 'gripper':
                    clear = getattr(self.ctx.robot, 'clear_gripper_command', None)
                    if callable(clear) and clear():
                        target = getattr(self.ctx.control, 'target', None)
                        if target is not None and hasattr(target, 'positions'):
                            target.positions['gripper'] = self.ctx.robot.gripper_value()
                self.goals[name] = float(value)

    def joint_errors(self, names: Optional[Sequence[str]] = None) -> Dict[str, float]:
        measured = self.joints()
        return {n: measured[n] - self.goals[n] for n in (names or self.goals) if n in measured and n in self.goals}

    def servo_timeout(self, names: Sequence[str], minimum_s: float = 6.0) -> float:
        """Allow 1.5 times the longest travel time at the rate cap plus one second."""
        errors = self.joint_errors(names)
        travel = max((abs(errors.get(n, 0.0)) / max(self.joint_rate_caps.get(n, 1.0), 1e-6) for n in names), default=0.0)
        return max(float(minimum_s), 1.5 * travel + 1.0)

    def servo(self, timeout_s: Optional[float] = None, tolerance: Optional[Mapping[str, float]] = None, settle_ticks: int = 6,
              label: str = 'joints', v: float = 0.0, w: float = 0.0, **goals: Optional[float]) -> SegmentRecord:
        """Set `goals`, tick until every goal joint is within tolerance for `settle_ticks` ticks.
        Raises DriveError on timeout with the remaining errors (`timeout_s` None: `servo_timeout`)."""
        self.set_goals(**goals)
        tol = {**DEFAULT_JOINT_TOLERANCE, **dict(tolerance or {})}
        names = [name for name, value in goals.items() if value is not None]
        timeout_s = self.servo_timeout(names) if timeout_s is None else float(timeout_s)
        record = SegmentRecord('servo', {n: round(float(goals[n]), 4) for n in names})
        start, good = self.sim_time, 0
        while True:
            errors = self.joint_errors(names)
            if all(abs(errors.get(n, 0.0)) <= tol.get(n, 0.01) for n in names):
                good += 1
                if good >= settle_ticks:
                    break
            else:
                good = 0
            if self.sim_time - start > timeout_s:
                record.ok = False
                record.detail['errors'] = {k: round(e, 4) for k, e in errors.items()}
                self.records.append(record)
                measured = {k: round(v, 4) for k, v in self.joints().items() if k in names}
                raise DriveError(f'{label}: joint goals not reached in {timeout_s:.1f} s (errors {record.detail["errors"]}, '
                                 f'measured {measured})', errors=record.detail['errors'], measured=measured)
            self.tick(v, w)
            record.ticks += 1
        record.sim_s = self.sim_time - start
        record.detail['errors'] = {k: round(e, 4) for k, e in self.joint_errors(names).items()}
        self.records.append(record)
        return record

    # ------------------------------------------------------------------ base
    @staticmethod
    def planner_turn(from_rad: float, to_rad: float) -> float:
        """The in-place turn `scene_build.FootprintPlanner.free_turn` checked from `from_rad` to
        `to_rad`: ((to - from + pi) mod 2 pi) - pi, so an exact half turn is clockwise (-pi)."""
        return (float(to_rad) - float(from_rad) + math.pi) % (2.0 * math.pi) - math.pi

    def turn_to(self, yaw: float, tolerance_rad: float = 0.003, gain: float = 3.0, timeout_s: float = 12.0,
                label: str = 'turn', via: Optional[float] = None) -> SegmentRecord:
        """Turn in place to `yaw` (rad): proportional yaw rate with the acceleration limit, a small
        minimum rate near the goal, then a stop. `via` (rad) is the nominal heading a route planner
        turned from: the turn then goes the way the planner checked (`planner_turn`), which matters
        for half turns - measured on the kujiale study -> sofa leg: a 180 deg turn taken the other way
        round swept the base through a wall corner and the contact shoved the robot 4 cm sideways."""
        record = SegmentRecord('turn', round(math.degrees(yaw), 2))
        x0, y0, prev = self.pose()
        remaining = wrap(yaw - prev) if via is None else self.planner_turn(via, yaw) + wrap(float(via) - prev)
        start = self.sim_time
        while True:
            _, _, now = self.pose()
            remaining -= wrap(now - prev)
            prev = now
            error = remaining
            if abs(error) <= tolerance_rad:
                break
            if self.sim_time - start > timeout_s:
                record.ok = False
                raise DriveError(f'{label}: yaw {math.degrees(now):.1f} deg, goal {math.degrees(yaw):.1f} deg',
                                 error_deg=math.degrees(error))
            # stopping distance of the yaw-rate ramp: never ask for more than we can brake
            w_brake = math.sqrt(2.0 * self.max_yaw_accel * max(abs(error) - tolerance_rad * 0.5, 0.0))
            w = math.copysign(min(self.max_yaw_rate, gain * abs(error), w_brake), error)
            if abs(w) < 0.03:
                w = math.copysign(0.03, error)
            self.tick(0.0, w)
            record.ticks += 1
            record.detail['max_slip_mps'] = round(max(record.detail.get('max_slip_mps', 0.0), self.last_slip), 4)
        self.stop()
        x1, y1, now = self.pose()
        record.sim_s = self.sim_time - start
        record.final_yaw_error_deg = math.degrees(wrap(yaw - now))
        record.final_error_m = math.hypot(x1 - x0, y1 - y0)  # base drift while turning in place
        self.records.append(record)
        return record

    def drive_segment(self, a: Sequence[float], b: Sequence[float], mode: str = 'forward',
                      heading_deg: Optional[float] = None, speed: Optional[float] = None, tolerance_m: float = 0.003,
                      cross_gain: float = 4.0, heading_gain: float = 3.0, turn_first_deg: float = 1.0,
                      label: str = 'segment', turn_from_deg: Optional[float] = None,
                      stall_ok_m: float = 0.02) -> SegmentRecord:
        """Drive the straight segment a -> b, forward or backward (the robot faces `heading_deg`,
        default the segment direction, reversed for backward). Stops on b's normal plane. A stall within
        `stall_ok_m` of b counts as arrived (``stalled_short_m`` in the record): the next segment starts from where
        the robot is (Rfranka stopped 6 mm short at the slowest speed command, M14@kujiale_0072)."""
        a = np.asarray(a[:2], dtype=float)
        b = np.asarray(b[:2], dtype=float)
        d = b - a
        length = float(np.linalg.norm(d))
        record = SegmentRecord('segment', {'from': [round(float(v), 3) for v in a], 'to': [round(float(v), 3) for v in b],
                                           'mode': mode})
        if length < 1e-4:
            self.records.append(record)
            return record
        d /= length
        sign = -1.0 if mode == 'backward' else 1.0
        heading = math.atan2(d[1], d[0]) + (math.pi if sign < 0 else 0.0)
        if heading_deg is not None and abs(wrap(math.radians(heading_deg) - heading)) > math.radians(5):
            # the planner's heading must agree with the geometry (a typo in a route would otherwise
            # drive the robot sideways into the furniture)
            raise DriveError(f'{label}: heading {heading_deg} deg disagrees with the segment direction '
                             f'{math.degrees(heading):.1f} deg ({mode})')
        _, _, yaw = self.pose()
        if abs(wrap(heading - yaw)) > math.radians(turn_first_deg):
            self.turn_to(heading, label=f'{label}:align',
                         via=None if turn_from_deg is None else math.radians(turn_from_deg))
        vmax = self.max_speed if speed is None else min(float(speed), self.max_speed)
        start = self.sim_time
        best, best_t = -math.inf, start
        normal = np.array([-d[1], d[0]])
        while True:
            x, y, yaw = self.pose()
            p = np.array([x, y])
            along = float((p - a) @ d)
            lateral = float((p - a) @ normal)  # + = left of the segment direction
            remaining = length - along
            record.max_cross_track_m = max(record.max_cross_track_m, abs(lateral))
            if remaining <= tolerance_m:
                break
            if along > best + 1e-4:
                best, best_t = along, self.sim_time
            elif self.sim_time - best_t > self.stall_s:
                if remaining <= stall_ok_m:
                    record.detail['stalled_short_m'] = round(remaining, 4)
                    break
                record.ok = False
                self.records.append(record)
                raise DriveError(f'{label}: no progress for {self.stall_s:.1f} s at ({x:.3f}, {y:.3f}), '
                                 f'{remaining:.3f} m to go', xy=[x, y], remaining_m=remaining)
            v_brake = math.sqrt(2.0 * self.max_accel * max(remaining - tolerance_m * 0.5, 0.0))
            v = max(min(vmax, v_brake, 2.5 * remaining + 0.02), 0.01)
            desired = heading - math.atan(cross_gain * lateral)
            w = heading_gain * wrap(desired - yaw)
            self.tick(sign * v, w)
            record.ticks += 1
            if self.last_slip > record.detail.get('max_slip_mps', 0.0):
                record.detail['max_slip_mps'] = round(self.last_slip, 4)
                record.detail['max_slip_at'] = [round(x, 3), round(y, 3), round(self.sim_time, 3)]
        self.stop()
        x, y, yaw = self.pose()
        record.sim_s = self.sim_time - start
        record.final_error_m = float(np.linalg.norm(np.array([x, y]) - b))
        record.final_yaw_error_deg = math.degrees(wrap(heading - yaw))
        self.records.append(record)
        return record

    def follow_route(self, route: Mapping[str, Any], label: str = 'route', final_yaw: bool = True,
                     speed: Optional[float] = None) -> List[SegmentRecord]:
        """Drive a `robot_routes` leg: each segment (turn to its heading, drive), then `final_yaw_deg`."""
        points = [list(map(float, p)) for p in route['waypoints']]
        segments = list(route.get('segments') or [{'mode': 'forward'}] * (len(points) - 1))
        if len(segments) != len(points) - 1:
            raise DriveError(f'{label}: {len(points)} waypoints but {len(segments)} segments')
        out = []
        previous = None  # the heading the planner assumed before each in-place turn (its turn direction)
        for i, (a, b, seg) in enumerate(zip(points[:-1], points[1:], segments)):
            # start each segment from where the robot actually is (the previous stop is within mm) - unless, on a short
            # segment, those mm turn its direction away from the planned heading: then along the planned line a -> b
            # (the cross-track control brings the robot onto it)
            x, y, _ = self.pose()
            start = (x, y) if i else a
            hd = seg.get('heading_deg')
            if i and hd is not None:
                d = np.asarray(b[:2], dtype=float) - np.array([x, y])
                if float(np.linalg.norm(d)) > 1e-4:
                    h = math.atan2(d[1], d[0]) + (math.pi if seg.get('mode', 'forward') == 'backward' else 0.0)
                    if abs(wrap(math.radians(float(hd)) - h)) > math.radians(4.0):
                        start = a
            out.append(self.drive_segment(start, b, seg.get('mode', 'forward'), hd,
                                          speed=speed, label=f'{label}[{i}]', turn_from_deg=previous))
            previous = seg.get('heading_deg')
        if final_yaw and route.get('final_yaw_deg') is not None:
            out.append(self.turn_to(math.radians(float(route['final_yaw_deg'])), label=f'{label}:final',
                                    via=None if previous is None else math.radians(previous)))
        return out
