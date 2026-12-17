"""Bounded start-frame SE(2) servo, without maps, object poses or teleportation.

Only the robot's measured pose is read. Each executed row uses HeraEnv.step so
ordinary physics, events, termination and receipts remain authoritative.
"""
from __future__ import annotations

import math
import numbers
import uuid

VERSION = "hera.relative-pose-navigation/v1"
MAX_DISTANCE_M = 2.0
MAX_THETA_RAD = math.pi
MAX_SIM_S = 30.0
MAX_SEGMENT_STEPS = 8
POSITION_TOLERANCE_M = 0.02
YAW_TOLERANCE_RAD = math.radians(2)
STOP_SPEED_M_S = 0.01
STOP_YAW_RATE_RAD_S = 0.02
STOP_CONFIRM_ROWS = 2
STALL_S = 3.0
MAX_SPEED_M_S = 0.25
MAX_YAW_RATE_RAD_S = 0.5
MAX_ACCEL_M_S2 = 0.5
MAX_YAW_ACCEL_RAD_S2 = 1.0


def wrap(angle):
    return (float(angle) + math.pi) % (2 * math.pi) - math.pi


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        raise ValueError(label + " must be a finite number")
    return float(value)


def validate_goal(x, y, theta):
    x, y, theta = finite(x, "x"), finite(y, "y"), finite(theta, "theta")
    if math.hypot(x, y) > MAX_DISTANCE_M:
        raise ValueError("navigation translation must be at most 2 m")
    if abs(theta) > MAX_THETA_RAD:
        raise ValueError("theta must be in [-pi, pi] radians")
    return x, y, theta


def contract():
    return {
        "version": VERSION, "protocol": VERSION, "frame": "navigation_start_base",
        "coordinates": "x forward m, y left m, theta relative final yaw rad CCW+; anchored once at start",
        "max_distance_m": MAX_DISTANCE_M, "max_abs_theta_rad": MAX_THETA_RAD,
        "max_sim_time_s": MAX_SIM_S, "max_segment_steps": MAX_SEGMENT_STEPS,
        "position_tolerance_m": POSITION_TOLERANCE_M, "yaw_tolerance_rad": YAW_TOLERANCE_RAD,
        "stop_speed_m_s": STOP_SPEED_M_S, "stop_yaw_rate_rad_s": STOP_YAW_RATE_RAD_S,
        "stop_confirmation_rows": STOP_CONFIRM_ROWS, "stall_s": STALL_S,
        "max_speed_m_s": MAX_SPEED_M_S, "max_yaw_rate_rad_s": MAX_YAW_RATE_RAD_S,
        "max_accel_m_s2": MAX_ACCEL_M_S2, "max_yaw_accel_rad_s2": MAX_YAW_ACCEL_RAD_S2,
        "obstacle_policy": "No map or path planner. No measured progress is stalled, not a certified collision.",
        "cancel": "Zero tick; clears target and base command, does not certify physical rest.",
        "statuses": ["running", "reached", "stalled", "timeout", "interrupted", "native_done"],
    }


class PoseController:
    """Pure numeric holonomic controller. World anchor stays internal."""
    def __init__(self, origin, goal, started_at, navigation_id=None, speed_limit=MAX_SPEED_M_S,
                 yaw_rate_limit=MAX_YAW_RATE_RAD_S):
        self.origin = tuple(finite(v, "origin") for v in origin)
        if len(self.origin) != 3:
            raise ValueError("origin must have three values")
        self.goal = validate_goal(*goal)
        x, y, theta = self.goal
        ox, oy, yaw = self.origin
        c, s = math.cos(yaw), math.sin(yaw)
        self.target = (ox + c*x - s*y, oy + s*x + c*y, wrap(yaw + theta))
        self.id = navigation_id or uuid.uuid4().hex
        self.started_at = float(started_at)
        self.finished_at = None
        self.status = "running"
        self.reason = None
        self.current = self.origin
        self.current_at = self.started_at
        self.speed = 0.0
        self.yaw_rate = 0.0
        self.command = (0.0, 0.0, 0.0)
        self.stop_rows = 0
        self.total_steps = 0
        self.speed_limit = min(MAX_SPEED_M_S, float(speed_limit))
        self.yaw_rate_limit = min(MAX_YAW_RATE_RAD_S, float(yaw_rate_limit))
        if self.speed_limit <= 0 or self.yaw_rate_limit <= 0:
            raise ValueError("navigation speed limits must be positive")
        self.best = self.metric()
        self.progress_at = self.started_at

    def residual(self):
        return (math.hypot(self.target[0]-self.current[0], self.target[1]-self.current[1]),
                wrap(self.target[2]-self.current[2]))

    def metric(self):
        distance, angle = self.residual()
        return distance + 0.25*abs(angle)

    def inside(self):
        distance, angle = self.residual()
        return distance <= POSITION_TOLERANCE_M and abs(angle) <= YAW_TOLERANCE_RAD

    def stop(self, status, now, reason=None):
        if self.status == "running":
            self.status, self.reason, self.finished_at = status, reason, float(now)
        self.command = (0.0, 0.0, 0.0)

    def next_command(self, dt, now):
        if self.status != "running":
            return None
        dt = finite(dt, "control period")
        if dt <= 0:
            raise ValueError("control period must be positive")
        if now - self.started_at + dt > MAX_SIM_S + 1e-9:
            self.stop("timeout", now, "simulation_budget_exhausted")
            return None
        if not self.inside() and now-self.progress_at >= STALL_S:
            self.stop("stalled", now, "no_measured_progress")
            return None
        dx, dy = self.target[0]-self.current[0], self.target[1]-self.current[1]
        distance, angle = self.residual()
        if distance <= POSITION_TOLERANCE_M:
            desired = (0.0, 0.0)
        else:
            speed = min(self.speed_limit, 1.8*distance, math.sqrt(2*MAX_ACCEL_M_S2*distance))
            c, s = math.cos(self.current[2]), math.sin(self.current[2])
            desired = (speed*(c*dx+s*dy)/distance, speed*(-s*dx+c*dy)/distance)
        vx, vy, w = self.command
        delta = math.hypot(desired[0]-vx, desired[1]-vy)
        scale = min(1.0, MAX_ACCEL_M_S2*dt/delta) if delta else 1.0
        vx += (desired[0]-vx)*scale
        vy += (desired[1]-vy)*scale
        desired_w = 0.0 if abs(angle) <= YAW_TOLERANCE_RAD else max(-self.yaw_rate_limit, min(self.yaw_rate_limit, 2.0*angle))
        w += max(-MAX_YAW_ACCEL_RAD_S2*dt, min(MAX_YAW_ACCEL_RAD_S2*dt, desired_w-w))
        # Exact zeros matter for the observed-stop confirmation.
        self.command = tuple(0.0 if abs(v)<1e-12 else float(v) for v in (vx, vy, w))
        return self.command

    def observed_step(self, pose, now, *, native_done=False, held_object_changed=False):
        pose = tuple(finite(v, "measured pose") for v in pose)
        if len(pose) != 3 or now <= self.current_at:
            raise ValueError("navigation needs a newer finite pose measurement")
        dt = float(now)-self.current_at
        self.speed = math.hypot(pose[0]-self.current[0], pose[1]-self.current[1])/dt
        self.yaw_rate = wrap(pose[2]-self.current[2])/dt
        self.current, self.current_at = pose, float(now)
        self.total_steps += 1
        if native_done:
            self.stop("native_done", now, "episode_ended")
            return
        if held_object_changed:
            self.stop("interrupted", now, "held_object_changed")
            return
        metric = self.metric()
        if metric < self.best - 0.001:
            self.best, self.progress_at = metric, float(now)
        stopped = self.command == (0.0, 0.0, 0.0) and self.speed <= STOP_SPEED_M_S and abs(self.yaw_rate) <= STOP_YAW_RATE_RAD_S
        self.stop_rows = self.stop_rows+1 if self.inside() and stopped else 0
        if self.stop_rows >= STOP_CONFIRM_ROWS:
            self.stop("reached", now, "measured_pose_and_rest")

    def receipt(self):
        x, y, yaw = self.current
        ox, oy, oyaw = self.origin
        c, s = math.cos(oyaw), math.sin(oyaw)
        distance, angle = self.residual()
        stop = self.command == (0.0, 0.0, 0.0)
        return {
            "version": VERSION, "id": self.id, "status": self.status, "reason": self.reason,
            "frame": "navigation_start_base", "origin": [0.0, 0.0, 0.0], "target": list(self.goal),
            "current": [c*(x-ox)+s*(y-oy), -s*(x-ox)+c*(y-oy), wrap(yaw-oyaw)],
            "residual_xy_m": distance, "residual_yaw_rad": angle,
            "elapsed_sim_s": (self.finished_at if self.finished_at is not None else self.current_at)-self.started_at,
            "total_control_steps": self.total_steps, "measured_speed_m_s": self.speed,
            "measured_yaw_rate_rad_s": self.yaw_rate, "command_stopped": stop,
            "measured_stopped": self.stop_rows >= STOP_CONFIRM_ROWS,
        }


def clear_base_command(env):
    # Change only the unexecuted actuator command, never pose, joints or gripper.
    env.adapter.base_cmd = (0.0, 0.0, 0.0)


def interrupt(env, reason="cancelled"):
    state = getattr(env, "_navigation", None)
    if state is not None and state.status == "running":
        state.stop("native_done" if env._ended is not None else "interrupted", env.elapsed_s, reason)
        clear_base_command(env)
    return state


def segment(env, x=None, y=None, theta=None, *, navigation_id=None, max_steps=8, on_step=None):
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_SEGMENT_STEPS:
        raise ValueError("max_steps must be an integer in [1,8]")
    if env.ctx is None or env.closed:
        raise RuntimeError("call reset before navigate")
    state = getattr(env, "_navigation", None)
    if navigation_id is None:
        goal = validate_goal(x, y, theta)  # all checks precede mutation or physics
        if env._ended is not None:
            raise RuntimeError("episode ended; cannot start navigation")
        if not getattr(env.adapter, "holonomic", False):
            raise ValueError("pose navigation currently requires a holonomic base")
        if state is not None and state.status == "running":
            raise ValueError("cancel active navigation before starting another target")
        vmax, wmax = env.adapter.base_limits()
        state = PoseController(env._base_pose(), goal, env.elapsed_s,
                               speed_limit=vmax, yaw_rate_limit=wmax)
        env._navigation = state
    else:
        if not isinstance(navigation_id, str) or not navigation_id or state is None or state.id != navigation_id:
            raise ValueError("unknown navigation_id")
        if any(v is not None for v in (x, y, theta)):
            raise ValueError("continuation cannot replace its fixed target")
    if env._ended is not None and state.status == "running":
        state.stop("native_done", env.elapsed_s, "episode_ended")
    rows = []
    try:
        for _ in range(max_steps):
            action = state.next_command(env.control_period_s, env.elapsed_s)
            if action is None:
                break
            previous_held = (getattr(env, "_last_obs", None) or {}).get("held_object")
            env._navigation_stepping = True
            try:
                obs, reward, terminated, truncated, info = env.step({"base": list(action)}, capture="state")
            finally:
                env._navigation_stepping = False
            rows.append({"action": {"base": list(action)}, "obs": obs, "reward": reward,
                         "terminated": terminated, "truncated": truncated, "info": info})
            if on_step is not None:
                on_step(rows[-1])
            # Use the same public holding signal available in every row, never
            # private story events, and stop before a later row moves past it.
            changed = (isinstance(previous_held, str) and bool(previous_held)
                       and "held_object" in obs and obs["held_object"] != previous_held)
            state.observed_step(env._base_pose(), env.elapsed_s,
                                native_done=terminated or truncated, held_object_changed=changed)
            if state.status != "running":
                break
    except BaseException:
        interrupt(env, "runtime_failure")
        raise
    finally:
        if state.status != "running":
            clear_base_command(env)
    # Native termination classification comes from the real env, not the servo.
    terminated, truncated, _ = env._termination()
    return {"navigation": state.receipt(), "rows": rows,
            "terminated": bool(terminated), "truncated": bool(truncated)}


def cancel(env, navigation_id):
    state = getattr(env, "_navigation", None)
    if not isinstance(navigation_id, str) or state is None or state.id != navigation_id:
        raise ValueError("unknown navigation_id")
    interrupt(env)
    terminated, truncated, _ = env._termination()
    return {"navigation": state.receipt(), "rows": [],
            "terminated": bool(terminated), "truncated": bool(truncated)}
