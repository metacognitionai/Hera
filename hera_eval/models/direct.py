"""Direct control: the agent itself does what a navigation model or a manipulation model does.

Two independent switches, beside the model switches, on the same episodes and scorer:

HERA_NAVIGATOR=direct     the tool `navigate` is replaced by `drive(forward_m, left_m, turn_deg)`:
                          one base move relative to the robot (`DirectNavigator.drive`).
HERA_MANIPULATOR=direct   the tool `pick` is replaced by `move_hand(dx_m, dy_m, dz_m, gripper)`:
                          one small step of the hand in the robot's frame (`DirectManipulator.move_hand`).

Everything a model row has, the direct row has too, and nothing more. A base move goes through the
collision check of the navigation models (`ModelNavigator._slide`, without the slide): it is cut at the first new
contact and never finds a way round. A pick is the hold the manipulation models are measured by
(`manipulator.LIFT_M`, `manipulator.HOLD_STEPS`): both fingers in contact and the thing risen 3 cm from where it
lay, for 5 control steps running; it is then handed to the assisted grasp exactly as a model's is,
with the same finger contact while the hand is out. What the tools return holds no map, no place of
any thing and no distance to one: camera frames, how far the robot itself moved, and its own hand.

The assisted skills (`place`, `open`, ...) take their own stance through the planner only within
0.3 m (`skills_drive_m`, as with a navigation model): driving there is the agent's.

Logs, beside `actions.jsonl` (evaluator side):
  drive.jsonl         one row per `drive` call: start, what was asked, what was moved, end
  navigation.jsonl    one row per leg, in the navigation models' format (`hera_eval/scoring/navigation_scores.py`
                      reads it). A leg is the run of consecutive `drive` calls with the same stated
                      `toward`; it has a row only when the agent named a thing or a room.
  manipulation.jsonl  one row per time the hand was out (first `move_hand` to the next other tool,
                      or to a measured hold), in the manipulation models' format, with `calls`.
"""
from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hera_eval.models.navigation.navigator import ModelNavigator
from hera_eval.primitives.navigation import (STOPPED_FOR_REQUEST, PlannerNavigator, _navigate, _wrap, carried_paths, live_body_blockers,
                         live_body_clear)
from hera_eval.models.manipulation.manipulator import ARM, CONTROL_HZ, HOLD_STEPS, LIFT_M, READY, READY_HEAD, READY_SETTLE_S, Manipulator
from hera_eval.interface.session import TRAVEL_ARM, TRAVEL_SETTLE_S, WAIT_ROW
from hera_eval.interface.tools import DRIVE_DEG, DRIVE_M, GRIPPERS, HAND_DEG, HAND_M     # the limits of one call, as the agent is told them

HAND_SPEED_M_S = 0.10           # the hand's speed during a step ...
HAND_TURN_RAD_S = 0.8           # ... and its turning rate
HAND_SETTLE_S = 1.5             # longest wait for the arm to come to rest after a step
HAND_STILL_M = 0.001            # the hand moved less than this in one control step: at rest
HAND_OFF_M = 0.02               # at rest this far from where it was sent: something holds it up
HAND_SLACK = 0.05               # how freely the hand can still move (the arm Jacobian's smallest singular value):
                                # below this a step is made only if it leads back out, so that the arm never
                                # ends in a posture it cannot leave (a straight elbow at the edge of its reach)
GRIPPER_S = 1.0                 # the fingers are given this long to open or close


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def drive_arguments(forward_m: Any, left_m: Any, turn_deg: Any) -> Optional[Tuple[float, float, float]]:
    """(forward m, left m, turn rad) when the arguments are numbers within the limits of one call."""
    if not all(_number(v) for v in (forward_m, left_m, turn_deg)):
        return None
    if abs(forward_m) > DRIVE_M or abs(left_m) > DRIVE_M or abs(turn_deg) > DRIVE_DEG:
        return None
    return float(forward_m), float(left_m), math.radians(float(turn_deg))


def hand_arguments(dx_m: Any, dy_m: Any, dz_m: Any, gripper: Any, turn_deg: Any = None
                   ) -> Optional[Tuple[float, float, float, bool, float]]:
    """(dx, dy, dz in m, closed, turn rad) when the arguments are within the limits of one call."""
    turn_deg = 0.0 if turn_deg is None else turn_deg
    if not all(_number(v) for v in (dx_m, dy_m, dz_m, turn_deg)) or gripper not in GRIPPERS:
        return None
    if max(abs(dx_m), abs(dy_m), abs(dz_m)) > HAND_M or abs(turn_deg) > HAND_DEG:
        return None
    return float(dx_m), float(dy_m), float(dz_m), gripper == "closed", math.radians(float(turn_deg))


class DirectNavigator(ModelNavigator):
    """`drive` for the agent's moves; the planner only for a skill's last step to its stance
    (within `skills_drive_m`, inherited: it is not the primitive that navigates) and evaluator replays."""
    instructed = False          # the agent has `drive`, which takes no sentence

    def __init__(self, episode, *, out_dir=None, **kwargs):
        PlannerNavigator.__init__(self, episode, **kwargs)
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.public_registry = None
        self.touching: List[str] = []       # what the body overlapped where the last move began
        self.facing = None
        self.calls = 0
        self.attempts = 0                   # legs with a stated target so far
        self.leg: Optional[Dict[str, Any]] = None
        self._heading: Tuple[Optional[str], Optional[str]] = (None, None)   # (entity, room) of the open leg

    def go_to(self, env, *, entity=None, room=None):
        # Only a skill's own stance (or an evaluator's replay) comes here: the agent has no `navigate`.
        return PlannerNavigator.go_to(self, env, entity=entity, room=room)

    def drive(self, env, forward: float, left: float, turn: float, *, entity: Optional[str] = None,
              room: Optional[str] = None, said: Optional[str] = None) -> Dict[str, Any]:
        """One base move [forward m, left m, counter-clockwise rad] from where the base stands,
        cut at the first new contact. `entity` or `room` is what the agent said it is heading for
        (evaluator side: the leg's target; it never changes the move). Returns what the agent is
        told: how far the base moved and whether the move was cut short."""
        self.calls += 1
        if self.leg is None or self._heading != (entity, room):
            self.close_leg(env)
            self._open_leg(env, entity, room, said)
        before = env._base_pose()
        began = float(env.elapsed_s)
        asked = [float(forward), float(left), float(turn)]
        pieces, _did = self._slide(env, asked, sliding=False)       # cut at the first new contact: no slide, no way round
        move = pieces[0] if pieces else [0.0, 0.0, 0.0]
        status = "reached"
        if any(abs(v) > 1e-6 for v in move):
            status = _navigate(env, *move, self.should_stop)
        after = env._base_pose()
        c, s = math.cos(before[2]), math.sin(before[2])
        dx, dy = after[0] - before[0], after[1] - before[1]
        moved = [c * dx + s * dy, -s * dx + c * dy, _wrap(after[2] - before[2])]
        cut = move != asked or status not in ("reached", STOPPED_FOR_REQUEST, "episode_over")
        row = {"call": self.calls, "time": round(began, 2), "toward": said, "start": [round(float(v), 3) for v in before],
               "asked": [round(v, 4) for v in asked], "allowed": [round(v, 4) for v in move],
               "moved": [round(float(v), 4) for v in moved], "end": [round(float(v), 3) for v in after],
               "cut_short": cut, "touching": len(self.touching), "status": status,
               "sim_s": round(float(env.elapsed_s) - began, 2)}
        if move != asked:
            row["blocked_by"] = self._blockers(env, before, asked, move)
        leg = self.leg
        leg["steps"] += 1
        leg["motion_steps"] += 1
        leg["travel_m"] += math.hypot(dx, dy)
        leg["path"].append([round(float(after[0]), 3), round(float(after[1]), 3)])
        leg["calls"].append({"move": row["allowed"], "asked": row["asked"], "touching": row["touching"], "cut_short": cut})
        if entity is not None or room is not None:
            try:
                arrived, distance = self._arrival(env, entity, room)
            except Exception:
                arrived, distance = False, None
            row.update(arrived=bool(arrived), distance_m=None if distance is None else round(float(distance), 3))
            if arrived and leg.get("arrived_at_call") is None:
                leg["arrived_at_call"] = leg["steps"]         # the first call after which the arrival rule held
        self._write("drive.jsonl", row)
        return {"moved": {"forward_m": round(float(moved[0]), 2), "left_m": round(float(moved[1]), 2),
                          "turn_deg": round(math.degrees(moved[2]), 1)},
                "cut_short": bool(cut), "interrupted": status == STOPPED_FOR_REQUEST}

    def _blockers(self, env, start, asked, move) -> Optional[List[str]]:
        """Evaluator side: what the body would have touched one check further along a move that was cut."""
        if self.body_clear is not live_body_clear:
            return None
        count = max(1, math.ceil(math.hypot(asked[0], asked[1]) / 0.04), math.ceil(abs(asked[2]) / 0.05))
        axis = max(range(3), key=lambda i: abs(asked[i]))
        f = (move[axis] / asked[axis] if asked[axis] else 0.0) + 1.0 / count
        (x, y, yaw), c, s = start, math.cos(start[2]), math.sin(start[2])
        try:
            hit = live_body_blockers(env, x + f * (c * asked[0] - s * asked[1]), y + f * (s * asked[0] + c * asked[1]),
                                     yaw + f * asked[2], [*carried_paths(env), *self.touching])
        except Exception:
            return None
        return sorted({path.rstrip("/").rsplit("/", 2)[-2] + "/" + path.rsplit("/", 1)[-1] if path.count("/") > 1 else path
                       for path in hit})[:6]

    def _open_leg(self, env, entity, room, said) -> None:
        self._heading = (entity, room)
        stated = entity is not None or room is not None
        self.leg = {"attempt": None, "model": "direct", "instruction": said,
                    "kind": "room" if room is not None else "thing" if entity is not None else "unstated",
                    "start": [round(float(v), 3) for v in env._base_pose()], "steps": 0, "motion_steps": 0,
                    "travel_m": 0.0, "calls": [], "ok": False, "reason": "path_blocked", "arrived_at_call": None,
                    "start_time": float(env.elapsed_s)}
        self.leg["path"] = [self.leg["start"][:2]]
        if stated:
            self.attempts += 1
            self.leg["attempt"] = self.attempts
            try:
                self.leg["start_distance_m"] = self._arrival(env, entity, room)[1]
            except Exception:
                self.leg["start_distance_m"] = None
            self.leg["reference"] = self._reference(env, entity, room)

    def close_leg(self, env) -> None:
        """The agent has stopped driving towards what it named (another tool, another target, the
        end): the leg is judged where the base now stands, by the navigation models' arrival rule,
        and its row is written. Legs with no stated target have rows in drive.jsonl only."""
        leg, (entity, room) = self.leg, self._heading
        self.leg, self._heading = None, (None, None)
        if leg is None or leg["attempt"] is None:
            return
        try:
            arrived, distance = self._arrival(env, entity, room)
            leg.update(ok=bool(arrived), reason=None if arrived else "path_blocked", distance_m=distance,
                       detail="arrived" if arrived else "the agent stopped short of the goal")
        except Exception as exc:
            leg.update(distance_m=None, detail=f"stop check failed: {type(exc).__name__}: {exc}")
        leg["sim_s"] = float(env.elapsed_s) - leg.pop("start_time")
        leg["end"] = [round(float(v), 3) for v in env._base_pose()]
        leg["heading_error_rad"] = round(self.facing, 3) if entity is not None and self.facing is not None else None
        self.last_detail = json.dumps(leg, default=str)
        self._write("navigation.jsonl", leg)
        print("[direct] " + self.last_detail, flush=True)

    def _write(self, name: str, row: Dict[str, Any]) -> None:
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with (self.out_dir / name).open("a") as log:
                log.write(json.dumps(row, default=str) + "\n")


class DirectManipulator(Manipulator):
    """The hand moved by the agent, one step per call; a hold is measured as a model's is."""
    direct = True               # `PlanningSession.pick` stays assisted (evaluator replays); the agent has `move_hand`
    then_assisted = False

    def __init__(self, out_dir=None, *, ready: str = "inspect") -> None:
        self.ready = ready
        self.config = {"control_hz": CONTROL_HZ}     # the rate the manipulation models' hold is counted at
        self.out = Path(out_dir) if out_dir is not None else None
        self.calls = 0                      # times the hand was brought out
        self.out_hand = False               # the hand is out in front and its fingers touch things
        self.closed = False                 # the gripper as last commanded
        self.last: Dict[str, Any] = {}
        self._lay: Dict[str, float] = {}    # how high each thing lay when the fingers were last off it
        self._lifted: Dict[str, int] = {}   # control steps running for which a thing has been held and lifted
        self._contact = contextlib.ExitStack()

    # ------------------------------------------------------------- the simulator side
    def fingers(self, env: Any) -> Dict[str, Any]:
        """Evaluator side: what the physical grasp manager measures at the fingers: the thing it
        reports held (force on both fingers in two contact frames), and what each thing is touched by."""
        state = env._physical_gripper().get_state()
        forces = state.get("contact_forces_n") or {}
        return {"held": state.get("held_object_id"),
                "touching": {thing: sum(1 for f in (per or {}).values() if f > 0) for thing, per in forces.items()}}

    def height(self, env: Any, internal: str) -> float:
        return float(env.ctx.registry.position(internal)[2])

    def things(self, env: Any) -> List[str]:
        return list(env.ctx.grasp.registry.pickable_ids())

    def joints(self, env: Any) -> List[float]:
        """The arm's measured joint angles."""
        state = env.ctx.robot.joint_state()
        return [float(state[name]) for name in ARM]

    def pose(self, env: Any, q: Sequence[float]) -> Any:
        """The hand (4x4: its orientation, and the fingertips' position) in the frame of the robot's
        base (x forward, y left, z up) for arm joint angles `q`: the arm's own kinematics."""
        import numpy as np
        return np.asarray(env.adapter.tool_in_base(np.asarray(q, dtype=float)), dtype=float)

    def solve(self, env: Any, position: Any, rotation: Any, q0: Sequence[float]) -> Tuple[List[float], bool]:
        """Joint angles that put the hand there, from `q0`, and whether the arm may go there: the
        solver the simulator's own Cartesian mode uses, with its settings, and HAND_SLACK."""
        import numpy as np
        arm = env.adapter._arm
        q, ok, _position_error, _rotation_error = arm.ik(
            position, rotation, q0=q0, posture=q0, iterations=40, tol_pos=0.001, tol_rot=0.01, stall=8)
        if ok:
            slack = lambda joints: float(np.linalg.svd(arm.jacobian(np.asarray(joints, dtype=float)), compute_uv=False)[-1])
            ok = slack(q) >= HAND_SLACK or slack(q) >= slack(q0)
        return [float(v) for v in q], bool(ok)

    def hand(self, env: Any) -> List[float]:
        """Where the fingertips are in the robot's own frame, from the arm's measured joint angles alone."""
        return [float(v) for v in self.pose(env, self.joints(env))[:3, 3]]

    # ------------------------------------------------------------- one step of the hand
    def bring_out(self, session: Any) -> None:
        """From the folded arm: the hand out in front, pointing down, gripper open, the head looking
        down at it; the fingers now touch the things they could pick up (as in a model's attempt)."""
        env = session.env
        self.calls += 1
        self.last = {"call": self.calls, "model": "direct", "instruction": None, "target": None, "ready": self.ready,
                     "start_time": round(float(env.elapsed_s), 2), "calls": 0, "steps": 0, "picked": False,
                     "most_fingers_touching": 0, "steps_held": 0, "most_lift_m": 0.0, "wall_start": time.time()}
        session._step({"gripper": 1.0}, capture="state")
        session._move_joints({**READY[self.ready], "head_pan": READY_HEAD[0], "head_tilt": READY_HEAD[1]}, READY_SETTLE_S)
        session._head = tuple(math.degrees(v) for v in READY_HEAD)
        self._contact.enter_context(self.finger_contact(env))
        self.out_hand, self.closed, self._lifted = True, False, {}
        self._q = [float(READY[self.ready][name]) for name in ARM]      # where the arm is sent, and so the hand
        self._goal = self.pose(env, self._q)

    def move_hand(self, session: Any, dx: float, dy: float, dz: float, closed: bool, turn: float = 0.0
                  ) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
        """Move the hand by (dx, dy, dz) metres in the robot's frame and `turn` rad about the
        vertical, in a straight line at HAND_SPEED_M_S with its orientation otherwise kept, then
        open or close the gripper. The step is taken from where the hand was last sent, so steps
        add up. It ends early where the arm cannot go further (`out_of_reach`), and where the hand
        comes to rest short of where it was sent because something holds it up (`action_failed`).
        Returns (the thing now measured held and lifted, or None; what the agent is told of its
        hand; why the step was not completed, or None)."""
        import numpy as np
        env = session.env
        if not self.out_hand:
            self.bring_out(session)
        record = self.last
        record["calls"] += 1
        fingers = self.fingers(env)
        for thing in self.things(env):
            if not fingers["touching"].get(thing) and fingers["held"] != thing:
                self._lay[thing] = self.height(env, thing)
        before, picked, why = self.hand(env), None, None
        period = 1.0 / float(env.config.control_hz)
        steps = max(1, math.ceil(max(abs(dx), abs(dy), abs(dz)) / (HAND_SPEED_M_S * period)),
                    math.ceil(abs(turn) / (HAND_TURN_RAD_S * period)))
        moving = any(abs(v) > 1e-9 for v in (dx, dy, dz, turn))
        start = self._goal.copy()
        for i in range(1, steps + 1 if moving else 0):
            f = i / steps
            c, s = math.cos(f * turn), math.sin(f * turn)
            goal = start.copy()
            goal[:3, 3] = start[:3, 3] + f * np.array([dx, dy, dz])
            goal[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ start[:3, :3]
            q, ok = self.solve(env, goal[:3, 3], goal[:3, :3], self._q)
            if not ok:
                why = "out_of_reach"                                # the arm stays where it was last sent
                break
            self._q, self._goal = q, goal
            picked = self._control_step(session, {"joints": dict(zip(ARM, q))})
            if picked or env.episode_over is not None:
                break
        last, waited = self.hand(env), 0.0
        while moving and not picked and waited < HAND_SETTLE_S and env.episode_over is None:
            picked = self._control_step(session, WAIT_ROW)          # the arm comes to rest where it was sent
            now, waited = self.hand(env), waited + period
            if math.dist(now, last) < HAND_STILL_M:
                break
            last = now
        if moving and not picked and env.episode_over is None and math.dist(self.hand(env), self._goal[:3, 3]) > HAND_OFF_M:
            # Something holds the hand up (a table top under the fingers): it is sent no further than
            # where it is, so that it stops pressing, and the next step starts from there.
            self._q = self.joints(env)
            self._goal = self.pose(env, self._q)
            picked = self._control_step(session, {"joints": dict(zip(ARM, self._q))})
            why = why or "action_failed"
        if not picked and closed != self.closed and env.episode_over is None:
            self.closed = closed
            picked = self._control_step(session, {"gripper": 0.0 if closed else 1.0})
            for _ in range(int(round(GRIPPER_S / period))):
                if picked or env.episode_over is not None:
                    break
                picked = self._control_step(session, WAIT_ROW)
        if env.episode_over is None:
            session._step(WAIT_ROW, capture="full")                 # the views after the step
        after = self.hand(env)
        told: Dict[str, Any] = {"x_m": round(after[0], 3), "y_m": round(after[1], 3), "z_m": round(after[2], 3),
                                "moved_m": [round(a - b, 3) for a, b in zip(after, before)],
                                "gripper": "closed" if self.closed else "open"}
        opening = self._opening(session)
        if opening is not None:
            told["opening"] = opening
        record["stopped_short"] = record.get("stopped_short", 0) + int(why is not None)
        return picked, told, why

    def _control_step(self, session: Any, row: Dict[str, Any]) -> Optional[str]:
        """One control step, then the measurement of a hold: the thing the fingers hold by contact
        on both, risen LIFT_M from where it lay, for HOLD_STEPS control steps running."""
        env, record = session.env, self.last
        session._step(row, capture="state")
        record["steps"] += 1
        fingers = self.fingers(env)
        record["most_fingers_touching"] = max([record["most_fingers_touching"], *fingers["touching"].values()])
        held = fingers["held"]
        if held is None:
            self._lifted = {}
            return None
        lift = self.height(env, held) - self._lay.setdefault(held, self.height(env, held))
        record["steps_held"] += 1
        record["most_lift_m"] = round(max(record["most_lift_m"], lift), 3)
        self._lifted = {held: self._lifted.get(held, 0) + 1} if lift >= LIFT_M else {}
        return held if self._lifted.get(held, 0) >= HOLD_STEPS else None

    @staticmethod
    def _opening(session: Any) -> Optional[float]:
        """How far the fingers are apart, 0 closed .. 1 open, as the robot itself measures it."""
        names, values = list(session._obs.get("proprio_names") or ()), session._obs.get("proprio")
        if "gripper_open" not in names or values is None:
            return None
        return round(min(1.0, max(0.0, float(values[names.index("gripper_open")]))), 2)

    def picked(self, session: Any, internal: str) -> None:
        """A hold has been measured: the fingers stop touching through the filter the assisted mode
        keeps, and the row says so. The session then hands the thing to the assisted grasp."""
        self._contact.close()
        self.out_hand = False
        self.last.update(picked=True, target=internal, why="measured held and lifted")
        self._close_row(session)

    def stow(self, session: Any, move: bool = True) -> None:
        """Another tool follows: the gripper opens, the arm folds for travel, the fingers pass
        through things again as the assisted mode has them, and the row is written."""
        if not self.out_hand:
            return
        self._contact.close()
        self.out_hand, self.closed = False, False
        if move and session.env.episode_over is None:
            session._step({"gripper": 1.0}, capture="state")
            session._move_joints(dict(TRAVEL_ARM), TRAVEL_SETTLE_S)
            session._folded = True                  # a `drive` that follows need not fold it again
        self.last.update(why="the agent moved on" if move and session.env.episode_over is None else "the episode ended")
        self._close_row(session)
        self.write()

    def _close_row(self, session: Any) -> None:
        self.last.update(error=None, sim_s=round(float(session.env.elapsed_s) - self.last["start_time"], 2),
                         wall_s=round(time.time() - self.last.pop("wall_start"), 1))
