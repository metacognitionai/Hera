"""A manipulation model behind the manipulation skills: HERA_MANIPULATOR=pi05 (the `pi05_droid` checkpoint),
cosmos3 (`Cosmos3-Edge-Policy-DROID`, `hera_eval/models/manipulation/cosmos3.py`) or gr00t (`GR00T-N1.7-DROID`, `hera_eval/models/manipulation/gr00t.py`).

The attempt is one loop for every model and every skill (`Manipulator.attempt`): the start posture, the
budget and the row that is logged are the same. A `Model` holds what differs between models: what the
server is sent, how its reply becomes control rows, how many steps of a predicted chunk are executed, and
the action mode. A rule (`Pick`, `Place`, `Operate`) holds what differs between skills: how the hand
starts, and how the simulator measures success. This file holds the loop, the rules and pi0.5's `Model`.

HERA_MANIPULATOR_SKILLS names the skills handed to the model, separated by commas (default `pick`, as
before; `all` is pick, place, open, close, turn_on, turn_off). Every other skill stays a primitive.

The model is given one sentence built by a fixed rule from public category names (`sentence`: "pick up
the mug", "put the mug on the desk next to the chair", "open the fridge", "turn off the cooktop"), its
camera images and the arm's joint and gripper positions; nothing else (no pose of anything, no other
names, no task text). The base already stands where the primitive stands for that call, the arm is
brought to the start posture, and the model then moves the arm and fingers: it is asked again after
every `prefix_steps` control steps. The attempt ends when the rule measures success, or when the
model's `max_inferences` are used up (max_inferences * prefix_steps / CONTROL_HZ = ATTEMPT_S, 40 s of
simulated time).

Success is measured in the simulator, never taken from the model. One rule per skill:

* pick: the physical grasp manager reports the thing held by contact on both fingers, and it has risen
  LIFT_M (3 cm) from where it lay, for HOLD_STEPS (5) control steps running. For the attempt the fingers
  are made to touch the things they could pick up, which the assisted mode otherwise lets them pass
  through. A measured hold is handed over: the assisted grasp takes the thing the fingers hold.
* place: the thing starts in the hand as the call before left it, carried by the primitive's attachment,
  with the fingers closed. It is let go (the attachment is removed, the scenario's `release`) at the first
  executed control row in which the model commands the gripper open, and falls from there; the model is
  not asked again. After it has come to rest (`PlanningSession._let_rest`: moved less than 2 mm in a
  quarter of a second for 1 s, at most 10 s) with the hand open, `placed` decides, on the placement
  service's own geometry of the target the call names (the target id `PlanningSession._place_command`
  gives the primitive):
    - a container the simulator tracks members of: `containers.resting_inside(target, thing)`, the
      check the placement service itself uses for such a target;
    - a surface (a table top, a shelf board): the centre of the thing's bounding box is inside the
      surface polygon and its bottom is within ON_TOLERANCE_M (6 cm) of the surface height, the rule
      `PlanningSession._support_of` tells an agent "on" by; the floor: its bottom is within the same
      6 cm of the floor the robot stands on;
    - a cavity (a blender jar, a basin): the centre is inside one of the target's interior boxes;
    - any other thing (a pan, a bowl, a candle): the centre is within the target's bounding box in
      plan, 3 cm of margin, and the bottom is between the target's bottom and 20 cm above its top
      (the bounds `hera_eval.reference.conversion.resolve_spot` reads "on" by, widened down to the bottom so that
      lying in a bowl counts);
    - and, when the call names a thing to be next to: the gap in plan between the two bounding boxes is
      at most BESIDE_WITHIN_M (1.2 m), the distance within which the primitive itself looks for a
      spot beside a thing (`direct_placement.BESIDE_WITHIN_M`).
  A thing still in the hand when the budget is used up is a failed attempt. While the thing is
  attached the fingers do not touch it (the attachment holds it, not friction).
* open, close: the door, drawer or lid reads `open` (for close: `closed`) by `ApplianceRegistry.state`,
  the reading `PlanningSession._part_is` uses, for HOLD_STEPS control steps running. The joint is a
  physical articulation with collision shapes; in the assisted mode a drive holds it at its commanded
  position. For the attempt that drive is replaced by the passive drive the asset was authored with
  (no stiffness unless the asset has a spring), so only contact with the robot moves the joint; the
  drive is put back afterwards, holding the new state after a success and the old one after a failure.
* turn_on, turn_off: the same reading on the switch's joint (a burner knob, a push button): `open` is
  on, `closed` is off.

HERA_MANIPULATOR_PAIRS=1 measures complete pick-and-place instructions instead, in a reference replay
(`hera_eval/reference/replay.py`). A pick whose set-down the reference does from the same stance
(`hera_eval.reference.conversion.same_stance_pairs`) is given to the model as one attempt, `pick_and_place`: the
base at the pick's stance, the arm at the start posture, the hand empty and open, the thing where it
lies, the set-down's sentence ("put the mug in the coffee machine"), and twice the budget (80 s). The
pick is measured as above; at the measured hold the primitive's attachment takes the thing (the fingers
no longer touch it), and it is let go at the first executed control row after that in which the model
commands the gripper open. Success is the set-down's: let go after a measured hold, and resting where
the place call says (`placed`) with the hand open. The row also says how far the pick got (`reached`:
nothing, touched, held, picked, released), how far the thing fell (`fall_m`) and whether it was already
where the call says before the attempt (`there_at_start`). Afterwards the primitive completes the pick
and, at its own call, the set-down. Under this switch no other call is given to the model.

An attempt on a mechanism is void, not failed, when it cannot be judged: the mechanism already reads the
wanted state, or it moves by itself once its drive is passive (PASSIVE_DRIFT of its travel within
PASSIVE_WAIT_S). Void attempts are logged with `void` and left out of the counts.

HERA_MANIPULATOR_CAMERAS chooses the exterior view. `head` (the default, as before) gives every model
the head camera in each exterior place. `droid` gives it DROID's layout: two third-person cameras fixed
to the robot left and right of the workspace (`hera_eval/models/manipulation/exterior.py`) and the wrist camera; a model
gets the views its checkpoint was trained with (`Model.exteriors`: pi0.5 and GR00T the left one,
Cosmos3 both).

HERA_MANIPULATOR_READY chooses the posture the arm starts from: `droid` (the default) is where DROID
episodes start, which on this robot leaves the hand at about 0.7 m, below a counter top; `inspect`
is the session's own raised posture (`INSPECTION_LIFT`, the hand at about 1.05 m). Either is one
posture for every thing.

HERA_MANIPULATOR_URL is the policy server (OpenPI websocket protocol; default ws://127.0.0.1:8000).
HERA_MANIPULATOR_THEN=assisted is for measuring the model call by call: after the attempt the
primitive completes the call (after a set-down attempt it first takes the thing up again from where it
came to rest), so that the episode goes on and every call in it is attempted.
Every attempt is one row of `manipulation.jsonl` beside `actions.jsonl` (evaluator side), with
the images the model was sent in `manipulation_images/`. The settings are also read under
their first names, HERA_PI05_READY, HERA_PI05_URL and HERA_PI05_THEN, whichever model is chosen.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

from hera_eval.interface.session import INSPECTION_LIFT, ON_TOLERANCE_M, _inside

ARM = tuple(f"panda_joint{i}" for i in range(1, 8))
# Where DROID episodes start (droid/franka/robot.py reset_joints): the hand in front, pointing down.
READY_ARM = dict(zip(ARM, (0.0, -0.628, 0.0, -2.513, 0.0, 1.885, 0.0)))
READY = {"droid": READY_ARM, "inspect": INSPECTION_LIFT}
READY_HEAD = (0.0, -0.8)        # (pan, tilt) rad: down at what is in front, the same for every thing
READY_SETTLE_S = 8.0            # longest wait for the arm to reach the ready posture
CONTROL_HZ = 15.0               # DROID's control rate; the episode runs at it
ATTEMPT_S = 40.0                # simulated time one attempt may take, for every model
JOINT_STEP_RAD = 0.2            # DROID: a normalised joint velocity of 1 is this much in one control step
IMAGE_SIZE = (224, 224)
PREFIX_STEPS = 8                # control steps executed of each predicted chunk before asking again
MAX_INFERENCES = 75             # 600 control steps, 40 s of simulated time
LIFT_M = 0.03                   # held, and risen this far from where it lay ...
HOLD_STEPS = 5                  # ... for this many control steps running: picked up (and: a mechanism reads its new state)
REPLY_TIMEOUT_S = 120.0         # one inference (the first compiles the model)
SKILLS = ("pick", "place", "open", "close", "turn_on", "turn_off")
CAMERAS = ("head", "droid")
PASSIVE_WAIT_S = 1.0            # a mechanism without its drive is watched this long before the model starts ...
PASSIVE_DRIFT = 0.02            # ... and must not move more than this fraction of its travel by itself
# The passive drive of a joint whose asset does not carry one (the fridge door's and the drawer's of
# simulator/scripts/build_batch1_appliances.py): no stiffness, a little damping.
PASSIVE = {"angular": {"stiffness": 0.0, "damping": 0.05, "max_force": 40.0},
           "linear": {"stiffness": 0.0, "damping": 5.0, "max_force": 9.0}}
INSIDE_MARGIN_M = 0.03          # `placed`, a thing without a surface or a cavity: the centre this far outside its box still counts
ABOVE_TOP_M = 0.2               # ... and the bottom at most this far above its top
EXTERIOR_1, EXTERIOR_2, WRIST = ("observation/exterior_image_1_left", "observation/exterior_image_2_left",
                                 "observation/wrist_image_left")


@dataclass(frozen=True)
class Model:
    """What differs between the manipulation models. The attempt itself does not."""
    name: str                                   # the value of HERA_MANIPULATOR
    config: Mapping[str, Any]                   # what the environment has to be built with
    action_mode: str                            # the environment's action mode during an attempt
    request: Callable[..., Dict[str, Any]]      # (observation, instruction, resize) -> what the server is sent
    rows: Callable[[Mapping[str, Any]], List[Dict[str, Any]]]   # the reply -> the control rows that are executed
    prefix_steps: int                           # control steps executed of each predicted chunk
    image_size: Tuple[int, int]                 # (height, width) every image is brought to
    views: Tuple[Tuple[str, str], ...]          # the images kept of each request: (name, key in the request)
    exteriors: int = 1                          # exterior views its checkpoint takes: 1 (the left one) or 2
    exterior_size: Tuple[int, int] = (640, 360)  # (width, height) the exterior cameras are rendered at for it

    @property
    def max_inferences(self) -> int:
        return int(ATTEMPT_S * CONTROL_HZ) // self.prefix_steps


def models() -> Dict[str, Model]:
    from hera_eval.models.manipulation.cosmos3 import COSMOS3
    from hera_eval.models.manipulation.pi05 import PI05
    from hera_eval.models.manipulation.gr00t import GR00T
    return {model.name: model for model in (PI05, COSMOS3, GR00T)}


def make_manipulator(out_dir=None) -> Optional["Manipulator"]:
    """The switch, read where the session is built. Importing this loads no simulator module."""
    backend = os.environ.get("HERA_MANIPULATOR", "assisted")
    if backend == "assisted":
        return None
    setting = lambda name, default: os.environ.get(f"HERA_MANIPULATOR_{name}") or os.environ.get(f"HERA_PI05_{name}", default)
    if backend == "direct":                     # the agent moves the hand itself (`hera_eval/models/direct.py`)
        from hera_eval.models.direct import DirectManipulator
        ready = setting("READY", "inspect")
        if ready not in READY:
            raise ValueError("HERA_MANIPULATOR_READY must be droid or inspect")
        return DirectManipulator(out_dir, ready=ready)
    if backend not in models():
        raise ValueError(f"HERA_MANIPULATOR must be assisted, direct, {' or '.join(models())}")
    then, ready, cameras = setting("THEN", ""), setting("READY", "droid"), setting("CAMERAS", "head")
    skills = tuple(s for s in setting("SKILLS", "pick").replace("all", ",".join(SKILLS)).split(",") if s)
    pairs = setting("PAIRS", "") not in ("", "0")
    if then not in ("", "assisted"):
        raise ValueError("HERA_MANIPULATOR_THEN must be assisted or unset")
    if ready not in READY:
        raise ValueError("HERA_MANIPULATOR_READY must be droid or inspect")
    if cameras not in CAMERAS:
        raise ValueError("HERA_MANIPULATOR_CAMERAS must be head or droid")
    if not skills or any(skill not in SKILLS for skill in skills):
        raise ValueError(f"HERA_MANIPULATOR_SKILLS must be all, or of {', '.join(SKILLS)}")
    return Manipulator(setting("URL", "ws://127.0.0.1:8000"), out_dir, then_assisted=then == "assisted", ready=ready,
                       model=models()[backend], skills=() if pairs else skills, cameras=cameras, pairs=pairs)


def words(category: Optional[str]) -> str:
    """A public category name as it is said: "pill_bottle" -> "pill bottle"; a person's tag in front
    of a piece of furniture ("p1_desk") is not said."""
    return re.sub(r"^p\d+_", "", str(category or "thing")).replace("_", " ")


def sentence(skill: str, thing: Optional[str], *, onto: Optional[str] = None, relation: str = "on",
             next_to: Optional[str] = None) -> str:
    """The one sentence a model is given for a call, from public category names only. `thing` is what
    is picked up, set down or worked; `onto` and `relation` say where a set-down goes."""
    if skill == "pick":
        return f"pick up the {words(thing)}"
    if skill == "place":
        beside = "" if next_to is None else f" next to the {words(next_to)}"
        return f"put the {words(thing)} {'in' if relation == 'in' else 'on'} the {words(onto)}{beside}"
    verb = {"open": "open", "close": "close", "turn_on": "turn on", "turn_off": "turn off"}[skill]
    return f"{verb} the {words(thing)}"


def instruction_for(category: str) -> str:
    return sentence("pick", category)


# ----------------------------------------------------------------------------------------- the rules
class Pick:
    """A pick: both fingers hold the thing and it has risen, for several control steps running."""
    gripper = 1.0                                   # the hand starts open

    def __init__(self, manipulator: "Manipulator", session: Any, internal: str) -> None:
        self.m, self.session, self.env, self.internal = manipulator, session, session.env, internal
        self.lifted = 0

    def start(self, record: Dict[str, Any]) -> None:
        self.lay = self.m.measure(self.env, self.internal)
        record.update(picked=False, start_distance_m=round(self.lay["distance"], 3),
                      least_distance_m=round(self.lay["distance"], 3), most_fingers_touching=0, steps_held=0, most_lift_m=0.0)

    def during(self):
        return self.m.finger_contact(self.env)

    def settle(self, record: Dict[str, Any]) -> Optional[str]:
        return None

    def after(self, record: Dict[str, Any], row: Mapping[str, Any]) -> Optional[Tuple[bool, str]]:
        now = self.m.measure(self.env, self.internal)
        lift = now["z"] - self.lay["z"]
        record["least_distance_m"] = round(min(record["least_distance_m"], now["distance"]), 3)
        record["most_fingers_touching"] = max(record["most_fingers_touching"], now["fingers"])
        record["steps_held"] += int(now["held"])
        record["most_lift_m"] = round(max(record["most_lift_m"], lift), 3)
        self.lifted = self.lifted + 1 if now["held"] and lift >= LIFT_M else 0
        return (True, "measured held and lifted") if self.lifted >= HOLD_STEPS else None

    def finish(self, record: Dict[str, Any], outcome: Optional[Tuple[bool, str]]) -> Optional[Tuple[bool, str]]:
        record["picked"] = bool(outcome and outcome[0])
        return outcome


class Place:
    """A set-down: the model opens the gripper, the thing falls, and where it rests is judged."""
    gripper = 0.0                                   # the hand starts closed, as a hand that carries something is

    def __init__(self, manipulator: "Manipulator", session: Any, internal: str, held: str, relation: str,
                 beside: Optional[str]) -> None:
        self.m, self.session, self.env = manipulator, session, session.env
        self.internal, self.held, self.relation, self.beside = internal, held, relation, beside

    def _in_hand(self) -> bool:
        return getattr(self.env.ctx.grasp, "held_object_id", None) == self.held

    def _where(self) -> List[float]:
        return [round(float(v), 3) for v in self.env.ctx.registry.position(self.held)]

    def start(self, record: Dict[str, Any]) -> None:
        record.update(thing=self.held, relation=self.relation, next_to=self.beside, released=False, release_step=None,
                      released_at=None, rests_at=None, placed=None)

    @contextlib.contextmanager
    def during(self) -> Iterator[None]:
        before = getattr(self.session, "_releasing", False)
        self.session._releasing = True              # letting go is the point: not a drop
        try:
            yield
        finally:
            self.session._releasing = before

    def settle(self, record: Dict[str, Any]) -> Optional[str]:
        return None if self._in_hand() else "the thing was not in the hand"

    def after(self, record: Dict[str, Any], row: Mapping[str, Any]) -> Optional[Tuple[bool, str]]:
        if self._in_hand() and row.get("gripper") != 1.0:
            return None
        why = "the model opened the gripper"
        if self._in_hand():
            record["released_at"] = self._where()
            ack = self.session._command({"type": "release"})
            if self._in_hand():                     # the scenario refused: the attachment is taken off directly
                self.env.ctx.grasp.release(tag="model_release")
                record["release_detail"] = self.session._text(ack).strip() or None
        else:
            why = "the thing left the hand"
        record.update(released=True, release_step=record["steps"])
        return (False, why)                         # decided in `finish`, once the thing has come to rest

    def finish(self, record: Dict[str, Any], outcome: Optional[Tuple[bool, str]]) -> Optional[Tuple[bool, str]]:
        if not record["released"] or self.env.episode_over is not None:
            return outcome
        self.session._step({"gripper": 1.0}, capture="state")
        self.session._let_rest(self.held)
        record["rests_at"] = self._where()
        try:
            ok, record["placed"] = placed(self.session, self.held, self.internal, self.relation, self.beside)
        except Exception as failure:                # the geometry could not be read: not a success, and said so
            ok, record["placed"] = False, {"judge_error": f"{type(failure).__name__}: {failure}"}
        return (ok, outcome[1] + ("; it rests where the call says" if ok else "; it does not rest where the call says"))


class PickAndPlace:
    """One complete pick and place (HERA_MANIPULATOR_PAIRS): the pick's start and measurement; at the
    measured hold the primitive's attachment takes the thing; from there the set-down's rule."""
    gripper = 1.0                                   # the hand starts open and empty
    budget = 2                                      # two calls in one attempt: twice the inferences

    def __init__(self, manipulator: "Manipulator", session: Any, thing: str, internal: str, relation: str,
                 beside: Optional[str]) -> None:
        self.session, self.thing = session, thing
        self.pick = Pick(manipulator, session, thing)
        self.place = Place(manipulator, session, internal, thing, relation, beside)
        self.contact = contextlib.ExitStack()       # the fingers touch things until the attachment holds one

    def start(self, record: Dict[str, Any]) -> None:
        self.pick.start(record)
        self.place.start(record)
        try:                                        # a thing that is there already says nothing by being there
            there = placed(self.session, self.thing, self.place.internal, self.place.relation, self.place.beside)[0]
        except Exception:
            there = None
        record.update(reached="nothing", pick_step=None, hand_over_ok=None, fall_m=None, there_at_start=there)

    @contextlib.contextmanager
    def during(self) -> Iterator[None]:
        with self.place.during(), self.contact:
            self.contact.enter_context(self.pick.during())
            yield

    def settle(self, record: Dict[str, Any]) -> Optional[str]:
        return None

    def after(self, record: Dict[str, Any], row: Mapping[str, Any]) -> Optional[Tuple[bool, str]]:
        if record["picked"]:
            outcome = self.place.after(record, row)
            if outcome is not None:
                record["reached"] = "released"
            return outcome
        outcome = self.pick.after(record, row)
        record["reached"] = "held" if record["steps_held"] else "touched" if record["most_fingers_touching"] else "nothing"
        if outcome is None:
            return None
        record.update(picked=True, reached="picked", pick_step=record["steps"])
        self.contact.close()                        # from here the attachment holds it, not friction
        ack = self.session._command({"type": "grasp", "object_id": self.thing})
        record["hand_over_ok"] = bool(ack.get("ok")) and self.place._in_hand()
        if not record["hand_over_ok"]:
            record["hand_over_detail"] = self.session._text(ack).strip() or None
            return (False, "measured held and lifted, but the attachment did not take it")
        return None

    def finish(self, record: Dict[str, Any], outcome: Optional[Tuple[bool, str]]) -> Optional[Tuple[bool, str]]:
        if not record["released"]:
            return outcome                          # never picked up, or still in the hand: not a set-down
        outcome = self.place.finish(record, outcome)
        if record.get("released_at") and record.get("rests_at"):
            record["fall_m"] = round(record["released_at"][2] - record["rests_at"][2], 3)
        return outcome


def placed(session: Any, held: str, internal: str, relation: str, beside: Optional[str]) -> Tuple[bool, Dict[str, Any]]:
    """Whether a thing that has been let go rests where a `place` call says (module docstring), and
    what was measured."""
    import numpy as np
    from evaluation_benchmarks.scenario.explicit_placement import gap_xy
    from hera_eval.reference.conversion import placement_service
    service = placement_service(session.env)
    service._bbox_cache = None                      # bounds as they are now
    low, high = (np.asarray(v, dtype=float) for v in service._bounds(held))
    centre, bottom = (low + high) / 2, float(low[2])
    targets = ["floor"] if internal == "floor" else [session._place_command(internal, relation, beside)["target_id"]]
    surfaces = service._surfaces()
    interiors = dict(service._interiors(include_static=False))
    interiors.update(service._static_interiors())
    containers = getattr(service.world, "containers", None)
    found: Dict[str, Any] = {"target": targets[0], "rule": None, "there": False,
                             "centre": [round(float(v), 3) for v in centre], "bottom_z": round(bottom, 3)}
    for target in targets:
        if target == "floor":                       # one floor for the agent: the one the robot stands on
            from evaluation_benchmarks.runtime_api import operable_area
            floor = float(operable_area().robot_arm_base(session.env.ctx.robot)[1])
            found.update(rule="floor", surface_z=round(floor, 3))
            there = abs(bottom - floor) <= ON_TOLERANCE_M
        elif containers is not None and containers.is_container(target):
            found["rule"], there = "container", bool(containers.resting_inside(target, held))
        elif target in surfaces:
            g = surfaces[target]
            polygon = [(float(p[0]), float(p[1])) for p in g["poly"]]
            found.update(rule="surface", surface_z=round(float(g["z"]), 3))
            there = _inside(polygon, float(centre[0]), float(centre[1])) and abs(bottom - float(g["z"])) <= ON_TOLERANCE_M
        elif interiors.get(target):
            found["rule"] = "cavity"
            there = any(all(float(g["world_low"][i]) <= centre[i] <= float(g["world_high"][i]) for i in range(3))
                        for g in interiors[target])
        else:
            a, b = (np.asarray(v, dtype=float) for v in service._bounds(target))
            found["rule"] = "bounds"
            there = bool(all(a[i] - INSIDE_MARGIN_M <= centre[i] <= b[i] + INSIDE_MARGIN_M for i in range(2))
                         and a[2] <= bottom <= b[2] + ABOVE_TOP_M)
        if there:
            found.update(there=True, target=target)
            break
    ok = bool(found["there"])
    if beside is not None:
        from evaluation_benchmarks.scenario.direct_placement import BESIDE_WITHIN_M, _beside_box
        box = _beside_box(service, beside)
        gap = None if box is None else float(gap_xy((low, high), box))
        found.update(beside_gap_m=None if gap is None else round(gap, 3), beside=gap is not None and gap <= BESIDE_WITHIN_M)
        ok = ok and bool(found["beside"])
    return ok, found


class Operate:
    """A door, a drawer, a lid or a switch: its joint reads the wanted state for several control steps."""
    gripper = 1.0                                   # the hand starts open

    def __init__(self, manipulator: "Manipulator", session: Any, internal: str, want: str) -> None:
        self.m, self.session, self.env, self.internal, self.want = manipulator, session, session.env, internal, want
        self.reads, self.success = 0, False

    def _state(self) -> Tuple[str, float, float]:
        """(the reading, the joint position, how far it is towards the wanted state as a fraction of its travel)."""
        registry = self.env.ctx.appliances
        state, position = registry.state(self.internal)
        fraction = float(registry.get(self.internal).fraction(position))
        return state, float(position), fraction if self.want == "open" else 1.0 - fraction

    def start(self, record: Dict[str, Any]) -> None:
        state, position, progress = self._state()
        self.began = progress
        record.update(want=self.want, start_state=state, start_position=round(position, 4),
                      unit=self.env.ctx.appliances.get(self.internal).unit, end_state=state, end_position=round(position, 4),
                      most_progress=0.0, passive_drive=None)

    @contextlib.contextmanager
    def during(self) -> Iterator[None]:
        """For the attempt the joint has the passive drive of its asset; afterwards the operating
        drive holds it again: at the wanted state after a success, else where it was held before."""
        ctx = self.env.ctx
        obj, manager = ctx.appliances.get(self.internal), ctx.appliance_manager
        before = obj.target_state or obj.reset_state
        self.gains = passive_drive(ctx.stage, obj)
        manager._author_drive(obj, float(ctx.appliances.joint_position(self.internal)), gains=self.gains)
        try:
            yield
        finally:
            manager._author_drive(obj, obj.target_for(self.want if self.success else before))

    def settle(self, record: Dict[str, Any]) -> Optional[str]:
        record["passive_drive"] = dict(self.gains)
        if record["start_state"] == self.want:
            return f"it already reads {self.want}"
        self.session._idle(PASSIVE_WAIT_S)
        _state, _position, progress = self._state()
        record["passive_drift"] = round(progress - self.began, 4)
        if abs(progress - self.began) > PASSIVE_DRIFT:
            return "it moves by itself without its drive"
        self.began = progress
        return None

    def after(self, record: Dict[str, Any], row: Mapping[str, Any]) -> Optional[Tuple[bool, str]]:
        state, position, progress = self._state()
        record.update(end_state=state, end_position=round(position, 4),
                      most_progress=round(max(record["most_progress"], progress - self.began), 4))
        self.reads = self.reads + 1 if state == self.want else 0
        if self.reads >= HOLD_STEPS:
            self.success = True
            return (True, f"measured {self.want}")
        return None

    def finish(self, record: Dict[str, Any], outcome: Optional[Tuple[bool, str]]) -> Optional[Tuple[bool, str]]:
        return outcome


def passive_drive(stage: Any, obj: Any) -> Dict[str, float]:
    """The drive a joint's asset was authored with (the strongest opinion outside the session layer,
    where the runtime writes its operating drive); PASSIVE where the asset carries none."""
    gains = dict(PASSIVE[obj.drive_type])
    prim = stage.GetPrimAtPath(obj.joint_path)
    for key, name in (("stiffness", "stiffness"), ("damping", "damping"), ("max_force", "maxForce")):
        attribute = prim.GetAttribute(f"drive:{obj.drive_type}:physics:{name}")
        for spec in (attribute.GetPropertyStack() if attribute else ()):
            if not spec.layer.anonymous and spec.HasDefaultValue():
                gains[key] = float(spec.default)
                break
    return gains


WANT = {"open": "open", "close": "closed", "turn_on": "open", "turn_off": "closed"}


class Manipulator:
    """The attempt, with one `Model` behind it."""
    def __init__(self, url: str, out_dir=None, *, then_assisted: bool = False, ready: str = "droid",
                 model: Optional[Model] = None, skills: Tuple[str, ...] = ("pick",), cameras: str = "head",
                 pairs: bool = False) -> None:
        model = model or models()["pi05"]
        self.url, self.then_assisted, self.ready, self.model = url, then_assisted, ready, model
        self.skills, self.cameras, self.pairs = tuple(skills), cameras, pairs
        self.config = dict(model.config)
        self.out = Path(out_dir) if out_dir is not None else None
        self.calls = 0
        self._exterior = None

    # ------------------------------------------------------------- the simulator side
    @contextlib.contextmanager
    def connection(self) -> Iterator[Any]:
        """`infer(request) -> response` on the policy server, with the image resizing it expects."""
        from evaluation_benchmarks.vla.policy_client import WebsocketPolicyClient, _to_uint8_rgb, resize_image
        with WebsocketPolicyClient(self.url, connect_timeout=30.0, request_timeout=REPLY_TIMEOUT_S) as client:
            yield client.infer, lambda image: resize_image(_to_uint8_rgb(image), self.model.image_size, "pad")

    @contextlib.contextmanager
    def finger_contact(self, env: Any) -> Iterator[None]:
        """For the attempt, the fingers touch the things they could pick up. The assisted mode
        filters those contacts out at all times, because its own grasp never closes the fingers."""
        from pxr import UsdPhysics
        # The runtime facade doesn't expose soft-body detection or USD session edits.
        from evaluation_benchmarks.manipulation.all_magic import soft_object
        from evaluation_benchmarks.manipulation.grasp import _session_edits
        grasp = env.ctx.grasp
        stage, registry = grasp._stage, grasp.registry
        filters = [UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath(registry.get(i).anchor_path())).GetFilteredPairsRel()
                   for i in registry.pickable_ids() if not soft_object(registry, i)]

        def filtered(targets) -> None:
            with _session_edits(stage):
                for relation in filters:
                    if relation:
                        relation.SetTargets(targets)
        filtered([])
        try:
            yield
        finally:
            filtered(grasp.idle_contact_targets())

    @contextlib.contextmanager
    def exterior(self, env: Any) -> Iterator[Any]:
        """The exterior cameras for the attempt (`droid`), switched on only while it runs; None for `head`."""
        if self.cameras != "droid":
            yield None
            return
        if self._exterior is None:
            from hera_eval.models.manipulation.exterior import ExteriorCameras
            self._exterior = ExteriorCameras(size=self.model.exterior_size)
        with self._exterior.on(env):
            yield self._exterior

    def observation(self, session: Any, exterior: Any) -> Mapping[str, Any]:
        """What a request is built from: the session's observation, with the exterior views in it."""
        obs = session._obs
        if exterior is None:
            return obs
        left, right = exterior.capture(session.env)
        return {**obs, "images": {**obs["images"], "exterior_1": left, "exterior_2": right}}

    def measure(self, env: Any, internal: str) -> Dict[str, Any]:
        """Evaluator side: what the physical grasp manager measures at the fingers, and where the
        thing is. `held` is its report of a hold: force on both fingers in two contact frames."""
        state = env._physical_gripper().get_state()
        forces = (state.get("contact_forces_n") or {}).get(internal) or {}
        tool = env.ctx.grasp.eef_position()
        return {"held": state.get("held_object_id") == internal, "fingers": sum(1 for f in forces.values() if f > 0),
                "z": float(env.ctx.registry.position(internal)[2]),
                "distance": float(env.ctx.registry.distance(internal, tool, "bbox"))}

    # ------------------------------------------------------------- the skills
    def runs(self, skill: str) -> bool:
        return skill in self.skills

    def pick(self, session: Any, internal: str, category: str, instruction: Optional[str] = None) -> bool:
        """The model tries to pick the thing up. True when it is measured held and lifted.
        `instruction`, here and below, is the sentence the caller wrote for the model (an agent's
        `instruction` argument); without one the model gets the fixed rule's (`sentence`)."""
        return self.attempt(session, "pick", internal, instruction or sentence("pick", category), Pick(self, session, internal),
                            by=instruction)

    def place(self, session: Any, internal: str, relation: str, beside: Optional[str], held: str, *,
              thing: Optional[str], onto: Optional[str], next_to: Optional[str] = None,
              instruction: Optional[str] = None) -> bool:
        """The model tries to set down what the hand carries. True when it rests where the call says."""
        return self.attempt(session, "place", internal,
                            instruction or sentence("place", thing, onto=onto, relation=relation, next_to=next_to),
                            Place(self, session, internal, held, relation, beside), by=instruction)

    def pick_and_place(self, session: Any, thing: str, internal: str, relation: str, beside: Optional[str], *,
                       category: Optional[str], onto: Optional[str], next_to: Optional[str] = None) -> bool:
        """The model tries to pick `thing` up and set it down where the place call says, in one attempt
        (HERA_MANIPULATOR_PAIRS). True when it let go of a measured hold and the thing rests there."""
        return self.attempt(session, "pick_and_place", internal,
                            sentence("place", category, onto=onto, relation=relation, next_to=next_to),
                            PickAndPlace(self, session, thing, internal, relation, beside))

    def operate(self, session: Any, skill: str, internal: str, category: str, instruction: Optional[str] = None) -> bool:
        """The model tries to open, close or switch a thing. True when its joint reads the new state."""
        return self.attempt(session, skill, internal, instruction or sentence(skill, category),
                            Operate(self, session, internal, WANT[skill]), by=instruction)

    # ------------------------------------------------------------- one attempt
    def attempt(self, session: Any, skill: str, internal: str, instruction: str, rule: Any, by: Optional[str] = None) -> bool:
        """One attempt at one call, the same for every skill and model. True when the rule measured success."""
        env, model = session.env, self.model
        self.calls += 1
        started, began = time.time(), float(env.elapsed_s)
        record: Dict[str, Any] = {"call": self.calls, "model": model.name, "skill": skill, "instruction": instruction,
                                  "instruction_by": "planner" if by else "rule",
                                  "target": internal, "ready": self.ready, "cameras": self.cameras,
                                  "start_time": round(began, 2), "steps": 0, "inferences": 0, "success": False, "void": None}
        seconds: List[float] = []
        outcome: Optional[Tuple[bool, str]] = None
        why, error = "inference budget used up", None
        try:
            session._step({"gripper": rule.gripper}, capture="state")
            session._move_joints({**READY[self.ready], "head_pan": READY_HEAD[0], "head_tilt": READY_HEAD[1]}, READY_SETTLE_S)
            rule.start(record)
            with self.connection() as (infer, resize), rule.during(), self.exterior(env) as exterior:
                if exterior is not None:
                    record["exterior_pulled_m"] = dict(getattr(exterior, "pulled", {}))     # how far each camera was pulled out of a collider
                record["void"] = rule.settle(record)
                if record["void"] is None:
                    env.set_action_mode(model.action_mode)
                    try:
                        budget = model.max_inferences * getattr(rule, "budget", 1)
                        while record["inferences"] < budget and outcome is None and env.episode_over is None:
                            sent = model.request(self.observation(session, exterior), instruction, resize)
                            self._keep_images(sent, record["inferences"])
                            asked = time.time()
                            chunk = model.rows(infer(sent))
                            seconds.append(time.time() - asked)
                            record["inferences"] += 1
                            for i, row in enumerate(chunk):
                                session._step(row, capture="full" if i == len(chunk) - 1 else "state")
                                record["steps"] += 1
                                outcome = rule.after(record, row)
                                if outcome is not None or env.episode_over is not None:
                                    break
                        if env.episode_over is not None and outcome is None:
                            why = "the episode ended"
                    finally:
                        env.set_action_mode("joint")
                    outcome = rule.finish(record, outcome)
            if record["void"] is not None:
                why = "void: " + record["void"]
        except Exception as failure:                # the server, or a reply that is not actions: a failed attempt
            outcome, why, error = None, "error", f"{type(failure).__name__}: {failure}"
        if outcome is not None:
            record["success"], why = bool(outcome[0]), outcome[1]
        if skill == "pick" and "picked" in record:
            record["picked"] = record["success"]
        if not (skill == "pick" and record["success"]) and env.episode_over is None:
            session._step({"gripper": 1.0}, capture="state")
        record.update(why=why, error=error, sim_s=round(float(env.elapsed_s) - began, 2),
                      wall_s=round(time.time() - started, 1),
                      inference_s=round(sorted(seconds)[len(seconds) // 2], 3) if seconds else None,   # the median
                      slowest_inference_s=round(max(seconds), 3) if seconds else None)
        self.last = record
        return record["success"]

    def handed_over(self, ok: bool, detail: str = "") -> None:
        """What the primitive did after the attempt (taking over a hold, or completing the call in
        a probe); then the attempt's row is written."""
        self.last.update(assisted_ok=bool(ok), assisted_detail=detail.strip() or None)
        if self.last.get("skill", "pick") == "pick":    # the names these two had when `pick` was the only skill
            self.last.update(assisted_grasp_ok=bool(ok), assisted_grasp_detail=detail.strip() or None)
        self.write()

    def write(self) -> None:
        if self.out is not None:
            with open(self.out / "manipulation.jsonl", "a") as log:
                log.write(json.dumps(self.last) + "\n")

    def _keep_images(self, sent: Mapping[str, Any], inference: int) -> None:
        if self.out is None:
            return
        from PIL import Image
        folder = self.out / "manipulation_images"
        folder.mkdir(parents=True, exist_ok=True)
        views = self.model.views if self.cameras == "head" else tuple(
            (name, key) for name, key in (("left", EXTERIOR_1), ("right", EXTERIOR_2), ("wrist", WRIST)) if key in sent)
        for view, key in views:
            Image.fromarray(sent[key]).save(folder / f"{self.calls:02d}_{inference:02d}_{view}.jpg", quality=85)


Pi05 = Manipulator      # the name this class had when pi0.5 was the only model
