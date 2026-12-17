"""PlanningSession: the ten planning tools on a live, reset `HeraEnv`.

`environment_settings()` returns the default session settings for assisted manipulation
(`manipulation_mode='all_magic'`), direct-state placement and the agent-or-budget ending rule.
The launcher applies these settings before loading the simulator and resetting the environment.

Everything the agent can read comes out of `_result`. Internal simulator ids exist only inside
this object and in the evaluator-side action log.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple

from hera_eval.interface.entities import EntityRegistry
from hera_eval.interface.results import ACTIONS, HEAD_PAN_DEG, HEAD_TILT_DEG, MAX_WAIT_S, RELATIONS, result
from hera_eval.paths import ensure_simulator_importable
from hera_eval.reference.known import Known

WAIT_ROW = {"base": [0.0, 0.0, 0.0]}      # one control step with no new command
# Arm folded beside the mast, the posture the robot keeps except while a skill moves it. Measured
# in the simulator: every arm link stays within about 0.3 m of the chassis centre (the chassis'
# own swept radius is 0.277 m) and below 1.21 m, so the robot can be planned for as a disc; and
# no part of the arm is in the head camera's image. For comparison, the simulator's default stow
# posture leaves the hand 0.59 m ahead of the centre at table height, and an upright fold over
# the base covers a sixth of the centre of the image.
TRAVEL_ARM = dict(zip(("panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5",
                       "panda_joint6", "panda_joint7"), (1.194, -0.779, 0.514, -2.002, 0.144, 0.438, 2.622)))
# Lift before extending the empty wrist over an open cavity: the head's view can stop at its rim.
INSPECTION_LIFT = dict(zip(tuple(TRAVEL_ARM), (0.0, -0.4, 0.0, -1.4, 0.0, 1.0, 0.785)))
INSPECTION_ARM = dict(zip(tuple(TRAVEL_ARM), (0.0, -0.066, 0.0, -1.427, 0.0, 1.674, 0.785)))
INSPECTION_PANS = (0.0, -0.35, 0.35)
TRAVEL_SETTLE_S = 5.0                     # longest wait for the arm to fold for travel
HEAD_SETTLE_S = 4.0                       # longest wait for the head to reach a pose
TRAVEL_HEAD = (0.0, -0.35)                # (pan, tilt) rad while driving: ahead, a little down
WORK_HEAD = (0.0, -0.8)                   # (pan, tilt) rad after a manipulation: down at what is in front
TRAVEL_FRAME_S = 1.0                      # while driving, a camera frame is taken this often ...
TRAVEL_FRAMES = 8                         # ... and this many, evenly spread, are returned
CARRY_CLEAR_M = 0.06                      # a carried thing travels this much higher than the travel posture holds it
CARRY_NEAR_M = 1.2                        # ... unless it is only moved this far: along the surface it lies on
SETTLE_S = 1.0                            # after a set-down: the object rests this long and the runtime registers it
SETTLE_LIMIT_S = 10.0                     # ... and the longest `place` waits for it to stop moving (a cup that rolls)
SETTLE_STILL_M = 0.002                    # moved less than this in a quarter of a second: still
SCENE_CONTAINERS = ("basin", "sink", "bin", "basket", "tub", "bucket")   # fixed scene parts things can be put in
ON_TOLERANCE_M = 0.06                     # an object this close above a surface is resting on it
SWITCHES = ("coffee_machine", "cooktop")  # categories worked by a switch; everything else operable has a door or drawer
START_BUTTON_APPLIANCES = ("washing_machine", "washer")  # door appliances with an explicit START button (`turn_on`)
JOINT_REACHED_RAD = 0.03                  # a commanded joint position counts as reached this close
BOOT_WAIT_S = 3.0                         # how long we let the first request arrive at the start
PENDING_LIMIT_S = 15.0                    # longest we wait for a pending command to settle
REACH_STEP_M = 0.10                       # a skill whose target is just out of reach closes in by this much ...
REACH_TRIES = 4                           # ... at most this many times
DOOR_STAND_M = 0.85                       # a door is worked from this far away (arm base to the thing), within reach
SWING_STEP_M = 0.15                       # while a door moves, the robot steps back this far each second
SPAN_HEIGHT_M = 0.1          # ... and this far above or below it (a table top is not the box that stands on it)
SPAN_ABOVE_SURFACE_M = 0.3   # a surface: its release points may lie this far above it (a seat cushion; the solver's drop)
SPAN_MARGIN_M = 0.3          # a reference release point this far outside a thing's bounds still belongs to it
FLOOR_SPOT_M = 2.0           # `floor`: a reference release point on the floor this near the robot
STANCE_NEAR_M, STANCE_NEAR_RAD = 0.05, 0.1   # the robot is "at" a known stance within this
STAND_TRIES = 2                           # a set-down out of reach: the robot walks to the spot this many times
PLACED_TRAVEL_S_PER_M = 3.0               # evaluator replays: clock time per metre of a base placement ...
PLACED_TRAVEL_MAX_S = 90.0                # ... and its cap
MODEL_SKILLS = ("pick", "place", "open", "close", "turn_on", "turn_off")   # the tools a manipulation model can carry out
REACH_M = 1.15                            # a skill works on anything this close to the arm base
FINISH_SETTLE_S = 3.0                     # the scene comes to rest before the episode is sealed

# Internal failure text -> allowed reason. Checked in order; first match wins.
GRASP_REASONS = (("already holding", "hand_full"), ("outside_operable_area", "out_of_reach"),
                 ("not_observed", "not_seen_there"), ("unknown object", "not_seen_there"),
                 ("not_pickable", "not_movable"), ("not pickable", "not_movable"),
                 ("soft_object_unsupported", "not_movable"), ("obstructed", "closed"),
                 ("not accessible", "closed"))
PLACE_REASONS = (("nothing_held", "hand_empty"), ("target_closed", "closed"),
                 ("outside_operable_area", "out_of_reach"), ("target_unavailable", "no_room"),
                 ("no_free_endpoint", "no_room"), ("no_observed_support", "no_room"),
                 ("unsupported", "no_room"), ("target_is_held_object", "invalid_argument"))
OPERATE_REASONS = (("outside_operable_area", "out_of_reach"), ("unknown appliance", "not_operable"),
                   ("unsupported_action", "not_operable"))


def _blind_from_environment() -> bool:
    return os.environ.get("HERA_BLIND_ENTITIES", "1") not in ("0", "false", "False")


def _runtime_api():
    """Keep the simulator optional until a session or its settings are requested."""
    ensure_simulator_importable()
    from evaluation_benchmarks import runtime_api

    return runtime_api


def environment_settings() -> Dict[str, Dict[str, str]]:
    """What a `HeraEnv` needs for a planning session: config overrides and process environment."""
    config = _runtime_api().SessionConfig.magic_defaults(blind=_blind_from_environment())
    return config.to_environment_settings()


def _said(instruction: Optional[str]) -> Dict[str, str]:
    """The sentence for a model as a keyword argument, when the call brought one."""
    return {} if instruction is None else {"instruction": instruction}


def _reason(text: str, table: Tuple[Tuple[str, str], ...]) -> str:
    low = text.lower()
    for needle, reason in table:
        if needle in low:
            return reason
    return "action_failed"


def _noun(text: str) -> str:
    """A plain lower-case category noun from a class label or a config key."""
    noun = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    noun = re.sub(r"(?:_\d+)+$", "", noun)
    parts = [p for i, p in enumerate(noun.split("_")) if i == 0 or p != noun.split("_")[i - 1]]
    noun = "_".join(parts)                      # "floor_floor" -> "floor"
    return noun if noun and noun[0].isalpha() else "thing"


def room_names(episode: Mapping[str, Any], blind: bool = False) -> Dict[str, str]:
    """Map stable room IDs (or legacy room-type names) to simulator zone keys."""
    zones = ((episode.get("zones") or {}).get("rooms") or {})
    if blind:
        return {f"room_{i}": key for i, key in enumerate(zones, 1)}
    types = [_noun(z.get("type") or z.get("label") or key) for key, z in zones.items()]
    names: Dict[str, str] = {}
    seen: Dict[str, int] = {}
    for key, kind in zip(zones, types):
        seen[kind] = seen.get(kind, 0) + 1
        names[kind if types.count(kind) == 1 else f"{kind}_{seen[kind]}"] = key
    return names


def _inside(polygon: Any, x: float, y: float) -> bool:
    inside = False
    n = len(polygon)
    for i in range(n):
        (x1, y1), (x2, y2) = polygon[i], polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


class Navigator(Protocol):
    def go_to(self, env: Any, *, entity: Optional[str], room: Optional[str]) -> Tuple[bool, Optional[str]]:
        """Drive to an entity (internal id) or a room. Returns (ok, reason)."""


class PlanningSession:
    def __init__(self, env: Any, episode: Mapping[str, Any], *, navigator: Optional[Navigator] = None,
                 rooms: Optional[List[str]] = None, out_dir: Optional[str | Path] = None,
                 delivery: str = "queue", manipulator: Any = None, blind: Optional[bool] = None,
                 session_config: Any = None) -> None:
        if delivery not in ("queue", "steer"):
            raise ValueError("delivery must be 'queue' or 'steer'")
        # What people say never comes back in a tool result: `take_messages` hands it to whoever
        # drives the agent's conversation, which injects it into the running turn (steer) or
        # delivers it when the turn ends (queue). The tools behave the same either way.
        self.delivery = delivery
        self.env = env
        self.episode = episode
        self.navigator = navigator
        self.manipulator = manipulator            # a manipulation model behind some skills (`hera_eval.models.manipulation.pi05`), or None
        if session_config is None:
            self.blind = _blind_from_environment() if blind is None else bool(blind)
            session_config = _runtime_api().SessionConfig.magic_defaults(blind=self.blind)
        else:
            if blind is not None and bool(blind) != session_config.blind_entities:
                raise ValueError("blind must agree with session_config.blind_entities")
            self.blind = session_config.blind_entities
        self.session_config = session_config
        self._room_key = room_names(episode, self.blind)      # public room name -> zone key
        if self.blind and rooms is not None:
            legacy_keys = room_names(episode)
            self._room_key = {f"room_{i}": self._room_key.get(room, legacy_keys.get(room, room))
                              for i, room in enumerate(rooms, 1)}
        self.rooms = list(self._room_key if self.blind or rooms is None else rooms)
        self.registry = EntityRegistry(blind=self.blind)
        self._blind_devices: Dict[str, str] = {}
        self._blind_parts: Dict[str, int] = {}
        self._som_provider = None              # optional replacement for visible_annotations(env, session, shape)
        self._head_marks = []
        self._classes = dict(episode.get("object_classes") or {})
        self._place_target: Dict[str, str] = {}   # internal entity id -> simulator placement target id
        self._surface_target: Dict[str, str] = {}  # internal entity id -> its surface target, if it has one
        self._relations: Dict[str, tuple] = {}    # simulator placement target id -> relations it accepts
        self.known = Known(episode) if episode.get("reference_rollout") else None   # how the reference did each thing
        self._floors: List[str] = []              # the simulator's floor patches: one `floor` for the agent
        self._pickable = set(episode.get("pickable_classes") or ())
        self._taken = 0                           # messages already handed to the conversation driver
        self._noticed = 0                         # messages the robot has already reacted to with a frame
        self._speakers: Dict[str, str] = {}       # simulator person id -> the letter the agent sees
        self._frames: List[Dict[str, Any]] = []   # camera frames of the tool call in progress
        self._travel: List[Any] = []              # frames taken while driving, before thinning
        self._last_travel_frame = 0.0
        self._carrying: Optional[str] = None      # what the hand held at the last step of a tool
        self._picked_z: Optional[float] = None    # how high the held thing lay when it was picked up
        self._dropped = False                     # the held thing left the hand during this tool call
        self._releasing = False                   # inside place: losing the object is the point
        self._sounds: tuple = ()
        self._fresh = False                       # the last step carried a camera image
        self._head = (0.0, 0.0)                   # (pan, tilt) degrees last commanded
        self._done = False
        self._told: Dict[str, Any] = {}           # what a direct-control tool adds to its Result
        # An agent's call of a tool a model carries out must bring the sentence for the model (the
        # service sets this). Evaluator replays may leave it out: the model then gets its fixed-rule sentence.
        self.instruction_required = False
        self._folded = False                      # `drive` has folded the arm and no tool has moved it since
        self.last_ack = {}
        self._obs: Mapping[str, Any] = {}
        self._log = None
        self._map_path = Path(out_dir) / "entity_map.json" if out_dir is not None else None
        self._mapped_count = -1
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            self._log = open(Path(out_dir) / "actions.jsonl", "a")
        if navigator is not None:
            navigator.should_stop = self._travel_tick
        self._fixtures = getattr(getattr(getattr(env, "ctx", None), "appliances", None), "objects", None) or {}
        if self.blind:
            self.registry.perceive("floor", "floor", "surface", name="floor")
        else:
            self._register_home_fixtures()
        self._refresh(self.env.observe()[0])
        waited = 0.0
        while not self.env.delivered_messages() and waited < BOOT_WAIT_S and self.env.episode_over is None:
            self._step(WAIT_ROW, capture="state")     # the opening request is delivered by the first steps
            waited += 1.0 / float(self.env.config.control_hz)
        self._noticed = len(self.env.delivered_messages())   # the opening request is the agent's first message
        self._sounds = tuple(self._obs.get("ambient") or ())

    def _register_home_fixtures(self):
        """Legacy mode starts with the home's appliance and seat inventory."""
        fixtures = self._fixtures
        devices: Dict[str, str] = {}              # a device with several parts -> the name its parts share
        for internal in sorted(fixtures):
            category = _noun(getattr(fixtures[internal], "semantic_class", None) or self._classes.get(internal)
                             or internal.split(".")[0])
            if "." in internal:
                # One part of a device ("fridge_freezer.top_drawer"): named after the device and the
                # part, so that the name itself says which drawer or door it is.
                device, part = internal.split(".", 1)
                if device not in devices:
                    devices[device] = self.registry.next_name(category)
                self.registry.perceive(internal, category, "appliance", name=f"{devices[device]}.{_noun(part)}")
            else:
                self.registry.perceive(internal, category, "appliance")
        # ... and where its seats are: a chair or a sofa seat is a thing to go to and to set
        # something down next to, whoever sits on it at the moment.
        for seat in sorted(self.episode.get("seats") or {}):
            self.registry.perceive(f"seat:{seat}", _noun(self.episode["seats"][seat].get("kind") or "seat"), "furniture")

    @property
    def tools(self) -> Tuple[str, ...]:
        """The tools the agent has. Under direct control (`hera_eval.models.direct`) `drive` stands in
        the place of `navigate`, and `move_hand` in the place of `pick`."""
        swap = {}
        if callable(getattr(self.navigator, "drive", None)):
            swap["navigate"] = "drive"
        if getattr(self.manipulator, "direct", False):
            swap["pick"] = "move_hand"
        return tuple(swap.get(name, name) for name in ACTIONS)

    @property
    def instructed(self) -> Tuple[str, ...]:
        """The tools whose skill a model carries out: they take `instruction`, the sentence that
        model is given (a manipulation model's skills; `navigate` with a navigation model)."""
        return tuple(name for name in ACTIONS if
                     (name == "navigate" and getattr(self.navigator, "instructed", False))
                     or (name in MODEL_SKILLS and self._model_for(name) is not None))

    # ------------------------------------------------------------------ the ten tools
    def look(self, pan: float, tilt: float) -> Dict[str, Any]:
        """Point the head camera (degrees; pan positive to the left, tilt negative downwards)."""
        def run() -> Optional[str]:
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (pan, tilt)):
                return "invalid_argument"
            if not (HEAD_PAN_DEG[0] <= pan <= HEAD_PAN_DEG[1] and HEAD_TILT_DEG[0] <= tilt <= HEAD_TILT_DEG[1]):
                return "invalid_argument"
            self._point_head(math.radians(pan), math.radians(tilt))
            return None
        return self._act("look", {"pan": pan, "tilt": tilt}, run)

    def room_at(self, x: float, y: float) -> Optional[str]:
        """Evaluator side: the public name of the room containing a world point."""
        zones = (self.episode.get("zones") or {}).get("rooms") or {}
        for name, key in self._room_key.items():
            if key in zones and _inside(zones[key]["polygon"], x, y):
                return name
        return None

    def drive_to_reference_pose(self, pose: Mapping[str, Any]) -> bool:
        """Evaluator side, never an agent action: drive to a scripted reference's working pose
        (`{"xy": [x, y], "yaw_deg": d}`), for replays whose next target is not yet in sight."""
        self._move_joints({**TRAVEL_ARM, "head_pan": 0.0, "head_tilt": -0.6}, TRAVEL_SETTLE_S)
        self.navigator.pose_hint = pose
        ok, _reason = self.navigator.go_to(self.env, entity=None, room=None)
        self._know_what_is_at_hand()
        self._observe()
        return ok

    def stand_at_reference_pose(self, pose: Mapping[str, Any]) -> bool:
        """Evaluator side, never an agent action: put the base at a scripted reference's working
        pose without driving there. Reference replays use it so that they check the task and the
        manipulation skills, not the route between two working poses."""
        self._move_joints({**TRAVEL_ARM, "head_pan": 0.0, "head_tilt": -0.6}, TRAVEL_SETTLE_S)
        if self.env.episode_over is not None:
            return False
        from hera_eval.reference.conversion import place_base
        x, y, yaw = float(pose["xy"][0]), float(pose["xy"][1]), math.radians(float(pose["yaw_deg"]))
        bx, by, _ = self.env._base_pose()
        place_base(self.env, x, y, yaw, held=self._held())
        # Let the clock run for about as long as the drive would have taken, so that what the
        # episode schedules around the robot's movements keeps roughly the reference's timing.
        self._idle(max(1.0, min(PLACED_TRAVEL_MAX_S, math.hypot(x - bx, y - by) * PLACED_TRAVEL_S_PER_M)))
        bx, by, byaw = self.env._base_pose()
        self.last_placement = {"off_m": round(math.hypot(bx - x, by - y), 3),
                               "off_deg": round(abs(math.degrees((byaw - yaw + math.pi) % (2 * math.pi) - math.pi)), 1)}
        self._observe()
        # A pose the reference worked from can touch something in the travel posture; the base
        # then settles a little way off, which the skills' own reach checks still judge.
        return self.last_placement["off_m"] < 0.5

    def navigate(self, target: str, instruction: Optional[str] = None) -> Dict[str, Any]:
        def run() -> Optional[str]:
            is_room = target in self.rooms
            if not is_room and not self.registry.knows(target):
                return "unknown_name"
            if target == "floor":
                return "invalid_argument"           # the floor is everywhere: name a room or a thing
            if self.navigator is None:
                return "path_blocked"
            # What the robot drives off with is carried a little higher than the travel posture holds
            # it, so that it leaves the surface it lay on; a step along the same furniture does not lift it.
            carry = self._held() is not None and (is_room or self._far(self.registry.internal(target)))
            self._move_joints({**(self._carry_arm() if carry else TRAVEL_ARM),
                               "head_pan": TRAVEL_HEAD[0], "head_tilt": TRAVEL_HEAD[1]}, TRAVEL_SETTLE_S)
            self._head = tuple(math.degrees(v) for v in TRAVEL_HEAD)
            self._travel, self._last_travel_frame = [], float(self.env.elapsed_s)
            if not is_room:
                internal = self.registry.internal(target)
                stance = self._stance(("pick", internal), internal) or self._stance(("part", internal))
                if stance is not None:
                    self.navigator.pose_hint = stance
            if instruction is not None:
                self.navigator.said = instruction   # the sentence a navigation model is given for this leg
            ok, reason = self.navigator.go_to(self.env, entity=None if is_room else self.registry.internal(target),
                                              room=self._room_key.get(target, target) if is_room else None)
            self._know_what_is_at_hand()
            self._observe()
            self._notice()
            # Of the frames taken on the way, an even spread is returned, oldest first.
            taken, keep = self._travel, TRAVEL_FRAMES
            picks = taken if len(taken) <= keep else [taken[round(i * (len(taken) - 1) / (keep - 1))] for i in range(keep)]
            self._frames = sorted(self._frames + picks, key=lambda f: f["time"])
            if self._dropped:
                return "dropped"
            return None if ok else (reason or "path_blocked")
        return self._act("navigate", {"target": target, **_said(instruction)}, run)

    def pick(self, target: str, instruction: Optional[str] = None,
             then: Optional[Tuple[str, str, Optional[str]]] = None) -> Dict[str, Any]:
        # `then` (evaluator side, a reference replay under HERA_MANIPULATOR_PAIRS): the set-down that
        # follows from the same stance, as (relation, target, next_to) in public names.
        def run() -> Optional[str]:
            if not self.registry.knows(target):
                return "unknown_name"
            if self._held() is not None:
                return "hand_full"
            internal = self.registry.internal(target)
            if self._classes.get(internal) not in self._pickable:
                return "not_movable"                # furniture, an appliance, a fixed prop
            self._stand_at(self._stance(("pick", internal), internal))
            lay = self._where(internal)
            # The assisted grasp does not model the arm: only a shut door or drawer keeps a
            # recognised object within reach out of the hand.
            access = getattr(getattr(getattr(self.env, "ctx", None), "grasp", None), "workspace_access", None)
            if access is not None:
                access.shut_regions = self._shut_regions
            assisted = lambda: self._within_reach(internal, lambda: self._command({"type": "grasp", "object_id": internal}))
            if then is not None and getattr(self.manipulator, "pairs", False):
                # One complete pick-and-place attempt by the model; then the primitive completes the
                # pick from wherever the thing now is, and the set-down at its own call.
                relation, onto, next_to = then
                category = lambda name: None if name is None else self.registry.get(name).category   # noqa: E731
                self.manipulator.pick_and_place(
                    self, internal, self.registry.internal(onto), relation,
                    None if next_to is None else self.registry.internal(next_to),
                    category=category(target), onto=category(onto), next_to=category(next_to))
                self._observe()
                ack = {"ok": True} if self._held() == internal else assisted()
                if not ack.get("ok") and self.navigator is not None and self.env.episode_over is None:
                    self._move_joints({**TRAVEL_ARM, "head_pan": TRAVEL_HEAD[0], "head_tilt": TRAVEL_HEAD[1]}, TRAVEL_SETTLE_S)
                    self.navigator.go_to(self.env, entity=internal, room=None)
                    self._observe()
                    ack = assisted()
                self.manipulator.handed_over(bool(ack.get("ok")), self._text(ack))
            elif self._model_for("pick") is None:
                ack = assisted()
            elif self.manipulator.pick(self, internal, self.registry.get(target).category, **_said(instruction)) \
                    or self.manipulator.then_assisted:
                # The model has the thing in its fingers, measured: the assisted grasp takes it
                # over, as everything after the pick is assisted. (Or a probe completes the pick.)
                ack = assisted()
                self.manipulator.handed_over(bool(ack.get("ok")), self._text(ack))
            else:
                self.manipulator.write()
                ack = {"ok": False, "error": "the model did not pick it up"}
            self._picked_z = lay[2] if ack.get("ok") and lay is not None else None
            self._point_head(*WORK_HEAD)
            return None if ack.get("ok") else _reason(self._text(ack), GRASP_REASONS)
        return self._act("pick", {"target": target, **_said(instruction)}, run)

    def drive(self, forward_m: float, left_m: float, turn_deg: float, toward: Optional[str] = None) -> Dict[str, Any]:
        """Direct control of the base (HERA_NAVIGATOR=direct, in the place of `navigate`): one move
        relative to the robot, cut at the first new contact. `toward` is what the agent says it is
        heading for; it is recorded for scoring the leg and changes nothing."""
        def run() -> Optional[str]:
            from hera_eval.models.direct import drive_arguments
            move = drive_arguments(forward_m, left_m, turn_deg)
            if move is None or not (toward is None or isinstance(toward, str)):
                return "invalid_argument"
            if not callable(getattr(self.navigator, "drive", None)):
                return "action_failed"
            room = self._room_key.get(toward, toward) if toward in self.rooms else None
            known = room is None and toward not in (None, "floor") and self.registry.knows(toward)
            # The body is checked for contact in its travel posture, so the arm is folded first
            # (what it carries a little higher, as `navigate` has it): once for a run of moves, as the
            # wait for the arm takes simulated time. The head stays where the agent pointed it.
            if not self._folded:
                self._move_joints(dict(self._carry_arm() if self._held() is not None else TRAVEL_ARM), TRAVEL_SETTLE_S)
                self._folded = True
            self._travel, self._last_travel_frame = [], float(self.env.elapsed_s)
            told = self.navigator.drive(self.env, *move, room=room, said=toward,
                                        entity=self.registry.internal(toward) if known else None)
            self._know_what_is_at_hand()
            self._observe()
            self._notice()
            self._told = {"moved": told["moved"], "cut_short": told["cut_short"]}
            if self._dropped:
                return "dropped"
            return "path_blocked" if told["cut_short"] else None
        return self._act("drive", {"forward_m": forward_m, "left_m": left_m, "turn_deg": turn_deg, "toward": toward}, run)

    def move_hand(self, dx_m: float, dy_m: float, dz_m: float, gripper: str, turn_deg: Optional[float] = None) -> Dict[str, Any]:
        """Direct control of the arm (HERA_MANIPULATOR=direct, in the place of `pick`): one small
        step of the hand in the robot's frame, then the gripper. A hold measured as a manipulation
        model's is (`hera_eval.models.direct`) is handed to the assisted grasp, as after a model's pick."""
        def run() -> Optional[str]:
            from hera_eval.models.direct import hand_arguments
            step = hand_arguments(dx_m, dy_m, dz_m, gripper, turn_deg)
            if step is None:
                return "invalid_argument"
            hand = self.manipulator
            if not getattr(hand, "direct", False):
                return "action_failed"
            if self._held() is not None:
                return "hand_full"              # what is held is set down with `place`
            internal, told, reason = hand.move_hand(self, *step)
            self._told = {"hand": told}
            if internal is not None and self._classes.get(internal) in self._pickable:
                # The fingers hold it, measured: the assisted grasp takes it over, as everything
                # after the pick is assisted. What is in the hand is a thing the robot knows.
                lay, risen = self._where(internal), hand.height(self.env, internal) - hand._lay.get(internal, 0.0)
                hand.picked(self, internal)
                self._know_what_is_at_hand()
                self._observe()
                access = getattr(getattr(getattr(self.env, "ctx", None), "grasp", None), "workspace_access", None)
                if access is not None:
                    access.shut_regions = self._shut_regions
                ack = self._within_reach(internal, lambda: self._command({"type": "grasp", "object_id": internal}))
                hand.handed_over(bool(ack.get("ok")), self._text(ack))
                self._picked_z = lay[2] - risen if ack.get("ok") and lay is not None else None
                reason = None if ack.get("ok") else _reason(self._text(ack), GRASP_REASONS)
            wrist = (self._obs.get("images") or {}).get("gripper_rgbd")
            if wrist is not None:
                self._frames.append({"when": "wrist", "time": round(float(self.env.elapsed_s), 2), "image": wrist})
            return reason
        return self._act("move_hand", {"dx_m": dx_m, "dy_m": dy_m, "dz_m": dz_m, "gripper": gripper, "turn_deg": turn_deg}, run)

    def place(self, relation: str, target: str, next_to: Optional[str] = None,
              instruction: Optional[str] = None) -> Dict[str, Any]:
        def run() -> Optional[str]:
            if relation not in RELATIONS:
                return "invalid_argument"
            if not self.registry.knows(target) or (next_to is not None and not self.registry.knows(next_to)):
                return "unknown_name"
            if self._held() is None:
                return "hand_empty"
            internal = self.registry.internal(target)
            beside = None if next_to is None else self.registry.internal(next_to)
            stance, spots = self._known_set_down(internal, relation, beside)
            self._stand_at(stance)
            held = self._held()
            model = self._model_for("place")
            if model is not None:
                category = lambda name: None if name is None else self.registry.get(name).category   # noqa: E731
                done = model.place(self, internal, relation, beside, held, thing=category(self.registry.public_name(held)),
                                   onto=category(target), next_to=category(next_to), **_said(instruction))
                if not model.then_assisted:
                    # The model's set-down is the set-down: the thing rests where the call says, or the call failed.
                    model.write()
                    self._point_head(*WORK_HEAD)
                    return None if done else "action_failed"
                if self._held() is None:
                    # A probe: the primitive takes the thing up again from where it came to rest, and
                    # completes the call below, so that the episode goes on as its reference does.
                    self._retake(held)
                    self._stand_at(stance)
            self._releasing = True
            try:
                if internal == "floor":
                    # One floor for the agent, several patches in the simulator: the one it stands on takes it.
                    ack = {"ok": False, "error": "target_unavailable"}
                    for patch in self._floors:
                        ack = self._command({"type": "place", "target_id": patch, "relation": "on",
                                             **({} if beside is None else {"beside": beside}),
                                             **({"spots": spots} if spots else {})})
                        if ack.get("ok"):
                            break
                    attempt = lambda: ack                                                       # noqa: E731
                else:
                    attempt = lambda: self._command({**self._place_command(internal, relation, beside),   # noqa: E731
                                                     **({"spots": spots} if spots else {})})
                    ack = self._within_reach(internal, attempt)
                if not ack.get("ok") and "target_unavailable" in self._text(ack):
                    # The simulator places only on targets its cameras have resolved from here.
                    self._observe()
                    ack = attempt()
                for _ in range(STAND_TRIES):
                    # The spot is on the target but too far from where the robot stands (the far end
                    # of a counter): the skill walks round to it, as a person would, and tries again.
                    spot = self._unreached_spot()
                    if ack.get("ok") or spot is None or "outside_operable_area" not in self._text(ack):
                        break
                    self.navigator.go_to(self.env, entity=f"point:{spot[0]:.3f},{spot[1]:.3f}", room=None)
                    self._observe()
                    ack = attempt()
                if ack.get("ok"):
                    # The runtime counts a set-down once the object has rested for a moment. The tool
                    # returns after that, so whatever the set-down causes has happened by then.
                    self._let_rest(held)
            finally:
                self._releasing = False
            if model is not None:
                model.handed_over(bool(ack.get("ok")), self._text(ack))
            self._point_head(*WORK_HEAD)
            return None if ack.get("ok") else _reason(self._text(ack), PLACE_REASONS)
        return self._act("place", {"relation": relation, "target": target, "next_to": next_to, **_said(instruction)}, run)

    def open(self, target: str, instruction: Optional[str] = None) -> Dict[str, Any]:
        return self._operate("open", target, "open", switch=False, instruction=instruction)

    def close(self, target: str, instruction: Optional[str] = None) -> Dict[str, Any]:
        return self._operate("close", target, "close", switch=False, instruction=instruction)

    def turn_on(self, target: str, instruction: Optional[str] = None) -> Dict[str, Any]:
        return self._operate("turn_on", target, "open", switch=True, instruction=instruction)

    def turn_off(self, target: str, instruction: Optional[str] = None) -> Dict[str, Any]:
        return self._operate("turn_off", target, "close", switch=True, instruction=instruction)

    def _operate(self, name: str, target: str, command: str, *, switch: bool,
                 instruction: Optional[str] = None) -> Dict[str, Any]:
        """`open`/`close` move a door, a drawer or a lid; `turn_on`/`turn_off` work a switch. The
        simulator models both as a two-state mechanism; which verbs a thing takes is decided
        here, so one call has one meaning."""
        def run() -> Optional[str]:
            if not self.registry.knows(target):
                return "unknown_name"
            internal = self.registry.internal(target)
            category = self.registry.get(target).category
            is_start_btn = name == "turn_on" and category in START_BUTTON_APPLIANCES
            if not is_start_btn and (category in SWITCHES) != switch:
                return "not_operable"
            cmd_type = "start" if is_start_btn else command
            farther = getattr(self.navigator, "farther", None)
            # A door is moved physically and stalls against whatever stands in its swing. The robot
            # starts it from within reach and steps back as it moves, as a person opening a door does.
            make_room = None if farther is None else (lambda: farther(self.env, internal, SWING_STEP_M))
            stance = self._stance(("part", internal))
            if stance is not None:
                self._stand_at(stance)              # where the reference stood: clear of the door
            else:
                self._stand_back_from(internal)
            model = self._model_for(name)
            if model is not None:
                done = model.operate(self, name, internal, self.registry.get(target).category, **_said(instruction))
                # The arm goes back beside the mast, out of the door's swing, as it is when a primitive works a door.
                self._move_joints({**TRAVEL_ARM, "head_pan": TRAVEL_HEAD[0], "head_tilt": TRAVEL_HEAD[1]}, TRAVEL_SETTLE_S)
                if not done and not model.then_assisted:
                    model.write()
                    self._point_head(*WORK_HEAD)
                    return "action_failed"
            # After a model has moved it (or, in a probe, has not), the primitive's command follows:
            # the scenario then knows the new state, and a probe's episode goes on.
            attempt = lambda: self._command({"type": cmd_type, "object_id": internal}, None if is_start_btn else make_room)   # noqa: E731
            ack = self._within_reach(internal, attempt)
            self._observe()
            if not is_start_btn and not ack.get("ok") and self._part_is(internal, "open" if command == "open" else "closed"):
                ack = {"ok": True}                  # it got there while the robot was stepping back
            if model is not None:
                model.handed_over(bool(ack.get("ok")), self._text(ack))
            if ack.get("ok") and name == "open" and self._held() is None:
                self._look_inside()
            self._know_what_is_at_hand()
            self._observe()
            self._point_head(*WORK_HEAD)
            return None if ack.get("ok") else _reason(self._text(ack), OPERATE_REASONS)
        return self._act(name, {"target": target, **_said(instruction)}, run)

    def _model_for(self, skill: str) -> Any:
        """The manipulation model, if this skill is handed to one (`hera_eval.models.manipulation.pi05`); else None."""
        model = self.manipulator
        if model is None or getattr(model, "direct", False):
            return None                 # under direct control the hand is the agent's: the skills are the primitives
        return model if skill in getattr(model, "skills", ("pick",)) else None

    def _retake(self, internal: str) -> Mapping[str, Any]:
        """Evaluator side, for a probe: the primitive takes up again what a model's set-down attempt
        let go of, from where it came to rest; it goes there first when that is out of reach."""
        grasp = lambda: self._command({"type": "grasp", "object_id": internal})   # noqa: E731
        ack = self._within_reach(internal, grasp)
        if not ack.get("ok") and self.navigator is not None and self.env.episode_over is None:
            self._move_joints({**TRAVEL_ARM, "head_pan": TRAVEL_HEAD[0], "head_tilt": TRAVEL_HEAD[1]}, TRAVEL_SETTLE_S)
            self.navigator.go_to(self.env, entity=internal, room=None)
            self._observe()
            ack = self._within_reach(internal, grasp)
        return ack

    def _stand_back_from(self, internal: str) -> None:
        """Before a door or a drawer moves, stand at arm's length from it: a robot that stands
        close is in the way of the door, and one the door already leans on cannot step back."""
        farther, locate = getattr(self.navigator, "farther", None), getattr(self.navigator, "_entity_xy", None)
        if farther is None or locate is None:
            return
        try:
            near = locate(self.env, internal)
            arm, _floor = _runtime_api().operable_area().robot_arm_base(self.env.ctx.robot)
            gap = math.hypot(float(near[0]) - float(arm[0]), float(near[1]) - float(arm[1]))
        except Exception:
            return
        if gap < DOOR_STAND_M:
            farther(self.env, internal, DOOR_STAND_M - gap)
            self._observe()

    def _part_is(self, internal: str, state: str) -> bool:
        """Whether the simulator now reads this door, drawer or switch as `open` or `closed`."""
        try:
            return self.env.ctx.appliances.state(internal)[0] == state
        except Exception:
            pass
        for row in self._obs.get("appliance_states") or []:
            if row.get("appliance_id") == internal:
                return row.get("door_state") == state
        return False

    def _shut_regions(self) -> List[Tuple[Any, Any]]:
        """The cavities whose door or drawer is shut, as (low, high) corners."""
        from hera_eval.reference.conversion import placement_service
        service = placement_service(self.env)
        return [(g["world_low"], g["world_high"])
                for target, regions in service._interiors(include_static=False).items()
                if service._door_closed(target) for g in regions]

    def _know_what_is_at_hand(self) -> None:
        """Part of `navigate` and `open`: once the robot stands by something, it knows the things
        within its reach there, as PARTNR reveals what a piece of furniture holds when the robot
        gets to it. The camera rule alone misses a fork lying in a sink basin, hidden from the head
        by the rim. What is shut inside something stays unknown until that is opened."""
        if self.blind:
            return
        try:
            from hera_eval.reference.conversion import placement_service
            service = placement_service(self.env)
            tracker = service.world.perception
            shut = self._shut_regions()
        except (AttributeError, RuntimeError):
            return                                  # no simulator behind this session
        at_hand = []
        for internal in tracker.object_ids():
            if tracker.is_known(internal) or not self._reachable(internal):
                continue
            x, y, z = (float(v) for v in self.env.ctx.registry.position(internal))
            if not any(lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and lo[2] <= z <= hi[2] for lo, hi in shut):
                at_hand.append(internal)
        if at_hand:
            service.world.mark_known(at_hand, how="within_reach")

    def _look_inside(self) -> None:
        """Part of `open`: the head's view of an opened cavity can stop at its rim, so the empty
        wrist is lifted and passed in front of it; what is inside becomes known."""
        self._step({"joints": INSPECTION_LIFT}, capture="state")
        self._idle(1.5)
        for pan in INSPECTION_PANS:
            if self.env.episode_over is not None:
                break
            self._step({"joints": {**INSPECTION_ARM, "panda_joint1": pan}}, capture="state")
            self._idle(1.5)
        self._step({"joints": INSPECTION_LIFT}, capture="state")
        self._idle(1.0)
        self._step({"joints": TRAVEL_ARM}, capture="state")
        self._idle(1.5)

    def wait(self, seconds: float) -> Dict[str, Any]:
        def run() -> Optional[str]:
            if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or not 0 < seconds <= MAX_WAIT_S:
                return "invalid_argument"
            self._idle(float(seconds))
            return None
        return self._act("wait", {"seconds": seconds}, run)

    def finish(self) -> Dict[str, Any]:
        def run() -> Optional[str]:
            # Something let go of a moment ago is still falling or rolling: let it come to rest,
            # so the final state that is scored is a settled one.
            self._idle(FINISH_SETTLE_S)
            if self.env.episode_over is not None:
                return None
            if self.messages_pending():
                return "message_pending"            # someone spoke and it has not reached the agent: the episode goes on
            self.env.finish_episode("agent_stop")
            self._done = True
            return None
        return self._act("finish", {}, run)

    def end(self, why: str) -> None:
        """Evaluator side: end the episode on the agent's behalf (budget used up, agent gone)."""
        if not self._done and self.env.episode_over is None:
            self.env.finish_episode("agent_stop")
        self._done = True
        if self._log is not None:
            self._log.write(json.dumps({"action": "end", "args": {"why": why}}) + "\n")
            self._log.flush()

    # ------------------------------------------------------------------ what people say
    def messages_pending(self) -> bool:
        """Someone has spoken and the conversation driver has not taken the message yet."""
        return len(self.env.delivered_messages()) > self._taken

    def take_messages(self, *, acknowledge: bool = True, count: Optional[int] = None) -> List[Dict[str, Any]]:
        """What people have said since the last call, for delivery to the agent as messages of
        its conversation. The speaker is a letter that stays with the person for the episode."""
        messages = list(self.env.delivered_messages())
        new = messages[self._taken:]
        if count is not None:
            if not isinstance(count, int) or count < 0:
                raise ValueError("message count must be nonnegative")
            new = new[:count]
        if acknowledge:
            self._taken += len(new)
        return [{"speaker": self._letter(m.get("speaker_id")), "text": m.get("text"),
                 "time": round(float(m.get("sim_time") or 0.0), 1)} for m in new]

    def _letter(self, person: Any) -> str:
        key = str(person)
        if key not in self._speakers:
            self._speakers[key] = chr(ord("A") + len(self._speakers))
        return self._speakers[key]

    def idle_until_spoken_to(self, limit_s: float = 600.0) -> bool:
        """The agent ended its turn without finishing: the robot stands still while time passes,
        until someone speaks (True) or the episode or `limit_s` runs out (False)."""
        period, waited = 1.0 / float(self.env.config.control_hz), 0.0
        while self.env.episode_over is None and waited < limit_s:
            if self.messages_pending():
                return True
            self._step(WAIT_ROW, capture="state")
            waited += period
        if self.env.episode_over is not None:
            self._done = True
        return self.messages_pending()

    # ------------------------------------------------------------------ internals
    def _act(self, name: str, args: Mapping[str, Any], run) -> Dict[str, Any]:
        started = time.time()
        self._frames, self._dropped, self._carrying = [], False, self._held()
        self._told = {}
        if not self._done and name not in ("look", "wait"):
            # Direct control: any other tool ends what the agent was doing by hand. The arm is
            # folded away before anything but `move_hand`; a leg ends before anything but `drive`.
            if name != "move_hand" and getattr(self.manipulator, "direct", False):
                self.manipulator.stow(self)
            if name != "drive" and callable(getattr(self.navigator, "close_leg", None)):
                self.navigator.close_leg(self.env)
            self._folded = self._folded and name == "drive"
        reason = "episode_over" if self._done else self._unsaid(name, args.get("instruction")) or run()
        if self.env.episode_over is not None:
            self._done = True                       # the time budget can end the episode mid-action
        if reason is None and self._dropped:
            reason = "dropped"
        self._frame("end")
        out = self._result(reason)
        out.update(self._told)
        if self._log is not None:
            row = {k: v for k, v in out.items() if k != "frames"}
            row["frames"] = [f["when"] for f in out["frames"]]
            if self.blind:
                row["annotation_ids"] = [f.get("annotation_ids", []) for f in self._frames]
            self._log.write(json.dumps({"action": name, "args": dict(args), "result": row,
                                        "wall_s": round(time.time() - started, 3)}) + "\n")
            self._log.flush()
        return out

    def _unsaid(self, name: str, instruction: Any) -> Optional[str]:
        """`invalid_argument` when a call does not bring the sentence it has to, or brings one it cannot
        use: a tool a model carries out takes a non-empty `instruction` (and, from an agent, must have
        one: no sentence is made up in its place); no other tool takes one."""
        if name not in self.instructed:
            return None if instruction is None else "invalid_argument"
        if instruction is None:
            return "invalid_argument" if self.instruction_required else None
        return None if isinstance(instruction, str) and instruction.strip() else "invalid_argument"

    def _observe(self) -> None:
        if self.env.episode_over is not None:
            return                                  # the time limit ended the episode mid-tool: no further camera capture
        self._refresh(self.env.observe()[0])
        self._fresh = True

    def _step(self, action: Mapping[str, Any], capture: str = "full") -> Mapping[str, Any]:
        obs, _reward, _terminated, _truncated, info = self.env.step(dict(action), capture=capture)
        self._fresh = bool(obs.get("images"))
        self._refresh(obs)
        self._notice()
        return info

    def _notice(self) -> None:
        """What the robot itself senses the moment it happens gets a camera frame of that moment:
        the hand lost what it held, someone spoke, a sound started. Nothing else does: a frame
        taken because a hidden event fired would tell the agent that it fired."""
        held, why = self._held(), None
        if self._carrying is not None and held is None and not self._releasing:
            self._dropped, why = True, "dropped"
        self._carrying = held
        said = len(self.env.delivered_messages())
        if said > self._noticed:
            self._noticed, why = said, why or "someone spoke"
        sounds = tuple(self._obs.get("ambient") or ())
        if set(sounds) - set(self._sounds):
            why = why or "sound"
        self._sounds = sounds
        if why is not None and self.env.episode_over is None:
            if not self._fresh:                     # the step that revealed it carried no image
                obs, *_ = self.env.step(dict(WAIT_ROW), capture="full")
                self._refresh(obs)
            self._frame(why)

    def _frame(self, when: str, *, travel_time: Optional[float] = None) -> None:
        """Keep the current head camera image as a frame of this tool call."""
        image = (self._obs.get("images") or {}).get("head_rgbd")
        if image is not None:
            timestamp = self.env.elapsed_s if travel_time is None else travel_time
            frame = {"when": when, "time": round(float(timestamp), 2), "image": image}
            if self.blind:
                from hera_eval.interface.som import annotate_frame
                frame["image"] = annotate_frame(image, self._head_marks)
                frame["annotation_ids"] = [mark["id"] for mark in self._head_marks]
            (self._frames if travel_time is None else self._travel).append(frame)

    def _travel_tick(self) -> bool:
        """Polled by the navigator at every control step of a drive. Takes a frame at intervals,
        and stops the drive when the robot has dropped what it carried."""
        if self.env.episode_over is not None:
            return True
        now = float(self.env.elapsed_s)
        grasp = getattr(getattr(self.env, "ctx", None), "grasp", None)
        lost = grasp is not None and self._carrying is not None and getattr(grasp, "held_object_id", None) is None
        spoke = len(self.env.delivered_messages()) > self._noticed
        if lost or spoke:
            self._step(WAIT_ROW, capture="full")    # `_notice` takes the frame of the moment
        elif now - self._last_travel_frame >= TRAVEL_FRAME_S:
            self._last_travel_frame = now
            self._step(WAIT_ROW, capture="full")
            self._frame("on the way", travel_time=now)
        return self._dropped

    def _point_head(self, pan: float, tilt: float) -> None:
        """Turn the head (radians) and wait until it is there; the view is then registered."""
        self._move_joints({"head_pan": pan, "head_tilt": tilt}, HEAD_SETTLE_S)
        self._head = (math.degrees(pan), math.degrees(tilt))

    @property
    def done(self) -> bool:
        return self._done

    def status(self) -> Dict[str, Any]:
        """The current Result without acting (no time passes). Used to open and close a session."""
        if self.env.episode_over is not None:
            self._done = True
        return self._result(None)

    def _move_joints(self, target: Mapping[str, float], limit_s: float) -> None:
        """Command joint positions and wait until they are reached, at most `limit_s`; the last
        step is a full observation, so what the camera now sees is registered. An action takes
        as long as the motion takes, not a fixed allowance: a `go_to` whose arm is already folded
        starts moving at once."""
        self._step({"joints": dict(target)}, capture="state")
        measured = getattr(getattr(getattr(self.env, "ctx", None), "robot", None), "joint_state", None)
        if not callable(measured):                  # a stand-in environment: keep the fixed allowance
            self._idle(limit_s)
            return
        period, waited = 1.0 / float(self.env.config.control_hz), 0.0
        while waited < limit_s and self.env.episode_over is None:
            state = measured()
            if max(abs(float(state[name]) - float(value)) for name, value in target.items()) < JOINT_REACHED_RAD:
                break
            self._step(WAIT_ROW, capture="state")
            waited += period
        self._step(WAIT_ROW, capture="full")

    def _far(self, internal: str) -> bool:
        """Whether a thing is further from the robot than a step along the same piece of furniture."""
        where = self._where(internal)
        try:
            x, y, _yaw = self.env._base_pose()
        except Exception:
            return True
        return where is None or math.hypot(where[0] - x, where[1] - y) > CARRY_NEAR_M

    def _carry_arm(self) -> Mapping[str, float]:
        """The arm posture to drive off in while holding something: the travel posture, raised
        (the hand as level as before) when that posture would carry the thing less than
        CARRY_CLEAR_M above where it lay. The travel posture holds things at about counter height:
        a tray taken from a counter would otherwise travel at the height it rested at, which reads
        as sliding it."""
        held, robot = self._held(), getattr(getattr(self.env, "ctx", None), "robot", None)
        now = self._where(held) if held else None
        if now is None or self._picked_z is None or robot is None:
            return TRAVEL_ARM
        try:
            import numpy as np
            # The runtime facade doesn't expose Franka kinematics.
            from evaluation_benchmarks.robots.franka_kinematics import rfranka_arm_model
        except ImportError:
            return TRAVEL_ARM                       # no simulator behind this session
        arm, state, frame = rfranka_arm_model(), robot.joint_state(), np.eye(4)   # the arm's own frame: z is up
        folded = [TRAVEL_ARM[name] for name in TRAVEL_ARM]
        tool = arm.tool_frame(folded, base=frame)
        hand_now = arm.tool_frame([float(state[name]) for name in TRAVEL_ARM], base=frame)[2, 3]
        short = CARRY_CLEAR_M - (now[2] + (tool[2, 3] - hand_now) - self._picked_z)
        if short <= 0:
            return TRAVEL_ARM
        raised, ok, _position_error, _rotation_error = arm.ik(
            tool[:3, 3] + np.array([0.0, 0.0, short]), rotation=tool[:3, :3], q0=folded, base=frame)
        return dict(zip(TRAVEL_ARM, (float(v) for v in raised))) if ok else TRAVEL_ARM

    def _let_rest(self, internal: str) -> None:
        """Part of `place`: wait until what was set down has lain still for SETTLE_S, so that the
        episode has registered where it rests before the tool returns."""
        def where():
            try:
                return tuple(float(v) for v in self.env.ctx.registry.position(internal))
            except Exception:
                return None
        still, waited, last = 0.0, 0.0, where()
        while still < SETTLE_S and waited < SETTLE_LIMIT_S and self.env.episode_over is None:
            self._idle(0.25)
            waited += 0.25
            now = where()
            moved = last is None or now is None or math.dist(now, last) > SETTLE_STILL_M
            still, last = (0.0 if moved and now is not None else still + 0.25), now

    def _idle(self, seconds: float) -> None:
        steps = max(1, int(round(seconds * float(self.env.config.control_hz))))
        for i in range(steps):
            if self.env.episode_over is not None:
                return
            self._step(WAIT_ROW, capture="full" if i == steps - 1 else "state")

    def _command(self, command: Mapping[str, Any], while_pending=None) -> Mapping[str, Any]:
        """Issue one structured command and return its final acknowledgement. `while_pending` is
        called about once a second for as long as the simulator has not settled the command."""
        if self.env.episode_over is not None:
            return {"ok": False, "error": "episode over"}
        info = self._step({"command": dict(command)})
        acks = [a for a in (info.get("command_acks") or []) if a.get("type") == command["type"]]
        self.last_ack: Mapping[str, Any] = acks[-1] if acks else {}     # evaluator-side diagnosis only
        ack = acks[-1] if acks else {"ok": False, "error": "no acknowledgement"}
        waited = 0.0
        period = 1.0 / float(self.env.config.control_hz)
        beat = 0
        while ack.get("status") == "pending" and waited < PENDING_LIMIT_S and self.env.episode_over is None:
            self._step(WAIT_ROW, capture="state")
            waited += period
            for update in self._obs.get("action_results") or []:
                if update.get("action_id") == ack.get("action_id"):
                    ack = update
            beat += 1
            if while_pending is not None and ack.get("status") == "pending" and beat % int(round(1.0 / period)) == 0:
                before = float(self.env.elapsed_s)
                while_pending()
                waited += float(self.env.elapsed_s) - before
        if ack.get("status") == "pending":
            ack = {**ack, "ok": False, "error": "timeout"}
        self.last_ack = ack
        self._observe()
        return ack

    def _within_reach(self, internal: str, attempt) -> Mapping[str, Any]:
        """Run a manipulation command; while its target is just out of reach, close in and retry.
        Part of the skill, as a person shuffles half a step closer: the base moves only straight
        towards the target, a few centimetres at a time, and only while its body stays clear."""
        ack = attempt()
        closer = getattr(self.navigator, "closer", None)
        for _ in range(REACH_TRIES):
            if ack.get("ok") or "outside_operable_area" not in self._text(ack) or closer is None:
                break
            if not closer(self.env, internal, REACH_STEP_M):
                break
            self._observe()
            ack = attempt()
        return ack

    def _place_command(self, internal: str, relation: str, beside: Optional[str] = None) -> Dict[str, Any]:
        """The simulator's place command for an entity. The simulator models a dish or a tray as
        something an object rests `on`, and a box or a drawer as something it goes `in`; for the
        agent these are one act, so `on` and `in` are interchangeable where only one exists."""
        # A table is one entity for the agent but two targets in the simulator: its surface (things
        # go on it) and the object itself (things go near it).
        surface = self._surface_target.get(internal)
        target_id = surface or self._place_target.get(internal, internal)
        offered = self._relations.get(target_id) or ()
        if relation not in offered:
            other = "in" if relation == "on" else "on"
            if other in offered:
                relation = other
        command = {"type": "place", "target_id": target_id, "relation": relation}
        if beside is not None and relation == "on":
            command["beside"] = beside              # the spot on the target nearest to this thing; inside a thing there is no such choice
        return command

    def _stance(self, key: Tuple[Any, ...], lying: Optional[str] = None) -> Optional[Mapping[str, Any]]:
        """Where the episode's reference stood for an action (`hera_eval.reference.known`), if it took it."""
        if self.known is None or self.navigator is None:
            return None
        try:
            base = self.env._base_pose()[:2]
        except Exception:
            return None
        return self.known.stand(key, base, self._where(lying) if lying else None)

    def _known_set_down(self, internal: str, relation: str, beside: Optional[str]
                        ) -> Tuple[Optional[Mapping[str, Any]], List[List[float]]]:
        """Where the reference stood and let go when it set the held object down on or in this
        thing (`hera_eval.reference.known`): its release point has to lie within the thing named."""
        held = self._held()
        if self.known is None or self.navigator is None or held is None:
            return None, []
        try:
            from hera_eval.reference.conversion import placement_service
            service = placement_service(self.env)
            x, y, _yaw = self.env._base_pose()
            if internal == "floor":
                boxes = [((x - FLOOR_SPOT_M, y - FLOOR_SPOT_M, 0.0), (x + FLOOR_SPOT_M, y + FLOOR_SPOT_M, 0.0))]
            else:
                target = self._place_command(internal, relation, beside)["target_id"]
                surface = service._surfaces().get(target)
                regions = service._interiors(include_static=False).get(target) or service._static_interiors().get(target)
                if surface is not None:
                    low, high = surface["poly"].min(0), surface["poly"].max(0)
                    boxes = [((low[0], low[1], surface["z"]), (high[0], high[1], surface["z"] + SPAN_ABOVE_SURFACE_M))]
                elif regions:
                    boxes = [(g["world_low"], g["world_high"]) for g in regions]
                else:
                    boxes = [service._bounds(target)]
        except Exception:
            return None, []

        def spans(point) -> bool:
            return any(all(float(lo[i]) - margin <= point[i] <= float(hi[i]) + margin
                           for i, margin in enumerate((SPAN_MARGIN_M, SPAN_MARGIN_M, SPAN_HEIGHT_M)))
                       for lo, hi in boxes)
        return self.known.set_down(held, beside, (x, y), spans, internal)

    def _stand_at(self, stance: Optional[Mapping[str, Any]]) -> None:
        """Part of a skill: go and stand where this action is known to work from."""
        if stance is None:
            return
        x, y, yaw = self.env._base_pose()
        turn = abs((math.radians(float(stance["yaw_deg"])) - yaw + math.pi) % (2 * math.pi) - math.pi)
        away = math.hypot(stance["xy"][0] - x, stance["xy"][1] - y)
        if away <= STANCE_NEAR_M and turn <= STANCE_NEAR_RAD:
            return
        limit = getattr(self.navigator, "skills_drive_m", None)
        if limit is not None and away > limit:
            return                      # not the skill's to travel there: it works from where the robot stands
        self._move_joints({**TRAVEL_ARM, "head_pan": TRAVEL_HEAD[0], "head_tilt": TRAVEL_HEAD[1]}, TRAVEL_SETTLE_S)
        self.navigator.pose_hint = stance
        self.navigator.go_to(self.env, entity=None, room=None)
        self._observe()

    def _unreached_spot(self) -> Optional[Tuple[float, float]]:
        """Where the simulator would have set the object down had the arm reached (evaluator side)."""
        if self.navigator is None:
            return None
        try:
            from hera_eval.reference.conversion import placement_service
            spot = (placement_service(self.env).receipt or {}).get("unreached")
            return (float(spot[0]), float(spot[1])) if spot else None
        except Exception:
            return None

    @staticmethod
    def _text(ack: Mapping[str, Any]) -> str:
        return " ".join(str(ack.get(k) or "") for k in ("error", "reason", "detail"))

    def _held(self) -> Optional[str]:
        return self._obs.get("held_object")

    def entity_for_target(self, target_id: str) -> Optional[str]:
        """Public name of the entity a simulator placement target belongs to (evaluator side)."""
        for mapping in (self._surface_target, self._place_target):
            for internal, tid in mapping.items():
                if tid == target_id:
                    return self.registry.public_name(internal)
        return None

    def _perceive(self, internal, category, kind, **attributes):
        name = None
        if self.blind and not self.registry.public_name(internal):
            if internal in self._fixtures:
                category = _noun(getattr(self._fixtures[internal], "semantic_class", None) or category)
                kind = "appliance"
            elif internal.startswith("seat:"):
                seat = (self.episode.get("seats") or {}).get(internal[5:], {})
                category, kind = _noun(seat.get("kind") or "seat"), "furniture"
            elif kind != "appliance" and self._classes.get(internal) in self._pickable:
                kind = "object"
            elif kind == "object":
                kind = "furniture"
            if kind == "appliance":
                device, sep, _ = internal.partition(".")
                if device not in self._blind_devices:
                    self._blind_devices[device] = self.registry.next_name("appliance")
                name = self._blind_devices[device]
                if sep:
                    self._blind_parts[device] = self._blind_parts.get(device, 0) + 1
                    name += f".part_{self._blind_parts[device]}"
        return self.registry.perceive(internal, category, kind, name=name, **attributes)

    def _refresh(self, obs: Mapping[str, Any]) -> None:
        """Take in an observation: remember it and register everything newly perceived."""
        merged = dict(self._obs)
        merged.update(obs)
        if not obs.get("images"):                   # state-only steps carry no images or discovery
            merged["images"] = self._obs.get("images") or {}
        self._obs = merged
        head = (obs.get("images") or {}).get("head_rgbd")
        tracker = view = None
        if self.blind:
            import numpy as np
            from hera_eval.interface import som
            tracker = som.perception(self.env)
            if isinstance(head, np.ndarray):
                view = som.HeadView.from_capture(self.env, obs, head.shape[:2])
        appliances = {m["appliance_id"]: m for m in obs.get("observed_mechanisms") or []}
        states = {a["appliance_id"]: a for a in obs.get("appliance_states") or []}
        for internal, row in appliances.items():
            if self.registry.public_name(internal) is None:
                self._perceive(internal, _noun(row.get("class") or self._classes.get(internal) or internal),
                               "appliance")
        for row in obs.get("known_objects") or []:
            internal = row["object_id"]
            if self.blind:
                if internal.startswith("person:") or self._irrelevant_static(internal):
                    continue
                record = getattr(tracker, "known", {}).get(internal, {})
                if (record.get("how") and not self.registry.public_name(internal)
                        and (internal == self._held() or internal not in getattr(tracker, "visible_now", ()))):
                    continue  # Simulator presets may mark an object known without a sighting.
                if row.get("class"):
                    self._classes.setdefault(internal, row["class"])
            category = _noun(row.get("class") or self._classes.get(internal) or "thing")
            door = (states.get(internal) or {}).get("door_state")
            self._perceive(internal, category, "appliance" if internal in appliances else "object",
                           open=None if self.blind or door not in ("open", "closed") else door == "open")
        surfaces = self.episode.get("surfaces") or {}
        for row in obs.get("placement_targets") or []:
            target_id = row["target_id"]
            if target_id.startswith("person:"):
                continue                            # people are not things the agent can name
            kind = {"surface": "surface", "container": "container", "interior": "container"}.get(row.get("kind"), "object")
            self._relations[target_id] = tuple(row.get("relations") or ())
            if target_id.startswith("surface:floor:"):
                if target_id not in self._floors:
                    self._floors.append(target_id)
                if self.registry.public_name("floor") is None:
                    self.registry.perceive("floor", "floor", "surface", name="floor")
                continue
            if self._irrelevant_static(target_id):
                # The simulator offers every hollow mesh of the scene as something to put things in
                # (a book, a window frame, a lamp). Only real containers are things the robot can use.
                continue
            if target_id.startswith("surface:"):
                key = target_id.split(":", 1)[1]
                owner = (surfaces.get(key) or {}).get("object")
                internal = owner or target_id
                category = _noun(self._classes.get(owner) or key)
            elif target_id.startswith("static:"):
                # A fixed part of the scene ("static:kitchen:basin_0000"): named by what it is.
                internal, category = target_id, _noun(target_id.rsplit(":", 1)[-1])
            else:
                internal, category = target_id, _noun(self._classes.get(target_id) or target_id)
            if ((tracker is not None or view is not None) and self.registry.public_name(internal) is None
                    and (view is None or view.bbox(self.episode, internal, kind) is None)):
                # Some placement targets (including static basins) are admitted from scene
                # geometry or appliance telemetry without a camera line of sight.
                continue
            if target_id.startswith("surface:"):
                self._surface_target[internal] = target_id
                self._place_target.setdefault(internal, target_id)
            else:
                self._place_target[internal] = target_id
            if self.registry.public_name(internal) is None:
                self._perceive(internal, category, kind)
        if view is not None:
            for seat in sorted(self.episode.get("seats") or {}):
                internal = f"seat:{seat}"
                if not self.registry.public_name(internal) and view.bbox(self.episode, internal, "furniture"):
                    self._perceive(internal, "seat", "furniture")
        if self.blind and head is not None:
            # Bind marks to this capture. State-only steps retain the RGB and its original marks.
            self._head_marks = []
            if self._som_provider is not None and isinstance(head, np.ndarray):
                self._head_marks = self._som_provider(self.env, self, head.shape[:2])
            elif view is not None:
                self._head_marks = som.visible_annotations(self.env, self, head.shape[:2], view=view)
            visible = {mark["id"] for mark in self._head_marks}
            for internal, state in states.items():
                name = self.registry.public_name(internal)
                door = state.get("door_state")
                if name and (name in visible or (view is None and tracker is None)) and door in ("open", "closed"):
                    self.registry.get(name).open = door == "open"
        if self._map_path and self._mapped_count != len(self.registry._by_internal):
            self._write_entity_map()

    @staticmethod
    def _irrelevant_static(internal: str) -> bool:
        return internal.startswith("static:") and not any(
            word in _noun(internal.rsplit(":", 1)[-1]) for word in SCENE_CONTAINERS)

    def _write_entity_map(self):
        if self._map_path is not None:
            data = {"blind": self.blind, "entities": self.registry.mapping(), "rooms": self._room_key}
            pending = self._map_path.with_suffix(".tmp")
            pending.write_text(json.dumps(data, indent=2) + "\n")
            pending.replace(self._map_path)
            self._mapped_count = len(self.registry._by_internal)

    def _result(self, reason: Optional[str]) -> Dict[str, Any]:
        held = self._held()
        objects, furniture = self._lists()
        return result(ok=reason is None, reason=reason, time=float(self.env.elapsed_s),
                      holding=self.registry.public_name(held) if held else None, head=self._head,
                      frames=[{k: v for k, v in f.items() if k != "annotation_ids"} for f in self._frames],
                      objects=objects, furniture=furniture, sounds=list(self._sounds),
                      rooms=self.rooms, done=self._done)

    # ------------------------------------------------------------------ what the agent is told exists
    def _lists(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """The two lists of a Result: objects the robot can carry and has seen, and the fixed
        things it can use. Each row says what can be done with the thing."""
        objects, furniture = [], []
        base = None
        pose = getattr(self.env, "_base_pose", None)
        if not self.blind and callable(pose):
            try:
                base = pose()[:2]
            except Exception:
                base = None
        held = self._held()
        for internal, entity in self.registry._by_internal.items():
            target = self._surface_target.get(internal) or self._place_target.get(internal)
            offered = ("on",) if internal == "floor" else (self._relations.get(target) or ())
            can = [f"place_{r}" for r in ("on", "in") if r in offered]
            if entity.kind == "appliance":
                if entity.category in SWITCHES:
                    can += ["turn_on", "turn_off"]
                elif entity.category in START_BUTTON_APPLIANCES:
                    can += ["open", "close", "turn_on"]
                else:
                    can += ["open", "close"]
            row: Dict[str, Any] = {"id": entity.name}
            pickable = entity.kind == "object" and self._classes.get(internal) in self._pickable
            if not self.blind:
                row["category"] = entity.category
                where = None if internal == "floor" else self._where(internal)
                if where is not None:
                    room = self.room_at(where[0], where[1])
                    if room is not None:
                        row["room"] = room
                if pickable and internal != held:
                    support = self._support_of(where)
                    if support is not None:
                        row["on"] = support
                    if where is not None and base is not None:
                        row["distance"] = round(math.hypot(where[0] - base[0], where[1] - base[1]), 1)
            if entity.open is not None and (not self.blind or not pickable):
                row["open"] = bool(entity.open)
            if pickable:
                if internal != held:
                    reach = self._reachable(internal)
                    if reach is not None:
                        row["reachable"] = reach
                row["can"] = ["pick"] + can
                objects.append(row)
            else:
                row["can"] = can
                furniture.append(row)
        return objects, furniture

    def _where(self, internal: str) -> Optional[Tuple[float, float, float]]:
        """Evaluator side: where a thing is (x, y, bottom z), for the room and distance told to the agent."""
        if internal.startswith("seat:"):
            seat = (self.episode.get("seats") or {}).get(internal.split(":", 1)[1]) or {}
            return (float(seat["xy"][0]), float(seat["xy"][1]), 0.0) if seat.get("xy") else None
        try:
            low, high = self.env.ctx.registry.bbox(internal)
            return (float(low[0] + high[0]) / 2, float(low[1] + high[1]) / 2, float(low[2]))
        except Exception:
            pass
        for surface in (self.episode.get("surfaces") or {}).values():
            if surface.get("object") == internal and surface.get("polygon"):
                xs, ys = [p[0] for p in surface["polygon"]], [p[1] for p in surface["polygon"]]
                return (sum(xs) / len(xs), sum(ys) / len(ys), float(surface.get("top_z") or 0.0))
        placement = (self.episode.get("placements") or {}).get(internal) or {}
        return tuple(float(v) for v in placement["xyz"][:3]) if placement.get("xyz") else None

    def _support_of(self, where: Optional[Tuple[float, float, float]]) -> Optional[str]:
        """The public name of the surface a point rests on, if it is one the robot knows."""
        if where is None:
            return None
        for surface in (self.episode.get("surfaces") or {}).values():
            polygon, top = surface.get("polygon"), surface.get("top_z")
            if polygon and top is not None and abs(where[2] - float(top)) <= ON_TOLERANCE_M \
                    and _inside(polygon, where[0], where[1]):
                return self.registry.public_name(surface.get("object"))
        return None

    def _reachable(self, internal: str) -> Optional[bool]:
        """Whether `pick` would reach the thing from here: the same measure the skill itself uses."""
        try:
            area = _runtime_api().operable_area()
            low, high = self.env.ctx.registry.bbox(internal)
            arm_base, floor_z = area.robot_arm_base(self.env.ctx.robot)
            return bool(area.measure(arm_base, floor_z, low, high, internal).ok)
        except Exception:
            return None

    def shutdown(self) -> None:
        """Evaluator side: close the action log (and what direct control still has open)."""
        try:
            if getattr(self.manipulator, "direct", False):
                self.manipulator.stow(self, move=False)
            if callable(getattr(self.navigator, "close_leg", None)):
                self.navigator.close_leg(self.env)
        except Exception:
            pass                                    # a log row less; the episode's own files are written
        if self._log is not None:
            self._write_entity_map()
            self._log.close()
            self._log = None
