"""What an agent is told: the ten tools and the task instructions.

This module is the single definition of the agent-facing surface. The service sends it to the
MCP bridge, so the tools a model sees are exactly these, whichever agent harness runs it.

Tool names and arguments follow earlier benchmarks: BEHAVIOR-1K (NAVIGATE_TO, GRASP,
PLACE_ON_TOP, PLACE_INSIDE, OPEN, CLOSE, TOGGLE_ON, TOGGLE_OFF), PARTNR (Navigate, Pick,
Place[object, relation, furniture, next_to, reference], Open, Close, PowerOn, PowerOff, Wait,
Done) and ALFRED.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

from hera_eval.interface.results import ACTIONS, HEAD_PAN_DEG, HEAD_TILT_DEG, MAX_WAIT_S, REASONS, RELATIONS

DRIVE_M, DRIVE_DEG = 1.0, 90.0            # the most one `drive` call moves and turns the base
HAND_M, HAND_DEG = 0.10, 45.0             # the most one `move_hand` call moves the hand along an axis, and turns it
GRIPPERS = ("open", "closed")


def _tool(name: str, description: str, properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": required,
                            "additionalProperties": False}}


_THING = {"type": "string", "description": "Name of a thing, exactly as listed in `objects` or `furniture`."}

TOOLS: List[Dict[str, Any]] = [
    _tool("look", "Point the head camera and return what it sees. `pan` turns the head (degrees, positive to the "
          "left, 0 straight ahead, close to 170 or -170 looks behind); `tilt` raises or lowers it (negative looks down).",
          {"pan": {"type": "number", "minimum": HEAD_PAN_DEG[0], "maximum": HEAD_PAN_DEG[1]},
           "tilt": {"type": "number", "minimum": HEAD_TILT_DEG[0], "maximum": HEAD_TILT_DEG[1]}}, ["pan", "tilt"]),
    _tool("navigate", "Drive to a thing, or into a room by name. The robot stops where it can work on the thing. "
          "Returns camera frames taken along the way.",
          {"target": {"type": "string", "description": "A name from `objects` or `furniture`, or a room name from `rooms`."}}, ["target"]),
    _tool("pick", "Pick up an object within reach. The robot holds one thing at a time. It need not face the object.",
          {"target": _THING}, ["target"]),
    _tool("place", "Put what the robot holds on or in a thing within reach; the robot need not face it. With "
          "`next_to`, it is set down on that thing at the spot nearest to another thing (for example on a table, next "
          "to a chair); `next_to` has no effect with `in`. Use `floor` as the target to put it on the floor where the robot stands.",
          {"relation": {"type": "string", "enum": list(RELATIONS)}, "target": _THING,
           "next_to": {"type": "string", "description": "Optional: a thing the spot should be close to."}},
          ["relation", "target"]),
    _tool("open", "Open a door, a drawer, a lid, or the door of an appliance, within reach.", {"target": _THING}, ["target"]),
    _tool("close", "Close a door, a drawer, a lid, or the door of an appliance, within reach.", {"target": _THING}, ["target"]),
    _tool("turn_on", "Switch on a thing that has a switch (a button, a knob), within reach.", {"target": _THING}, ["target"]),
    _tool("turn_off", "Switch off a thing that has a switch (a button, a knob), within reach.", {"target": _THING}, ["target"]),
    _tool("wait", f"Stand still for a number of seconds (at most {MAX_WAIT_S:g}) while time passes.",
          {"seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": MAX_WAIT_S}}, ["seconds"]),
    _tool("finish", "Say that everything asked of the robot is done, or cannot be done. If someone has spoken and you "
          "have not received it yet, finish fails with `message_pending`, the message reaches you, and the episode goes on.",
          {}, []),
]

# Direct control (`hera_eval/models/direct.py`): the agent does what a navigation model or a manipulation
# model does. Each stands in the place of one of the ten tools; (the tool, what its Result adds).
DIRECT = {
    "navigate": (_tool(
        "drive", f"Move the base once, from where the robot stands and faces: `forward_m` metres ahead (negative: back), "
        f"`left_m` metres to the left (negative: to the right), and a turn of `turn_deg` degrees (positive: to the left), "
        f"at most {DRIVE_M:g} m and {DRIVE_DEG:g} degrees in one call. The base goes straight there, turning as it goes, and "
        "stops early rather than touch anything: it finds no way round. The arm is folded first. Returns how far the "
        "base moved and a camera frame taken after the move.",
        {"forward_m": {"type": "number", "minimum": -DRIVE_M, "maximum": DRIVE_M},
         "left_m": {"type": "number", "minimum": -DRIVE_M, "maximum": DRIVE_M},
         "turn_deg": {"type": "number", "minimum": -DRIVE_DEG, "maximum": DRIVE_DEG},
         "toward": {"type": "string", "description": "Optional: the name of the thing or room you are heading for. "
                                                     "It is only recorded; it does not change the move."}},
        ["forward_m", "left_m", "turn_deg"]),
        "- moved, cut_short (after drive): how far the base moved (forward_m, left_m, turn_deg, measured in the direction "
        "it faced before the move), and whether the move stopped early because the robot would have touched something; "
        "the reason is then path_blocked."),
    "pick": (_tool(
        "move_hand", f"Move the hand by a small step, then open or close the gripper. `dx_m` is forward, `dy_m` to the left "
        f"and `dz_m` up, in metres as seen from the robot's base (at most {HAND_M:g} each in one call); `turn_deg` turns the "
        f"hand about the vertical (positive: to the left, at most {HAND_DEG:g}). If the arm is folded, the call first brings "
        "the hand out in front of the robot, pointing down, gripper open, and points the head camera down at it. Every "
        "tool other than move_hand, look and wait opens the gripper and folds the arm again. Returns a frame from the "
        "camera on the hand, then one from the head camera. The step ends early, with `out_of_reach`, where the arm "
        "cannot go further, and with `action_failed` where something holds the hand up. Once the fingers hold an object and have lifted it clear "
        "of where it lay, `holding` names it and it stays in the hand for the other tools.",
        {"dx_m": {"type": "number", "minimum": -HAND_M, "maximum": HAND_M},
         "dy_m": {"type": "number", "minimum": -HAND_M, "maximum": HAND_M},
         "dz_m": {"type": "number", "minimum": -HAND_M, "maximum": HAND_M},
         "gripper": {"type": "string", "enum": list(GRIPPERS)},
         "turn_deg": {"type": "number", "minimum": -HAND_DEG, "maximum": HAND_DEG}},
        ["dx_m", "dy_m", "dz_m", "gripper"]),
        "- hand (after move_hand): where the fingertips are as seen from the robot's base (x_m forward, y_m to the left, "
        "z_m up), moved_m (how far they moved in this call along x, y, z), gripper (open or closed, as commanded) and "
        "opening (how far apart the fingers are, 0 closed .. 1 open). The frame labelled `wrist` is from the camera on "
        "the hand."),
}


# A tool whose skill a model carries out (`PlanningSession.instructed`) takes one more argument: the
# sentence that model is given, written by the agent in the form the model was trained on.
MANIPULATION_SKILLS = ("pick", "place", "open", "close", "turn_on", "turn_off")
MANIPULATION_INSTRUCTION = (
    " This skill is carried out by a robot manipulation model, which is given only its camera images and the sentence "
    "you pass as `instruction`. Write it as in robot manipulation datasets such as DROID: a short imperative that names "
    "the object and, for a place, where it goes, for example \"pick up the apple\", \"put the apple in the blender\", "
    "\"open the fridge door\", \"turn off the stove\". One action per call. The base is brought to the working position "
    "before the model starts and does not move during the call; the model controls the arm and the gripper only, for at "
    "most 40 s. The other arguments are still needed: they say what the call is judged by, and are not shown to the model.")
NAVIGATION_INSTRUCTION = (
    " The drive is carried out by a vision-and-language navigation model, which is given only its camera images and the "
    "sentence you pass as `instruction`.\n\n"
    "WHAT TO PASS: a self-contained route instruction from where the robot now stands, in the style of "
    "vision-and-language navigation: the rooms to leave and enter, turns, landmarks actually seen, and where to stop, "
    "for example \"Leave the kitchen through the doorway, turn left, walk past the sofa and stop at the coffee table.\" "
    "Do not invent landmarks. `target` still names the thing or room to arrive at; it is not shown to the model.\n\n"
    "WHAT IT DOES: the model drives the robot until it judges the route finished, or until its budget for the call runs out.\n\n"
    "WHAT YOU GET BACK: camera frames taken along the way, and in `ok` whether the robot arrived at `target`.\n\n"
    "WHAT IT CANNOT DO: guarantee arrival. When `ok` is false, look at where the robot now stands and pass a new "
    "instruction for the rest of the route from there.")
_INSTRUCTION = {"type": "string", "minLength": 1,
                "description": "The sentence the model is given for this call, written as the tool's description says."}


def _instructed(tool: Dict[str, Any]) -> Dict[str, Any]:
    """The tool with the argument `instruction` added (required) and how to write it."""
    schema = tool["inputSchema"]
    how = NAVIGATION_INSTRUCTION if tool["name"] == "navigate" else MANIPULATION_INSTRUCTION
    return {**tool, "description": tool["description"] + how,
            "inputSchema": {**schema, "properties": {**schema["properties"], "instruction": _INSTRUCTION},
                            "required": [*schema["required"], "instruction"]}}


def tools(names: Sequence[str] = ACTIONS, instructed: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """The tool list for the tools a session has (`PlanningSession.tools`), in the usual order.
    Those in `instructed` take `instruction`; with none, the list is exactly as without a model."""
    own = {tool["name"]: tool for tool in [*TOOLS, *(tool for tool, _ in DIRECT.values())]}
    return [_instructed(own[name]) if name in instructed else own[name] for name in names]


def instructions(names: Sequence[str] = ACTIONS, blind: bool = False) -> str:
    """The task instructions for the tools a session has; for the ten tools, `INSTRUCTIONS`."""
    added = [text for tool, text in DIRECT.values() if tool["name"] in names]
    return _instructions(", ".join(names), "".join(line + "\n" for line in added), blind)


def _instructions(names: str, added: str, blind: bool) -> str:
    if blind:
        entities = """- furniture lists perceived fixed things and the floor. Each has an id, available actions in `can`,
  and an `open` flag when applicable.
- objects lists perceived carryable things, their ids, actions and, when available, whether they are reachable.
  Set-of-Mark bounding boxes and opaque IDs such as obj_1, furniture_1 and appliance_1 are drawn directly on
  head camera frames. Inspect the labeled frames to identify each thing, where it sits, and which rooms
  correspond to room_1, room_2 and the other room IDs. Use these IDs in tool calls. The JSON lists omit
  category names, room memberships and `on` relations."""
    else:
        entities = """- furniture: the fixed things of the home that the robot can use, known from the start: tables, counters, seats,
  appliances, containers, the floor. Each is {id, category, room, can}, where `can` lists what can be done with it
  (place_on, place_in, open, close, turn_on, turn_off), plus `open` where it has a door.
- objects: the things the robot can carry and has seen so far, each {id, category, room, on, distance, reachable, can}:
  `on` is what it was last seen resting on, `distance` is metres from the robot, `reachable` says whether it can be
  picked from where the robot stands. An object enters this list only once the camera has seen it.
  A thing is named by its category and a number. The name tells you nothing else about it: look at the frames.
  What is in a frame but in neither list (decorations, windows) cannot be acted on."""
    return f"""You control a household robot with one arm on a mobile base. People in the home ask it for things.
What they say reaches you as messages. A message starts with a letter that identifies the speaker.

Call one tool at a time and read its result and any new conversation messages before choosing the next action.
Do not batch several actions in one code execution or parallel call.

You act only through the tools: {names}. Time in the home passes only while a tool
runs. Every tool returns a result with these fields:

- ok: whether the action was carried out. An action that is carried out is not necessarily the right thing to do.
- reason: when ok is false, one of: {", ".join(REASONS)}.
- frames: camera frames taken during the action, in order; the last one is where it ended.
{entities}
- holding: what the robot holds. head: where the head camera points (pan, tilt, degrees).
- sounds: what the robot hears now (an alarm, for example). rooms: the rooms of the home.
- time: seconds since the start. done: the episode is over.
{added}
The robot knows only what its camera has seen. Things can move, appear or disappear, and people can move, while the
robot is busy or elsewhere: look again before relying on what you saw earlier. People are not valid targets: to give
something to a person, put it at a place by them. Appliances with a door (microwave, oven, dishwasher) work once
loaded and closed; a washing machine has a START button (use turn_on after loading and closing its door) and locks its
door while IN USE. Look at the status label on the appliance (IDLE, IN USE, DONE).

If finish returns message_pending and no new conversation message has arrived, end your current turn so the
conversation driver can deliver the queued request.

When everything is done, or cannot be done, call finish. Nothing else ends the episode except its time limit."""


INSTRUCTIONS = instructions()


def describe(delivery: str, names: Sequence[str] = ACTIONS, instructed: Sequence[str] = (),
             blind: bool = False) -> Dict[str, Any]:
    """The surface handed to the bridge: tool list, instructions, and how messages are delivered."""
    return {"tools": tools(names, instructed), "instructions": instructions(names, blind), "delivery": delivery}
