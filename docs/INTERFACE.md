# The HERA planning interface

An agent controls a household robot through ten tools. The world is a simulated home in which
things happen because of what the robot does: people move, ask for something else, objects slip
or disappear. The interface is built for a general tool-using agent: every tool shows what
happened, and the agent decides where to look.

## Tools

| Tool | What it does | Succeeds when |
|---|---|---|
| `look(pan, tilt)` | Points the head camera (degrees; pan positive to the left, tilt negative downwards) | always |
| `navigate(target)` | Drives to a thing, or into a room | the robot is in the room, or where it can work on the thing |
| `pick(target)` | Picks up an object | the robot holds it |
| `place(relation, target, next_to=None)` | Puts the held object `on` or `in` a thing; with `next_to`, at the free spot of the target nearest to another thing | the object rests there |
| `open(target)`, `close(target)` | Moves a door, a drawer, a lid | the part is open / closed |
| `turn_on(target)`, `turn_off(target)` | Works a switch (a button, a knob) | the thing is on / off |
| `wait(seconds)` | Stands still while time passes | always |
| `finish()` | Says the work is done | no message is still undelivered |

There are no coordinates and the robot does not speak. Each verb changes one state. Parts of a device have
their own IDs, so `open("appliance_1.part_2")` addresses the part with that label.

The names follow earlier benchmarks: BEHAVIOR-1K's primitives (`NAVIGATE_TO`, `GRASP`,
`PLACE_ON_TOP`, `PLACE_INSIDE`, `OPEN`, `CLOSE`, `TOGGLE_ON`, `TOGGLE_OFF`), PARTNR's tools
(`Navigate`, `Pick`, `Place[object, relation, furniture, next_to, reference]`, `Open`, `Close`,
`PowerOn`, `PowerOff`, `Wait`, `Done`) and ALFRED's actions. As in PARTNR, `pick` and `place`
ask only that the thing be within reach, not that the robot face it.

## What a tool returns

```
ok          whether the action was carried out
reason      why not: one of a closed set (below)
time        seconds since the start
holding     what the robot holds
head        where the head camera points (pan, tilt)
frames      camera frames of this call, in order; the last is where it ended
objects     perceived carryable things (id, can, and reachable when measured for an unheld object)
furniture   perceived fixed things and the floor (id, can, and open when observed)
sounds      what it hears now (an alarm)
rooms       room IDs available for navigation
done        the episode is over
```

Frames: one where the tool ended; up to eight spread evenly over a drive; and one for each moment
the robot itself senses something (it lost what it held, someone spoke, a sound started). No
frame is taken because a hidden event fired: that would tell the agent that it fired.

Blind entity mode is the v2 default (`HERA_BLIND_ENTITIES=1`). Head frames show Set-of-Mark boxes
and IDs on visible entities. Inspect the labeled frames to identify objects and furniture, locate
them, and associate rooms with IDs such as `room_1`. IDs persist across sightings. The evaluator
writes their translations to `entity_map.json` and records each frame's annotation IDs in
`actions.jsonl`.

Set `HERA_BLIND_ENTITIES=0` to reproduce the legacy interface with category-based names, spatial
fields, the initial fixture inventory, and discovery of objects within reach.

`can` lists what can be done with a thing:
`pick`, `place_on`, `place_in`, `open`, `close`, `turn_on`, `turn_off`. People are not things:
they cannot be named in a tool call. To give something to a person the agent puts it at a
place by them, which it has to find by looking.

Failure reasons: `unknown_name`, `not_seen_there`, `out_of_reach`, `path_blocked`, `hand_full`,
`hand_empty`, `closed`, `no_room`, `not_operable`, `not_movable`, `dropped`, `action_failed`,
`invalid_argument`, `message_pending`, `episode_over`. A skill retries inside itself (another
spot, a step closer); the agent sees success or one reason.

## What people say

Speech is not part of a tool result. It reaches the agent as a message of its conversation,
written as coming from that person:

    [A, 82 s] "These aren't mine."

The letter stays with the person for the episode. Two ways of delivering a message are evaluated:

- **steer**: the message is injected into the running turn; the agent reads it before its next
  tool call.
- **queue**: the message is delivered after the agent's turn has ended, and starts the next one.

Tools behave identically in both. `finish` does not end the episode while a message is
undelivered. An agent that ends its turn without `finish` leaves the robot standing until
someone speaks or the time limit is reached.

## Tools and events

Time passes only while a tool runs; the agent's thinking is free. Events are checked at every
simulation step, so one can fire in the middle of any tool.

| What happens | The running tool | How the agent learns of it |
|---|---|---|
| Someone speaks | goes on | a message; a frame |
| The held object slips | stops at once, `dropped` | `holding` is empty; a frame |
| An object is moved, removed, or appears | goes on | by looking |
| A person moves, leaves, arrives | goes on | by looking |
| A door is shut by someone | `navigate` returns `path_blocked` | the reason |
| An alarm starts | goes on | `sounds`; a frame |
| The time limit | ends | `episode_over` |
| The task is complete | goes on | nothing: the agent decides when to `finish` |

`place` returns only after the object has come to rest and the episode has registered where,
so whatever the set-down causes (a person's reply) has happened by the time it returns.

## Scoring

The official scorer (`simulator/src/evaluation_benchmarks/hera_scoring`, rules 1.3.3) reads the
episode's native log. It is not changed by this interface. A skill's success condition is the
same predicate the episode's events and the scorer use (an object rests in a volume, on a
surface, within a radius of an anchor), so "the tool says it is done" and "the scorer accepts
it" are one fact.

## What is assisted, and what changes when it is not

With assisted skills (the main setting) navigation follows a shortest path, `pick` attaches the
object, and `place` chooses a spot that satisfies the relation. Names, the two lists, and the
guarantee that a successful tool has achieved its condition exist only for assisted skills. A
skill run by a model (a manipulation policy, a navigation model) receives camera images and a
sentence, and returns when it has finished, whatever it achieved.

`pick` can be run by a manipulation model: `HERA_MANIPULATOR=pi05` puts π0.5 (`pi05_droid`)
behind it (`hera_eval/models/manipulation/manipulator.py`; the default, `assisted`, changes nothing). The base stands where
the assisted pick stands. The model is sent "pick up the <category>", the head and wrist images
and the arm's joint and gripper positions, and moves the arm for at most 75 inferences of 8
control steps at 15 Hz (40 s). The pick has succeeded when the simulator measures contact on
both fingers and the thing has risen 3 cm, for 5 control steps running; otherwise it returns
`action_failed`. By default `place`, `open`, `close`, `turn_on` and `turn_off` stay assisted, so a
measured hold is handed over to the assisted grasp, which carries the thing from then on. Each attempt
is a row of `manipulation.jsonl` (evaluator side). The arm starts from DROID's reset posture, or
with `HERA_MANIPULATOR_READY=inspect` (also read as `HERA_PI05_READY`) from the raised
inspection posture.

`HERA_MANIPULATOR_SKILLS` hands more skills to the model (a list of `pick`, `place`, `open`,
`close`, `turn_on`, `turn_off`, or `all`; default `pick`). The attempt is the same loop: the
base at the primitive's stance for the call, the same start posture, 40 s, one sentence by a fixed
rule from public category names ("put the apple in the blender", "put the book on the dining table
next to the laptop", "open the fridge", "turn off the cooktop"), one row. Success is measured in
the simulator by one rule per skill, written out in `hera_eval/models/manipulation/manipulator.py`: a set-down starts with
the thing carried by the primitive's attachment, is let go when the model opens the gripper, and
succeeds when the thing has come to rest on or in the target named (and within 1.2 m of the thing
to be next to); a door or a switch succeeds when its joint reads the new state for 5 control steps,
its holding drive replaced for the attempt by the passive drive of its asset so that only contact
moves it. An attempt that cannot be judged is logged as void. With `HERA_MANIPULATOR_THEN=assisted`
the primitive completes every call after the attempt. `hera_eval/reference/manipulation_instructions.jsonl`
is the fixed list of the 82 calls of the 19 reference episodes (36 pick, 36 place, 3 open, 3 close,
2 turn_on, 2 turn_off) with their sentences; `hera_eval/scoring/manipulation_scores.py` counts a run against it.

`HERA_MANIPULATOR_CAMERAS=droid` gives each model the camera inputs of its DROID checkpoint in
place of the head camera (`head`, the default, keeps the earlier input): two exterior cameras fixed
to the robot left and right of the workspace (`hera_eval/models/manipulation/exterior.py`: 0.10 m ahead of the arm
base, 0.55 m to either side, 0.90 m above it, looking at a point 0.55 m ahead and 0.45 m up;
horizontal field of view 100.8 degrees, 16:9) and the wrist camera. π0.5 and GR00T are sent the
left exterior view and the wrist view, Cosmos3 both exterior views and the wrist view, each at its
own resolution.

`HERA_MANIPULATOR=cosmos3` puts Cosmos3-Edge-Policy-DROID behind `pick` in the same attempt:
the same sentence, start posture, 40 s, measurement of a hold and row. Only what a model needs
differs (`hera_eval/models/manipulation/cosmos3.py`): its server lays the wrist image and two exterior images out as
one picture, and both exterior places get the head image; it answers with 32 rows of absolute
joint angles at 15 Hz, of which the first 8 are executed as joint targets before it is asked
again. A further model is one more `Model` in `hera_eval/models/manipulation/manipulator.py`'s `models()`.

`HERA_MANIPULATOR=gr00t` puts GR00T N1.7 (`nvidia/GR00T-N1.7-DROID`) behind `pick`, again in the
same attempt (`hera_eval/models/manipulation/gr00t.py`). Besides the two images (180 x 320), the joint angles and the
gripper closure, this checkpoint takes the pose of the arm's flange, which is computed from the
joint angles. It predicts 40 steps at 15 Hz of joint positions relative to the state it was sent;
its own processor turns them into absolute joint angles in radians, of which the first 8 are
executed as joint targets before it is asked again.

`navigate` can be run by a navigation model: `HERA_NAVIGATOR=navgpt3`, `uninavid` or `omninav`
(`hera_eval/models/navigation/navigator.py`; the default, `planner`, changes nothing). A leg is the same for every
model: the model is sent a sentence and camera images and answers with base moves, until the
base is within 0.8 m of the thing or in the room, or a budget runs out. Two rules make the
robot's rectangular body behave as the bodies these models were trained with (both on by
default; `HERA_NAVIGATOR_BACKOUT=0` and `HERA_NAVIGATOR_SLIDE=0` switch them off for comparison):

- Start. A base that stands against something backs straight out 0.35 m before the model is
  asked, exactly as the planner's drives start (`navigation.back_out`). The leg, its reference
  path and its scores start from there (`backed_out_m` in the leg's row).
- Sliding. A move is carried out up to the first new contact; what is left of it continues along
  the obstacle (its component along the nearest free direction within 75 degrees), and a turn
  blocked by a corner of the body is completed after a step aside of at most 0.20 m
  (`ModelNavigator._slide`, which states the rule exactly). Each call's row keeps what was
  asked, what was done and whether it slid.

The sentence is "Go to the <category>." With `HERA_NAVIGATOR_INSTRUCTIONS=<json file>` it is a
route instruction instead, for reference replays: `{episode: [{"call": n, "instruction": "..."}]}`,
`n` counting the episode's navigate calls from 0 (an entry may name its `target` category, which
is then checked). A call without an entry is skipped and logged as skipped.
`hera_eval/reference/route_instructions.py` makes the file: a replay with `HERA_ROUTE_FACTS=1` records for every
navigate call the planner's route, its rooms, doorways, turns and the large things it passes,
and a sentence is built from each record by fixed rules. Each leg is a row of `navigation.jsonl`
(evaluator side); `hera_eval/scoring/navigation_scores.py` reports SR, SPL and nDTW over them.


## The sentence a model is given: `instruction`

In an agent's run, every tool whose skill a model carries out takes one more string argument,
`instruction`: the sentence that model receives, written by the agent. It applies to `pick`,
`place`, `open`, `close`, `turn_on`, `turn_off` for the skills handed to a manipulation model
(`HERA_MANIPULATOR_SKILLS`; `all` for an agent's run), and to `navigate` with a navigation model
(`PlanningSession.instructed`). The other arguments stay: the target brings the base to its
stance and is what the call is judged by; the model is not shown it. The tool's description
tells the agent how to write the sentence (`hera_eval/interface/tools.py`: for manipulation a short
imperative as in DROID, with examples; for navigation a route instruction, laid out as the
description of NavGPT-3's own `navigate_by_instruction`). With primitives or direct control the
tool list is exactly as without a model, and a call that brings `instruction` to such a tool is
refused.

A call from an agent (through the service) without `instruction`, or with an empty one, fails
with `invalid_argument`: no sentence is made up in its place. Evaluator replays, which call the
session directly, may leave it out; the model then gets the fixed rule's sentence ("pick up the
<category>", "Go to the <category>.", or a route instruction from `HERA_NAVIGATOR_INSTRUCTIONS`).
Each attempt's row (`manipulation.jsonl`, `navigation.jsonl`) has the sentence in `instruction`
and who wrote it in `instruction_by` (`planner` or `rule`); `actions.jsonl` has it among the
call's arguments.

With `HERA_MANIPULATOR_CAMERAS=droid`, an exterior camera whose place is inside a wall or a
piece of furniture is pulled towards the arm base until a 5 cm ball at its centre is free
(`hera_eval/models/manipulation/exterior.py`); the attempt's row says how far (`exterior_pulled_m`).

## Direct control: the agent in the place of a model

Two more values of the same switches put the agent itself where a navigation model or a
manipulation model would be (`hera_eval/models/direct.py`). They are independent. Episodes, the other
tools and the scorer are the same; with neither set, nothing changes.

`HERA_NAVIGATOR=direct`: the agent has no `navigate`. In its place:

| Tool | What it does | Succeeds when |
|---|---|---|
| `drive(forward_m, left_m, turn_deg, toward=None)` | One move of the base from where the robot stands and faces: metres ahead, metres to the left, degrees to the left; at most 1 m, 1 m and 90 degrees per call | the whole move was made |

The move goes through the collision check of the navigation models (`ModelNavigator._slide`, without the slide):
straight there, turning on the way, cut at the first new contact, never a way round. A cut move
returns `path_blocked`. The Result adds `moved` (`forward_m`, `left_m`, `turn_deg` as measured)
and `cut_short`, and has one frame: the head camera after the move, wherever the agent last
pointed it. Nothing else is added: no map, no place of any thing, no distance. The arm is folded
before the first move of a run of moves (the body is checked in that posture). `toward` is optional
and only recorded: the name of the thing or room the agent says it is heading for. The assisted
skills shift the base to their own stance only within 0.3 m, as with a navigation model.

Each call is a row of `drive.jsonl` (start, asked, moved, end, whether cut and by what). The run
of consecutive `drive` calls with the same `toward` is a leg; when the agent named a thing or a
room it is a row of `navigation.jsonl` in the navigation models' format (`start`, `path`,
`reference`, `ok`), so `hera_eval/scoring/navigation_scores.py` reads it. A leg ends at the next tool other than
`drive`, `look` and `wait`, or when `toward` changes, and is judged where the base then stands by
the models' arrival rule (within 0.8 m of the thing, or inside the room); `arrived_at_call` is
the first call after which that rule held. A model's leg is stopped by that rule; the agent's is
not, since the tool must not tell it that it has arrived.

`HERA_MANIPULATOR=direct`: the agent has no `pick`. In its place:

| Tool | What it does | Succeeds when |
|---|---|---|
| `move_hand(dx_m, dy_m, dz_m, gripper, turn_deg=0)` | One step of the hand as seen from the robot's base (forward, left, up; at most 0.10 m each), a turn of the hand about the vertical (at most 45 degrees), then the gripper `open` or `closed` | the whole step was made (whatever the hand then touches) |

The fingertips move in a straight line at 0.1 m/s with the hand's orientation kept, by the arm's
own kinematics (the solver of the simulator's Cartesian mode `ee_delta`, called here so that a
step the arm cannot make ends where it is, `out_of_reach`, instead of bending the arm, and the
arm stops short of a straight elbow, from which it could not come back; a hand
that rests 2 cm short of where it was sent is held up by something, `action_failed`). The first call after any tool other than `move_hand`, `look` and `wait` brings
the hand out (the raised posture, `HERA_MANIPULATOR_READY=inspect`, by default; `droid` is the
other), gripper open, head pointed down at it; any such tool afterwards opens the gripper and
folds the arm. The Result adds `hand` (`x_m`, `y_m`, `z_m` of the fingertips in the base's frame
from the arm's own joint angles, `moved_m`, `gripper`, `opening`) and has two frames: `wrist`
(the camera on the hand), then the head camera.

A pick is the hold the manipulation models are measured by, checked at every control step of
every call: contact on both fingers and the thing risen 3 cm from where it lay (its height when
the fingers were last off it at the start of a call), for 5 control steps running at 15 Hz. It
is then handed to the assisted grasp exactly as after a model's pick, and `holding` names it.
While the hand is out the fingers touch the things they could pick up, as in a model's attempt.
There is no budget per object: simulated time passes as in any tool. Each time the hand was out
is a row of `manipulation.jsonl` in the models' format, with `calls`.

Both direct controls can be enabled together. Per-call limits are defined in
`hera_eval/interface/tools.py`. Direct control often requires more calls. To adjust
the default limit of 400 tool calls per episode, pass `--max-actions N` to `hera-eval serve`.
