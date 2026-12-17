"""StreamVLN behind `navigate`: HERA_NAVIGATOR=streamvln. The leg is `navigator.ModelNavigator`'s;
this file holds only what differs from NavGPT-3.

StreamVLN (arXiv 2507.05240; the public checkpoint
`StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln`) takes one forward RGB video stream and a
sentence, and answers each turn of a running dialogue with a few actions out of forward, left,
right and stop. Everything here is taken from the authors' VLN-CE evaluation
(github.com/InternRobotics/StreamVLN, `streamvln/streamvln_eval.py` and `config/vln_r2r.yaml`):

  camera    one RGB view, 640 x 480, 79 degrees wide, 1.25 m above the floor, looking ahead (the
            model's own processor then resizes it to 384 x 384). The released evaluation also
            passes depth, pose and intrinsics, but the released model never reads them (see
            `servers/streamvln/serve.py`); none is taken or sent here;
  actions   forward is 0.25 m, left and right are 15 degrees; every action of an answer (four as
            a rule) is executed, then the model is asked again;
  history   the model sees a frame after every executed action. The server keeps the dialogue and
            the earlier frames (a new dialogue every 32 steps, with eight earlier frames as
            memory), so only the new frames are sent with a call. The authors start anew with
            every instruction, so a leg starts anew.

The sentence is the one NavGPT-3 is given ("Go to the <category>." / "Go to the <room>."); the
server puts it into the authors' prompt ("... Your task is to Go to the pills. Devise an action
sequence ..."). A `stop` in an answer ends the leg after the actions before it; whether that is
an arrival is the evaluator's rule, as for every model.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Tuple

from hera_eval.models.navigation.navigator import Model, NavigationCameras

IMAGE_SIZE = (640, 480)         # width, height (vln_r2r.yaml rgb_sensor)
FOV_DEG = 79.0                  # horizontal (hfov)
CAMERA_HEIGHT_M = 1.25          # the sensor position of habitat's rgbd_agent, which the configuration keeps
FORWARD_M = 0.25                # forward_step_size
TURN_RAD = math.radians(15)     # turn_angle
MOST = 32                       # an answer never runs past the 32 steps of one dialogue (num_frames)
STEP = {"forward": [FORWARD_M, 0.0, 0.0], "left": [0.0, 0.0, TURN_RAD], "right": [0.0, 0.0, -TURN_RAD]}


def cameras() -> NavigationCameras:
    return NavigationCameras(views=("front",), yaws=(0,), height=CAMERA_HEIGHT_M, size=IMAGE_SIZE,
                             fov_deg=FOV_DEG, name="streamvln")


def payload(instruction: str, frames: List[str], leg: Mapping[str, Any]) -> Dict[str, Any]:
    """One call: the sentence, the frames taken since the last call, and which leg they belong to."""
    return {"instruction": instruction, "frames": frames, "session": leg["session"], "reset": leg["calls"] == 0}


def moves(reply: Mapping[str, Any]) -> Tuple[List[List[float]], bool, Dict[str, Any]]:
    """The base moves for every predicted action up to a stop, and whether there is one."""
    actions = reply["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= MOST or any(a not in (*STEP, "stop") for a in actions):
        raise ValueError("expected forward, left, right or stop")
    steps: List[List[float]] = []
    for action in actions:
        if action == "stop":
            return steps, True, {"actions": actions}
        steps.append(list(STEP[action]))
    return steps, False, {"actions": actions}


STREAMVLN = Model("streamvln", "http://127.0.0.1:18083", cameras, True,
                  lambda frames, views: frames + views, payload, lambda frames: [], moves)
