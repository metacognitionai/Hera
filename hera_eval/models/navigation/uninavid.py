"""Uni-NaVid behind `navigate`: HERA_NAVIGATOR=uninavid. The leg is `navigator.ModelNavigator`'s;
this file holds only what differs from NavGPT-3.

Uni-NaVid (arXiv 2412.06224; the public checkpoint `uninavid-7b-full-224-video-fps-1-grid-2`)
takes one forward RGB video stream and a sentence, and answers with four words out of forward,
left, right and stop. Everything here is taken from the authors' VLN-CE evaluation
(github.com/jzhzhang/NaVid-VLN-CE, `agent_uninavid.py` and `vlnce_task_uninavid_r2r.yaml`):

  camera    one RGB view, 640 x 480, 120 degrees wide, 1.25 m above the floor, looking ahead
            (the model's own processor then resizes and centre-crops it to 224 x 224);
  actions   forward is 0.25 m, left and right are 30 degrees; the first two of the four predicted
            actions are executed, then the model is asked again;
  history   the model sees a frame after every executed action. The server keeps the video's
            features and merges old frames as the authors' online mode does (the latest 64 frames
            at four tokens each, older ones merged), so only the new frames are sent with a call.
            The authors start a new video with every instruction, so a leg starts a new one.

The sentence is the one NavGPT-3 is given ("Go to the <category>." / "Go to the <room>."); the
server puts it into the authors' prompt. A `stop` among the executed actions ends the leg where
the base stands; whether that is an arrival is the evaluator's rule, as for every model.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Tuple

from hera_eval.models.navigation.navigator import Model, NavigationCameras

IMAGE_SIZE = (640, 480)         # width, height (vlnce_task_uninavid_r2r.yaml RGB_SENSOR)
FOV_DEG = 120.0                 # horizontal (HFOV)
CAMERA_HEIGHT_M = 1.25          # RGB_SENSOR POSITION
FORWARD_M = 0.25                # FORWARD_STEP_SIZE
TURN_RAD = math.radians(30)     # TURN_ANGLE
EXECUTED = 2                    # of the four predicted actions (agent_uninavid.py: the pending list ends at two)
STEP = {"forward": [FORWARD_M, 0.0, 0.0], "left": [0.0, 0.0, TURN_RAD], "right": [0.0, 0.0, -TURN_RAD]}


def cameras() -> NavigationCameras:
    return NavigationCameras(views=("front",), yaws=(0,), height=CAMERA_HEIGHT_M, size=IMAGE_SIZE,
                             fov_deg=FOV_DEG, name="uninavid")


def payload(instruction: str, frames: List[str], leg: Mapping[str, Any]) -> Dict[str, Any]:
    """One call: the sentence, the frames taken since the last call, and which video they belong to."""
    return {"instruction": instruction, "frames": frames, "session": leg["session"], "reset": leg["calls"] == 0}


def moves(reply: Mapping[str, Any]) -> Tuple[List[List[float]], bool, Dict[str, Any]]:
    """The base moves for the first EXECUTED predicted actions, and whether a stop is among them."""
    actions = reply["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= 8 or any(a not in (*STEP, "stop") for a in actions):
        raise ValueError("expected forward, left, right or stop")
    steps: List[List[float]] = []
    for action in actions[:EXECUTED]:
        if action == "stop":
            return steps, True, {"actions": actions}
        steps.append(list(STEP[action]))
    return steps, False, {"actions": actions}


UNINAVID = Model("uninavid", "http://127.0.0.1:18081", cameras, True,
                 lambda frames, views: frames + views, payload, lambda frames: [], moves)
