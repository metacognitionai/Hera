"""NaVid behind `navigate`: HERA_NAVIGATOR=navid. The leg is `navigator.ModelNavigator`'s; this file
holds only what differs from Uni-NaVid (`hera_eval/models/navigation/uninavid.py`, the same authors' later model).

NaVid (arXiv 2402.15852, RSS 2024; the public checkpoint
`navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split`) takes one forward RGB video stream
and a sentence, and answers with one sentence that names one action and its size ("move forward
75 cm", "turn left 30 degrees", "stop"). Everything here is taken from the authors' VLN-CE
evaluation (github.com/jzhzhang/NaVid-VLN-CE, `agent_navid.py` and `vlnce_task_navid_r2r.yaml`):

  camera    as Uni-NaVid's (one RGB view, 640 x 480, 1.25 m above the floor, looking ahead), but
            90 degrees wide, not 120;
  actions   forward is 0.25 m, left and right are 30 degrees. The answer is executed as
            min(3, size / 25 cm) forward steps or min(3, size / 30 degrees) turn steps, then the
            model is asked again. An answer in which no action and size can be read, or whose size
            is below one step, is executed as one of forward, left and right drawn at random: the
            authors' agent does this (they note it is "primarily unused"); the row of the leg
            says so (`random`);
  history   the model sees a frame after every executed step, and every frame of the video at
            every call (four tokens each, the latest also at 64 tokens). Only the new frames are
            sent with a call; the server keeps the vision encoder's output for the earlier ones.
            The authors start a new video with every instruction, so a leg starts a new one.

The sentence is the one the other models are given ("Go to the <category>." / "Go to the
<room>."); the server puts it into the authors' prompt. `stop` ends the leg where the base stands;
whether that is an arrival is the evaluator's rule, as for every model.
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Mapping, Tuple

from hera_eval.models.navigation.navigator import Model, NavigationCameras
from hera_eval.models.navigation.uninavid import CAMERA_HEIGHT_M, IMAGE_SIZE, STEP, payload

FOV_DEG = 90.0                  # horizontal (vlnce_task_navid_r2r.yaml and _rxr.yaml RGB_SENSOR HFOV)
MAX_STEPS = 3                   # of one answer (agent_navid.py: min(3, ...))
UNIT = {"forward": 25, "left": 30, "right": 30}     # cm and degrees per step, as agent_navid.py divides


def cameras() -> NavigationCameras:
    return NavigationCameras(views=("front",), yaws=(0,), height=CAMERA_HEIGHT_M, size=IMAGE_SIZE,
                             fov_deg=FOV_DEG, name="navid")


def read(text: str) -> Tuple[Any, int]:
    """The action an answer names and how many steps of it: NaVid_Agent.extract_result and act."""
    text = text[:-1]                                # the authors drop the last character, the full stop
    if "stop" in text:
        return "stop", 0
    for action in ("forward", "left", "right"):     # the order the authors look for them in
        if action in text:
            size = re.search(r"-?\d+", text)
            return (action, max(0, min(MAX_STEPS, int(float(size.group()) / UNIT[action])))) if size else (None, 0)
    return None, 0


def moves(reply: Mapping[str, Any]) -> Tuple[List[List[float]], bool, Dict[str, Any]]:
    """The base moves an answer stands for, and whether it is a stop."""
    text = reply["text"]
    if not isinstance(text, str) or len(text) > 200:
        raise ValueError("expected one sentence")
    action, count = read(text)
    if action == "stop":
        return [], True, {"text": text, "actions": ["stop"]}
    if action is None or count == 0:
        action = random.choice(("forward", "left", "right"))
        return [list(STEP[action])], False, {"text": text, "actions": [action], "random": True}
    return [list(STEP[action]) for _ in range(count)], False, {"text": text, "actions": [action] * count}


NAVID = Model("navid", "http://127.0.0.1:18085", cameras, True,
              lambda frames, views: frames + views, payload, lambda frames: [], moves)
