"""OmniNav behind `navigate`: HERA_NAVIGATOR=omninav. The leg is `navigator.ModelNavigator`'s;
this file holds only what differs from NavGPT-3.

The model is the Flow Matching checkpoint of "OmniNav: A Unified Framework for Prospective
Exploration and Visual-Language Navigation" (https://github.com/amap-cvlab/OmniNav), served by
`servers/omninav/serve.py` with the released inference code. What follows is taken from that code
(`infer_ovon/ovon/configs/ovon_pano.yaml`, `infer_ovon/agent/waypoint_agent_ovon.py`):

Cameras: left, front and right (the released rig also has a back camera, which the agent never
reads), 720 x 640 with a 110 degree horizontal field of view, 0.88 m up, looking level.
History: kept by the server for one leg, which is one episode of the released agent: up to 20
earlier front views at reduced size. The client sends this step's three views only, with which
step of which leg it is.
Sentence: one of the released object-goal templates, always the same one.
Motion: the reply has five waypoints, five heading angles and five arrival scores. As released,
only the first is executed, as habitat's GO_TOWARD_POINT(theta = the first heading angle,
r = the length of the first waypoint): the base moves r along the direction theta to the left of
its heading and ends facing that direction. Then the model is asked again. The model says stop
when all five arrival scores exceed 0.5 (decided by the server, as released).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Tuple

from hera_eval.models.navigation.navigator import Model, NavigationCameras

IMAGE_SIZE = (720, 640)         # width, height (ovon_pano.yaml sim_sensors)
FOV_DEG = 110.0                 # horizontal (hfov)
CAMERA_HEIGHT_M = 0.88          # sim_sensors position


def cameras() -> NavigationCameras:
    return NavigationCameras(views=("left", "front", "right"), yaws=(math.pi / 2, 0.0, -math.pi / 2),
                             height=CAMERA_HEIGHT_M, size=IMAGE_SIZE, fov_deg=FOV_DEG, name="omninav")


def payload(instruction: str, views: List[str], leg: Mapping[str, Any]) -> Dict[str, Any]:
    """One call: the sentence, this step's three views, and which step of which leg it is."""
    return {"instruction": instruction, "leg": leg["session"], "step": leg["calls"], "views": views}


def moves(reply: Mapping[str, Any]) -> Tuple[List[List[float]], bool, Dict[str, Any]]:
    """The one base move of the first waypoint [forward m, left m, counter-clockwise rad], or none and a stop."""
    waypoints, angles, arrive, stop = reply["waypoints"], reply["angles"], reply["arrive"], reply["stop"]
    number = lambda v: not isinstance(v, bool) and isinstance(v, (float, int)) and math.isfinite(v)
    if not isinstance(stop, bool) or not all(isinstance(v, list) and len(v) == 5 for v in (waypoints, angles, arrive)) \
            or not all(isinstance(p, list) and len(p) == 2 and all(map(number, p)) for p in waypoints) \
            or not all(map(number, [*angles, *arrive])):
        raise ValueError("expected stop, five waypoints, five angles and five arrival scores")
    r, theta = math.hypot(*waypoints[0]), angles[0]
    # Reject corrupt replies rather than sending an unbounded move to the base controller.
    if r > 3 or abs(theta) > 2 * math.pi:
        raise ValueError("waypoint outside supported action range")
    said = {"waypoints": waypoints, "angles": angles, "arrive": arrive, "stop": stop}
    return ([] if stop else [[r * math.cos(theta), r * math.sin(theta), theta]]), stop, said


# The server keeps the leg's history: only the views just taken are held here and sent.
OMNINAV = Model("omninav", "http://127.0.0.1:18082", cameras, True, lambda history, views: views, payload,
                lambda history: history, moves, lambda noun: f"Go to the {noun}, then stop at the front of it.")
