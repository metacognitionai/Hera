"""NavGPT-3 (8B) behind `navigate`: HERA_NAVIGATOR=navgpt3. The leg is `navigator.ModelNavigator`'s;
this file holds only what is NavGPT-3's own.

The model is served by `servers/navgpt3/serve.py` with its upstream processor and waypoint head.
Cameras: four RGB views (front, right, back, left), the default of `NavigationCameras`.
History: the latest 16 observations of the episode are sent with every call.
Motion: the reply has eight waypoints, cumulative offsets from this observation (+x forward,
+y left, +heading counter-clockwise). As upstream, the second is executed and the model is asked again.
"""
from __future__ import annotations

import math

from hera_eval.models.navigation.navigator import Model, NavigationCameras


def validate_waypoints(waypoints):
    if not isinstance(waypoints, list) or len(waypoints) != 8:
        raise ValueError("expected eight waypoints")
    if any(not isinstance(p, list) or len(p) != 3 or
           any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in p)
           for p in waypoints):
        raise ValueError("expected finite x, y, heading waypoints")
    # Reject corrupt replies rather than sending an unbounded move to the base controller.
    if any(math.hypot(p[0], p[1]) > 3 or abs(p[2]) > 2 * math.pi for p in waypoints):
        raise ValueError("waypoints outside supported action range")
    return waypoints


def _navgpt3_moves(reply):
    # Upstream executes waypoint 2, then observes again. All eight are cumulative
    # offsets from this observation: +x forward, +y left, +heading counter-clockwise.
    waypoints = validate_waypoints(reply["waypoints"])
    return [waypoints[1]], False, {"waypoints": waypoints}


# Four views per observation; the latest 16 observations of the episode are sent with every call.
NAVGPT3 = Model("navgpt3", "http://127.0.0.1:18080", NavigationCameras, False,
                lambda history, views: (history + [views])[-16:],
                lambda instruction, history, leg: {"instruction": instruction, "history": history},
                lambda history: history, _navgpt3_moves)
