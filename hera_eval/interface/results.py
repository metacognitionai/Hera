"""The Result returned by every tool.

The set of failure reasons is closed. Nothing else is ever returned to the agent as an
explanation, so a failure can say that something was physically impossible but never what a
thing is for.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

ACTIONS = ("look", "navigate", "pick", "place", "open", "close", "turn_on", "turn_off", "wait", "finish")
RELATIONS = ("on", "in")
MAX_WAIT_S = 60.0
# Where the head camera can point, degrees. Pan is positive to the left; tilt is negative downwards.
HEAD_PAN_DEG = (-170.0, 170.0)
HEAD_TILT_DEG = (-80.0, 30.0)

REASONS = (
    "unknown_name",      # the name is not a thing the robot knows (or not a room, for navigate)
    "not_seen_there",    # the thing is no longer where the robot last saw it
    "out_of_reach",      # the target cannot be reached from where the robot stands
    "path_blocked",      # navigate found no free path or could not complete it
    "hand_full",         # pick while holding something
    "hand_empty",        # place while holding nothing
    "closed",            # the target is behind or inside something closed
    "no_room",           # no free, stable spot at the place asked for
    "not_operable",      # the thing has no part that opens, or no switch
    "not_movable",       # pick on something that cannot be carried
    "dropped",           # what the robot was holding left its hand; the tool stopped at once
    "action_failed",     # attempted and not completed, for a physical cause not listed above
    "invalid_argument",  # an argument outside the allowed set or range
    "message_pending",   # finish: someone has spoken and the message has not reached you yet; the episode goes on
    "episode_over",      # any call after the episode ended
)


def failure(reason: str) -> str:
    """Return `reason` if it is one of the allowed reasons; raise otherwise.

    Every code path that reports a failure to the agent goes through here, so an internal
    message can never leak by accident.
    """
    if reason not in REASONS:
        raise ValueError(f"not an allowed failure reason: {reason!r}")
    return reason


def result(*, ok: bool, reason: Optional[str], time: float, holding: Optional[str], head: Sequence[float],
           frames: List[Mapping[str, Any]], objects: List[Mapping[str, Any]], furniture: List[Mapping[str, Any]],
           sounds: List[str], rooms: List[str], done: bool) -> Dict[str, Any]:
    """Build a Result. `reason` must be None exactly when `ok` is True.

    `frames` are the camera frames of this tool call in the order taken, each
    `{"when": <label>, "image": <array>}`; the last one is where the tool ended. `objects` are
    the things the robot can carry and has seen. `furniture` lists known fixed things it can use.
    Both lists give the actions available for each entity in `can`."""
    if ok != (reason is None):
        raise ValueError("reason must be None exactly when ok is True")
    return {
        "ok": bool(ok),
        "reason": None if reason is None else failure(reason),
        "time": round(float(time), 3),
        "holding": holding,
        "head": [round(float(v), 1) for v in head],
        "frames": [dict(f) for f in frames],
        "objects": [dict(e) for e in objects],
        "furniture": [dict(e) for e in furniture],
        "sounds": [str(s) for s in sounds],
        "rooms": list(rooms),
        "done": bool(done),
    }
