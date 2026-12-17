"""What the episode's own reference has already established about its geometry.

An episode file records a scripted solution: where the robot stood for every pick, set-down and
door, and the exact spot where each object was let go. The skills look those up instead of
working them out again: `pick`, `place`, `open` and `close` stand where the reference stood, and
`place` lets go where the reference let go. The agent and the reference replay use the same
table; it says how a chosen action is carried out, never which action to choose. An action the
reference never took (another place, an object that has since been moved) has no entry, and
the skill then works out a standing spot and a set-down spot by itself.

A set-down is looked up by what is being set down and by where, and `next_to` has to be the same.
Where the reference set the object into a movable thing (a box, a tray), only a set-down into
that same thing matches: it may stand elsewhere than in the reference. Otherwise the reference's
release point has to lie on or in the thing the caller names; names of fixed targets are not
compared, since the reference often gives such a set-down only as a coordinate.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from hera_eval.reference.conversion import convert

SAME_SPOT_M = 0.15           # an object this close to where the reference picked it up is "still there"
Key = Tuple[Any, ...]


def _id(value: Any) -> Optional[str]:
    return value.get("internal") if isinstance(value, Mapping) else None


class Known:
    def __init__(self, episode: Mapping[str, Any]) -> None:
        self.poses: Dict[Key, List[Mapping[str, Any]]] = {}    # action key -> where the reference stood
        self.set_downs: Dict[Tuple[str, Optional[str]], List[Dict[str, Any]]] = {}   # (object, next_to) -> [{pose, at}]
        self.lay: Dict[Key, List[Optional[List[float]]]] = {}  # pick key -> where the object lay at that pick
        self._taken: set = set()                               # set-downs already handed out
        placements = episode.get("placements") or {}
        pickable = set(episode.get("pickable_classes") or ())
        self._movable = {name for name, kind in (episode.get("object_classes") or {}).items() if kind in pickable}
        left: Dict[str, List[float]] = {}                      # object -> where the reference last left it
        held: Optional[str] = None
        for call in convert(episode)["calls"]:
            tool, args, pose = call["tool"], call["args"], call.get("pose")
            if tool == "pick" and _id(args["target"]):
                held = _id(args["target"])
                where = left.get(held) or (placements.get(held) or {}).get("xyz")
                if pose:
                    self.poses.setdefault(("pick", held), []).append(pose)
                    self.lay.setdefault(("pick", held), []).append([float(v) for v in where[:3]] if where else None)
            elif tool == "place":
                if held and call.get("at"):
                    spot = [float(v) for v in call["at"][:3]]
                    into = _id(args.get("target"))
                    self.set_downs.setdefault((held, _id(args.get("next_to"))), []).append(
                        {"pose": pose, "at": spot, "into": into if into in self._movable else None})
                    left[held] = spot
                held = None
            elif tool in ("open", "close", "turn_on", "turn_off") and _id(args["target"]) and pose:
                self.poses.setdefault(("part", _id(args["target"])), []).append(pose)

    def stand(self, key: Key, robot_xy: Sequence[float], lies_at: Optional[Sequence[float]] = None
              ) -> Optional[Mapping[str, Any]]:
        """Where the reference stood for this action: for a pick, the stance of the pick at which
        the object lay where it lies now; otherwise the recorded stance nearest the robot."""
        poses = self.poses.get(key) or []
        if key[0] == "pick":
            for pose, lay in zip(poses, self.lay.get(key) or []):
                if lay is not None and lies_at is not None and math.dist(lay[:2], lies_at[:2]) <= SAME_SPOT_M:
                    return pose
            return None
        return min(poses, key=lambda p: math.dist(p["xy"][:2], robot_xy[:2])) if poses else None

    def set_down(self, held: str, next_to: Optional[str], robot_xy: Sequence[float], spans,
                 target: Optional[str] = None) -> Tuple[Optional[Mapping[str, Any]], List[List[float]]]:
        """(where to stand, where to let go) for setting `held` down on or in a thing: the reference's
        set-downs of that object, with the same `next_to`, whose release point the thing spans
        (`spans(point) -> bool`). The stance is that of the one nearest the robot; its spot comes first."""
        rows = [row for row in self.set_downs.get((held, next_to)) or []
                if (row["into"] == target if row["into"] or target in self._movable else spans(row["at"]))]
        if not rows:
            return None, []
        # Set down on the same thing more than once (a tray put on a desk, later pushed along it):
        # the reference's set-downs are taken in its order; after the last, the one nearest the robot.
        fresh = [row for row in rows if id(row) not in self._taken]
        first = fresh[0] if fresh else min(rows, key=lambda row: math.dist(row["at"][:2], robot_xy[:2]))
        self._taken.add(id(first))
        return first["pose"], [first["at"]] + [row["at"] for row in rows if row is not first]
