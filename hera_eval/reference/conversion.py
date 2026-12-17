"""Scripted references expressed as tool calls (evaluator side).

Every episode file carries a `reference_rollout`: the steps of a scripted solution written for
the physical executor (drive this leg, move the arm, pick, set down, operate). `convert` turns
those steps into the calls an agent could make, so the same solution can be run through
`PlanningSession` and scored. A case whose reference passes this way is solvable through the
interface the agent gets, with no help the agent does not have.

The conversion is a lookup, decided before anything runs:

    pick                 -> navigate(object), pick(object)
    set_down             -> navigate(thing), place(on | in, thing, next_to=other)
                            The thing comes from the episode's own set-down target. `next_to`
                            is added when the spot where the reference let go lies in a delivery
                            zone of the episode: beside the object, or the seat, the zone is
                            anchored on.
    operate              -> navigate(part), open | close | turn_on | turn_off
    wait                 -> wait(seconds) when longer than the settling a set-down already includes
    look, stow           -> dropped: where to look and how to hold the arm are the skills' business
    expect after a leg   -> navigate to where that leg ends (a visit can trigger a request)
    slide + release      -> place again on what lies under the slid-to spot

A plan names simulator-internal ids. It never reaches an agent: `hera_eval/reference/replay.py`
turns ids into the public names of the session before each call.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from hera_eval.interface.results import ACTIONS, MAX_WAIT_S


IN_WORDS = ("into", "inside", "in the", "in a ", "within")
NEAR_WORDS = ("beside", "next to", "near", "in front of", "by the", "at the feet", "within reach of")
ON_WORDS = ("on the", "on a ", "onto", "on top", "top of", "the top", "spot of")


def _relation_from_description(text: str) -> Optional[str]:
    # The first phrase decides: "into the basket by the shelf" is `in`, "beside the sink" is `near`.
    text = text.lower()
    found = [(text.index(w), relation) for relation, words in (("near", NEAR_WORDS), ("in", IN_WORDS), ("on", ON_WORDS))
             for w in words if w in text]
    return min(found)[1] if found else None


def _entity_for_key(key: str, episode: Mapping[str, Any]) -> Optional[str]:
    """The object or appliance a set-down key refers to: the key itself, or the longest known id
    that is a prefix of it (`microwave_turntable` -> `microwave`, `fridge_shelf` -> `fridge`), or
    the single object whose id or category contains the key as a word."""
    known = set(episode.get("object_classes") or {}) | set(episode.get("appliances") or {})
    if key in known:
        return key
    parts = key.split("_")
    for n in range(len(parts) - 1, 0, -1):
        if "_".join(parts[:n]) in known:
            return "_".join(parts[:n])
    # `bin` -> the one object whose id or category is, or contains as a word, `bin`.
    classes = episode.get("object_classes") or {}
    matches = sorted(i for i in known
                     if key == classes.get(i) or key in i.split("_") or key in str(classes.get(i, "")).split("_"))
    return matches[0] if len(matches) == 1 else None


def _near_entity_from_description(text: str, episode: Mapping[str, Any]) -> Optional[str]:
    """An unambiguous object named after a near phrase, such as 'beside the open cereal box'."""
    text = text.lower()
    phrases = [(text.index(word), word) for word in NEAR_WORDS if word in text]
    if not phrases:
        return None
    index, phrase = min(phrases)
    words = set(re.findall(r"[a-z]+", text[index + len(phrase):]))
    matches = []
    for entity, category in (episode.get("object_classes") or {}).items():
        nouns = set(re.findall(r"[a-z]+", str(category).lower()))
        if nouns and nouns <= words:
            matches.append((len(nouns), entity))
    if not matches:
        return None
    best = max(score for score, entity in matches)
    selected = [entity for score, entity in matches if score == best]
    return selected[0] if len(selected) == 1 else None


def _expected_container(steps: Any, index: int, held: Optional[str],
                        episode: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], str]:
    """A set-down whose target key resolves to nothing, but which the reference then expects to
    find inside a volume (`{"contained": [object, volume]}`): it goes in the thing that volume
    belongs to (`fridge_shelf` -> the fridge compartment behind `fridge_freezer.door`)."""
    known = set(episode.get("object_classes") or {}) | set(episode.get("appliances") or {})
    for step in steps[index + 1:]:
        if step.get("do") in ("pick", "set_down"):
            break
        inside = step.get("contained") if step.get("do") == "expect" else None
        if inside and inside[0] == held:
            frame = ((episode.get("volumes") or {}).get(inside[1]) or {}).get("frame") or {}
            owner = str(frame.get("object") or frame.get("appliance") or str(frame.get("prim") or "").rsplit("/", 1)[-1])
            if owner in known:
                return "in", owner, "expected containment"
    return None, None, "unresolved"


def resolve_set_down(step: Mapping[str, Any], episode: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], str]:
    """(relation, internal entity id, how it was resolved) for a `set_down` step.

    A set-down target is a key of the episode's `set_down_targets`. Resolved in order:
    1. an explicit container or `place_in`              -> in that container;
    2. a named surface                                  -> on the object that owns the surface;
    3. the key names an object or appliance (possibly with a suffix such as `_shelf`): the
       relation is read from the target's authored description ("into the blender jar", "on the
       plate", "beside the sink"); with no usable description, appliances default to `in` and
       objects to `on`.
    Anything else is unresolved and must be fixed by hand in the stored plan.
    """
    key = step["target"]
    target = (episode.get("set_down_targets") or {}).get(key) or {}
    surfaces = episode.get("surfaces") or {}
    if step.get("place_in"):
        return "in", str(step["place_in"]), "step.place_in"
    if target.get("container"):
        return "in", str(target["container"]), "target.container"
    surface = surfaces.get(target.get("surface")) if target.get("surface") else None
    if surface and surface.get("object"):
        return "on", str(surface["object"]), "target.surface"
    if key in surfaces and surfaces[key].get("object"):
        return "on", str(surfaces[key]["object"]), "surface key"
    # Recipes often shorten `vanity_top` to `vanity`; retain the authored top
    # instead of resolving its coordinates to a cavity in the same cabinet.
    top = surfaces.get(key + "_top")
    if top and top.get("object"):
        return "on", str(top["object"]), "surface key"
    description = str(target.get("description") or "")
    if _relation_from_description(description) == "on":
        anchor = _near_entity_from_description(description, episode)
        if anchor is not None:
            return "near", anchor, "description anchor"
    # A target named like one of the episode's volumes is in or on the thing that volume belongs to
    # (`pot_base`: the warming plate of the coffee machine, not the coffee pot).
    frame = ((episode.get("volumes") or {}).get(key) or {}).get("frame") or {}
    owner = str(frame.get("object") or frame.get("appliance") or str(frame.get("prim") or "").rsplit("/", 1)[-1])
    known = set(episode.get("object_classes") or {}) | set(episode.get("appliances") or {})
    entity = owner if owner in known else _entity_for_key(key, episode)
    if entity is None:
        return None, None, "unresolved"
    relation = _relation_from_description(str(target.get("description") or ""))
    if relation is not None:
        return relation, entity, "description"
    return ("in" if entity in (episode.get("appliances") or {}) else "on"), entity, "default"


def placement_service(env: Any) -> Any:
    """The simulator's placement service, which knows the geometry of every placement target."""
    ctx = env.ctx
    for holder in [getattr(ctx, "runtime", None), getattr(ctx, "world", None), *vars(ctx).values()]:
        for candidate in (holder, getattr(holder, "world", None), getattr(holder, "manager", None)):
            if candidate is not None and hasattr(type(candidate), "explicit_placement"):
                return candidate.explicit_placement
    raise RuntimeError("the simulator exposes no placement service")


def resolve_spot(spots: Any, offered: Mapping[str, Any], interiors: Mapping[str, Any],
                 surfaces: Mapping[str, Any], bbox: Any, exclude: Any = ()) -> Tuple[Optional[str], Optional[str]]:
    """(relation, simulator target id) for a set-down authored as coordinates.

    `offered` maps the placement targets the robot has perceived to the relations each accepts;
    `interiors` and `surfaces` are the placement service's geometry for them; `bbox(id)` gives an
    object's world bounds. The first spot that falls in a target decides. Preference: a cavity
    containing the spot (`in`), then the smallest object or raised surface whose top is at the
    spot (`on`), then the floor."""
    def inside(low: Any, high: Any, x: float, y: float, margin: float = 0.03) -> bool:
        return low[0] - margin <= x <= high[0] + margin and low[1] - margin <= y <= high[1] + margin

    for x, y, z in spots:
        found: List[Tuple[int, float, str, str]] = []
        for tid, regions in interiors.items():
            if "in" not in (offered.get(tid) or ()) or tid in exclude:
                continue
            for g in regions:
                low, high = g["world_low"], g["world_high"]
                if inside(low, high, x, y) and low[2] - 0.05 <= z <= high[2] + 0.15:
                    found.append((0, float((high[0] - low[0]) * (high[1] - low[1])), "in", tid))
        for tid, g in surfaces.items():
            if "on" not in (offered.get(tid) or ()):
                continue
            xs, ys = [float(p[0]) for p in g["poly"]], [float(p[1]) for p in g["poly"]]
            if inside((min(xs), min(ys)), (max(xs), max(ys)), x, y) and abs(z - float(g["z"])) <= 0.12:
                area = (max(xs) - min(xs)) * (max(ys) - min(ys))
                found.append((2 if g.get("floor_patch_discovery") else 1, area, "on", tid))
        for tid, relations in offered.items():
            if "on" not in relations or tid in exclude or tid in surfaces or ":" in tid:
                continue
            try:
                low, high = bbox(tid)
            except Exception:
                continue
            if inside(low, high, x, y) and float(high[2]) - 0.05 <= z <= float(high[2]) + 0.2:
                found.append((1, float((high[0] - low[0]) * (high[1] - low[1])), "on", tid))
        if found:
            _rank, _area, relation, tid = min(found)
            return relation, tid
    return None, None



def stack_anchor(at: Any, previous: Mapping[str, Any], held: Optional[str]) -> Optional[str]:
    """Name the last placed support under an elevated reference release."""
    if not at:
        return None
    below = [(float(spot[2]), target) for target, spot in previous.items()
             if target != held and math.dist(at[:2], spot[:2]) <= .04
             and .02 < float(at[2])-float(spot[2]) <= .25]
    return max(below)[1] if below else None


SETTLE_INCLUDED_S = 3.0      # a reference pause this short is the settling `place` already waits for
ZONE_SLACK_M = 0.05          # a reference release this far outside a delivery radius still means that zone
SWITCHES = ("coffee_machine", "cooktop")


def _surface_at(episode: Mapping[str, Any], at: Any) -> Optional[str]:
    """Key of the episode surface under a point, or None (the floor, or something not a surface)."""
    if not at or len(at) < 3:
        return None
    for key, surface in (episode.get("surfaces") or {}).items():
        polygon, top = surface.get("polygon"), surface.get("top_z")
        if polygon and top is not None and abs(float(at[2]) - float(top)) <= 0.08 and _inside(polygon, at[0], at[1]):
            return key
    return None


def _inside(polygon: Any, x: float, y: float) -> bool:
    inside = False
    for i in range(len(polygon)):
        (x1, y1), (x2, y2) = polygon[i][:2], polygon[(i + 1) % len(polygon)][:2]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def delivery_anchor(episode: Mapping[str, Any], held: Optional[str], at: Any) -> Optional[str]:
    """The nameable thing a set-down is next to, if the spot where the reference let go lies in a
    delivery zone the episode defines for the held object: the object the zone is anchored on, or
    the seat in front of which it lies. None when the zone is anchored on a plain coordinate (such
    zones span the whole surface) or the spot is in no zone."""
    if not at or held is None:
        return None
    seats = episode.get("seats") or {}
    markers = episode.get("markers") or {}
    placements = episode.get("placements") or {}
    best: Optional[Tuple[float, str]] = None

    def consider(point: Any, radius: float, thing: Optional[str]) -> None:
        nonlocal best
        if point is None or thing is None:
            return
        d = math.dist([float(at[0]), float(at[1])], [float(point[0]), float(point[1])])
        if d <= radius + ZONE_SLACK_M and (best is None or d < best[0]):
            best = (d, thing)

    def nearest_seat(point: Any) -> Optional[str]:
        near = [(math.dist(point[:2], seat["xy"][:2]), key) for key, seat in seats.items() if seat.get("xy")]
        return "seat:" + min(near)[1] if near and min(near)[0] <= 1.5 else None

    for delivery in (episode.get("deliveries") or {}).values():
        if not isinstance(delivery, Mapping) or held not in (delivery.get("objects") or ()):
            continue
        anchor, radius = delivery.get("anchor") or {}, float(delivery.get("radius_m") or 0.0)
        if anchor.get("object"):
            xyz = (placements.get(anchor["object"]) or {}).get("xyz")
            consider(xyz, radius, str(anchor["object"]))
        elif anchor.get("marker"):
            xy = (markers.get(anchor["marker"]) or {}).get("xy")
            consider(xy, radius, nearest_seat(xy) if xy else None)
        elif anchor.get("character"):
            # Wherever that person may sit: each seat, and the table point the episode maps it to.
            for seat_key, seat in seats.items():
                marker = (anchor.get("map") or {}).get(seat_key)
                point = (markers.get(marker) or {}).get("xy") if marker else seat.get("xy")
                consider(point, radius if marker else radius + 0.6, "seat:" + seat_key)
    return best[1] if best else None


def _switch(episode: Mapping[str, Any], appliance: str) -> bool:
    classes = episode.get("object_classes") or {}
    return str(classes.get(appliance) or classes.get(appliance.split(".")[0]) or appliance) in SWITCHES


def convert(episode: Mapping[str, Any]) -> Dict[str, Any]:
    """The tool calls of one episode's reference, and what could not be decided ahead of time.

    A call is `{"tool", "args", "source_step"}`. An argument that names a thing is written
    `{"internal": id}`; one that is only known as coordinates is `{"spot": [[x, y, z], ...]}` and
    is looked up among the things the session knows when the call is made; `{"visit": [x, y]}`
    is a place to drive to. `pose` is where the reference stood, used only to find an object
    that a look around has not shown."""
    calls: List[Dict[str, Any]] = []
    notes: List[Dict[str, Any]] = []
    steps = episode["reference_rollout"]["steps"]
    legs = episode["reference_rollout"].get("legs") or {}
    placements = episode.get("placements") or {}
    released: Dict[str, Any] = {}        # object -> where the reference last let go of it
    held: Optional[str] = None
    leg: Optional[str] = None
    slide: Optional[List[float]] = None

    def add(tool: str, source: int, **args: Any) -> Dict[str, Any]:
        row = {"tool": tool, "args": args, "source_step": source}
        if steps[source].get("if_present"):
            row["optional"] = True
        pose = (steps[source].get("rfranka") or {}).get("pose")
        if pose:
            row["pose"] = pose
        calls.append(row)
        return row

    def thing(internal: str) -> Dict[str, str]:
        return {"internal": internal}

    for i, step in enumerate(steps):
        do = step["do"]
        if do == "leg":
            leg = step["name"]
        elif do in ("stow", "look"):
            pass
        elif do == "pick":
            held = step["object"]
            add("navigate", i, target=thing(held))
            add("pick", i, target=thing(held))
            leg = None
        elif do == "set_down":
            at = step.get("at")
            relation, entity, how = resolve_set_down(step, episode)
            if entity is None or relation == "near":
                # "beside the oven" by its description, but then expected inside the oven: the latter is a fact.
                inside = _expected_container(steps, i, held, episode)
                if inside[1] is not None and (entity is None or inside[1] == entity):
                    relation, entity, how = inside
            below = stack_anchor(at, released, held)
            if below is not None:                 # set on something set down earlier: a stack
                relation, entity, beside = "on", below, None
            elif entity is None:
                spots = ((episode.get("set_down_targets") or {}).get(step["target"]) or {}).get("spots") or []
                spots = ([at] if at else []) + [list(map(float, s[:3])) for s in spots]
                add("navigate", i, target={"spot": spots})
                add("place", i, relation="on", target={"spot": spots}, next_to=None)["at"] = at
                notes.append({"source_step": i, "target": step["target"], "note": "looked up by coordinates"})
                if held and at:
                    released[held] = at
                held, leg = None, None
                continue
            elif relation == "near":
                # Beside something: on whatever it stands on, next to it.
                support = _surface_at(episode, at)
                owner = (episode["surfaces"][support].get("object") if support else None)
                relation, entity, beside = "on", (owner or "floor"), entity
            else:
                beside = delivery_anchor(episode, held, at) if relation == "on" else None
                if beside == entity:
                    beside = None
            if how == "default":
                notes.append({"source_step": i, "target": step["target"], "note": f"relation guessed: {relation}"})
            add("navigate", i, target=thing(beside or entity))
            add("place", i, relation=relation, target=thing(entity), next_to=thing(beside) if beside else None)["at"] = at
            if held and at:
                released[held] = at
            held, leg = None, None
        elif do == "operate":
            part = step["appliance"]
            opened = step["state"] == "open"
            tool = ("turn_on" if opened else "turn_off") if _switch(episode, part) else ("open" if opened else "close")
            add("navigate", i, target=thing(part))
            add(tool, i, target=thing(part))
            leg = None
        elif do == "wait":
            remaining = float(step["s"])
            while remaining > SETTLE_INCLUDED_S:
                piece = min(remaining, MAX_WAIT_S)
                add("wait", i, seconds=round(piece, 3))
                remaining -= piece
        elif do == "expect":
            points = (legs.get(leg) or {}).get("waypoints") if leg else None
            if points:
                add("navigate", i, target={"visit": [float(v) for v in points[-1][:2]]})
                leg = None
        elif do == "slide":
            slide = [float(v) for v in (step.get("by_m") or (0.0, 0.0))[:2]]
        elif do == "release":
            slid = step.get("object") or held or ""
            # Slid from where it lay: where the reference last set it down, else where the episode put it.
            start = released.get(slid) or (placements.get(slid) or {}).get("xyz")
            if slide is None or not start:
                notes.append({"source_step": i, "note": "release without a slide: not converted"})
                continue
            spot = [[float(start[0]) + slide[0], float(start[1]) + slide[1], float(start[2])]]
            add("navigate", i, target={"spot": spot})
            add("place", i, relation="on", target={"spot": spot}, next_to=None)["at"] = spot[0]
            released[slid] = spot[0]
            held, slide = None, None
        else:
            raise ValueError(f"unknown reference step kind: {do!r}")
    assert all(c["tool"] in ACTIONS for c in calls)
    return {"case_id": episode.get("case_id"), "scene": episode.get("scene"), "calls": calls, "notes": notes}


SAME_STANCE_M = 0.3          # a pick and its set-down the reference stood this close together for: one stance


def same_stance_pairs(calls: Any) -> Dict[int, int]:
    """The picks of a plan whose set-down is done from the same stance: index of the `pick` call ->
    index of its `place` call. The reference goes straight from the one to the other (nothing between
    them but the drive of the set-down's own step), it stood within SAME_STANCE_M for both, and the
    set-down names its target (a target known only as a coordinate has no name to say)."""
    pairs: Dict[int, int] = {}
    for i, pick in enumerate(calls):
        if pick["tool"] != "pick":
            continue
        j = next((k for k in range(i + 1, len(calls)) if calls[k]["tool"] != "navigate"), None)
        if j is None or calls[j]["tool"] != "place":
            continue
        place = calls[j]
        if any(call["source_step"] != place["source_step"] for call in calls[i + 1:j]):
            continue
        a, b = (pick.get("pose") or {}).get("xy"), (place.get("pose") or {}).get("xy")
        named = all(value is None or "internal" in value for value in (place["args"].get("target"), place["args"].get("next_to")))
        if a and b and named and place["args"].get("target") and math.dist(a[:2], b[:2]) < SAME_STANCE_M:
            pairs[i] = j
    return pairs


def convert_file(path: str | Path) -> Dict[str, Any]:
    return convert(json.loads(Path(path).read_text()))
