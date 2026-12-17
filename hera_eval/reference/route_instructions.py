#!/usr/bin/env python3
"""Route facts and route instructions for the navigate calls of reference replays.

A navigation model behind `navigate` can be given a route instruction in the style of R2R ("Leave
the kitchen through the doorway to the living room, turn left, walk past the sofa and stop at the
coffee table.") instead of "Go to the coffee table." (`HERA_NAVIGATOR_INSTRUCTIONS`,
`hera_eval/models/navigation/navigator.py`). This file makes what that needs, in two steps.

1. In the simulator: a reference replay with the planner behind `navigate` and HERA_ROUTE_FACTS=1
   (`hera_eval/reference/replay.py` then calls `record`) writes <out>/route_facts.jsonl, one record
   per navigate call: where the leg starts (after the start rule of a navigation model's leg, which
   is carried out here too), the planner's route to arrival, the rooms and doorways on it, its
   turns, the large fixed things it passes and what the target is on or next to. Records hold
   public category and room names only, never the simulator's ids.

2. Anywhere:    route_facts.py RUN_DIR OUT_DIR
   collects RUN_DIR/<episode>/route_facts.jsonl into OUT_DIR/route_facts.json (a list of records)
   with `needs_travel` (false for a leg that begins at its target; `length_m` is the length of its
   reference path) and `start_turn_deg` (from the way the base faces to the way the route sets
   off) added to each, and writes OUT_DIR/route_instructions.json, {episode: [{"call":
   n, "target": ..., "instruction": ...}]}, with a sentence built by fixed rules (`sentence`) from
   each record that needs travel. A language model may write better sentences from the same
   records; the file format stays.
"""
import json
import math
import sys
from pathlib import Path

SAMPLE_M = 0.1               # the route is looked at every 10 cm
TURN_DEG = 30                # a change of direction of at least this is a turn ...
TURN_JOIN_M = 0.75           # ... counting bends to the same side closer together than this as one
LANDMARK_SIDE_M = 0.8        # a landmark is a fixed thing at least this long, standing on the floor, ...
LANDMARK_NEAR_M = 1.0        # ... that the route passes (or the target stands) within this distance of
LANDMARK_ENDS_M = 0.5        # "passes": not within this of the route's start or end
LANDMARKS_KEPT = 3
SET_OFF_M = 1.0              # the way the route sets off is its direction over this distance; the sentence
SAID_TURN_DEG = 45           # names the turns after it that are at least this sharp
DOORWAY_M = 1.6              # an opening between two rooms narrower than this is a doorway
LANDMARKS = {"sofa", "couch", "bed", "table", "dining_table", "coffee_table", "desk", "cabinet", "fridge", "shelf",
             "bookshelf", "wardrobe", "bathtub", "piano", "washing_machine", "dish_washer", "counter", "island"}


# ------------------------------------------------------------------ in the simulator
def record(session, env, name, path):
    """Write a record for every `navigate` call of this session to `path` (jsonl), then let the call go on."""
    navigator, drive, navigate = session.navigator, session.navigator.go_to, session.navigate
    state = {"call": 0, "pending": False, "things": None}

    def write(row):
        with open(path, "a") as log:
            log.write(json.dumps({"episode": name, "call": state["call"], **row}) + "\n")

    def go_to(env_, *, entity=None, room=None):
        if state["pending"]:            # the drive of a navigate call, not of a skill or of the replay itself
            state["pending"] = False
            try:
                if state["things"] is None:
                    state["things"] = fixed_things(session, env)
                write(facts(session, env, entity, room, state["things"]))
            except Exception as error:
                write({"error": f"{type(error).__name__}: {error}"})
        return drive(env_, entity=entity, room=room)

    def navigate_(target):
        state["pending"] = True
        out = navigate(target)
        if state["pending"]:
            write({"error": f"the call did not drive: {out.get('reason')}"})
        state["pending"] = False
        state["call"] += 1
        return out

    navigator.go_to, session.navigate = go_to, navigate_


def fixed_things(session, env):
    """Large fixed things of the home as (public category, (x0, y0, x1, y1)): the scene's furniture
    and the fixed things the robot knows. Evaluator side."""
    from pxr import Usd, UsdGeom
    from hera_eval.interface.session import _noun
    found, other = [], {}

    def add(category, low, high):
        box = tuple(round(float(v), 2) for v in (low[0], low[1], high[0], high[1]))
        large = max(box[2] - box[0], box[3] - box[1]) >= LANDMARK_SIDE_M and float(low[2]) <= 0.5 and float(high[2]) >= 0.3
        if large and category in LANDMARKS and (category, box) not in found:
            found.append((category, box))
        elif large:
            other[category] = other.get(category, 0) + 1

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)
    meshes = env.ctx.stage.GetPrimAtPath("/World/env_0/scene/Meshes")
    for group in (meshes.GetChildren() if meshes else []):
        for prim in group.GetChildren():
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not box.IsEmpty():
                add(_noun(prim.GetName()), box.GetMin(), box.GetMax())
    for internal, entity in session.registry._by_internal.items():
        if entity.kind != "object":
            try:
                add(entity.category, *env.ctx.registry.bbox(internal))
            except Exception:
                pass
    print(f"[route facts] {len(found)} landmarks: {sorted({c for c, _ in found})}; large things left out: {other}", flush=True)
    return found


def facts(session, env, entity, room, things):
    """The record of one navigate call, taken before the drive. Backs the base out first when a
    navigation model's leg would (`ModelNavigator._back_out`)."""
    from hera_eval.models.navigation.navigator import reference_path
    from hera_eval.primitives.navigation import ROBOT_RADIUS_M, _wrap, back_out, carried_paths
    navigator, registry = session.navigator, session.registry
    grid = navigator.grid_factory(env, navigator.bounds, carried_paths(env))
    backed = back_out(env, grid)
    x, y, yaw = env._base_pose()
    route = reference_path(navigator, env, entity, room)
    if entity is not None:
        target, aim = registry._by_internal[entity].category, navigator._entity_xy(env, entity)
    else:
        target, aim = {key: name for name, key in session._room_key.items()}[room], None
    row = {"target": target, "kind": "room" if room is not None else "thing", "backed_out_m": round(backed, 3),
           "start": [round(x, 3), round(y, 3), round(math.degrees(yaw))], "start_room": session.room_at(x, y)}
    if entity is not None:
        row["target_room"] = session.room_at(*aim) if aim else None
        support = session._support_of(session._where(entity)) if registry._by_internal[entity].kind == "object" else None
        if support is not None:
            row["target_on"] = registry.get(support).category
        elif (session.episode.get("placements") or {}).get(entity, {}).get("support"):
            from hera_eval.interface.session import _noun
            under = session.episode["placements"][entity]["support"]       # a piece of the scene, or another object
            row["target_on"] = _noun((session.episode.get("object_classes") or {}).get(under) or under)
        if aim:
            gap = lambda box: math.hypot(max(box[0] - aim[0], 0, aim[0] - box[2]), max(box[1] - aim[1], 0, aim[1] - box[3]))
            beside = sorted((gap(box), category) for category, box in things
                            if 0.1 < gap(box) <= LANDMARK_NEAR_M and category not in (target, row.get("target_on")))
            if beside:
                row["target_near"] = beside[0][1]
    if not route:
        return {**row, "error": "the planner found no route"}
    samples = sample(route)
    length = samples[-1][2]
    # Rooms in order, and where the route goes from one to the next.
    rooms, doorways, last = [], [], None
    for px, py, d in samples:
        name = session.room_at(px, py)
        if name is None:
            continue
        if not rooms:
            rooms.append(name)
        elif name != rooms[-1]:
            at = (last[2] + d) / 2
            mx, my, _ = min(samples, key=lambda q: abs(q[2] - at))
            ahead = heading(samples, at)
            width = 2 * ROBOT_RADIUS_M
            for side in (1, -1):        # how far the planner's map is free to either side of the route there
                reach = 0.0
                while reach < 2.0 and grid.free(grid.cell((mx - side * (reach + 0.05) * math.sin(ahead),
                                                           my + side * (reach + 0.05) * math.cos(ahead)))):
                    reach += 0.05
                width += reach
            doorways.append({"from": rooms[-1], "to": name, "after_m": round(at, 2), "at": [round(mx, 2), round(my, 2)],
                             "width_m": round(width, 2), "doorway": width < DOORWAY_M})
            rooms.append(name)
        last = (px, py, d)
    # Turns: bends of the route, close ones counted together; and the first, from the way the base faces.
    points = [route[0]]
    for point in route[1:]:
        if math.dist(point, points[-1]) >= 0.15:
            points.append(point)
    headings = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(points, points[1:])]
    turns, along, group = [], 0.0, []
    for i in range(1, len(headings)):
        along += math.dist(points[i - 1], points[i])
        bend = (along, points[i], math.degrees(_wrap(headings[i] - headings[i - 1])))
        if group and (along - group[-1][0] >= TURN_JOIN_M or bend[2] * group[-1][2] < 0):
            turns.append(group)
            group = []
        group.append(bend)
    turns = [g for g in turns + ([group] if group else []) if abs(sum(b[2] for b in g)) >= TURN_DEG]
    row["turns"] = [{"direction": "left" if sum(b[2] for b in g) > 0 else "right",
                     "angle_deg": 15 * round(abs(sum(b[2] for b in g)) / 15),
                     "after_m": round(g[len(g) // 2][0], 2), "at": [round(v, 2) for v in g[len(g) // 2][1]],
                     "room": session.room_at(*g[len(g) // 2][1])} for g in turns]
    # Large fixed things the route passes close to, nearest first; kept in the order they are passed.
    passed = []
    for category, box in things:
        if aim and box[0] - 0.1 <= aim[0] <= box[2] + 0.1 and box[1] - 0.1 <= aim[1] <= box[3] + 0.1:
            continue                    # the target itself, or what it is on
        gap, (px, py, d) = min(((math.hypot(max(box[0] - q[0], 0, q[0] - box[2]), max(box[1] - q[1], 0, q[1] - box[3])), q)
                                for q in samples), key=lambda g: g[0])
        if gap <= LANDMARK_NEAR_M and LANDMARK_ENDS_M <= d <= length - LANDMARK_ENDS_M and category != target:
            ahead = heading(samples, d)
            cx, cy = (box[0] + box[2]) / 2 - px, (box[1] + box[3]) / 2 - py
            passed.append({"category": category, "side": "left" if math.cos(ahead) * cy - math.sin(ahead) * cx > 0 else "right",
                           "after_m": round(d, 2), "gap_m": round(gap, 2), "room": session.room_at(px, py)})
    kept = []
    for thing in sorted(passed, key=lambda t: t["gap_m"]):
        if len(kept) < LANDMARKS_KEPT and all(thing["category"] != k["category"] for k in kept):
            kept.append(thing)
    return {**row, "rooms": rooms, "doorways": doorways, "landmarks": sorted(kept, key=lambda t: t["after_m"]),
            "length_m": round(length, 2), "route": route}


def sample(route):
    """Points every SAMPLE_M along a route, each with its distance from the start: (x, y, d)."""
    out, d = [(route[0][0], route[0][1], 0.0)], 0.0
    for a, b in zip(route, route[1:]):
        span = math.dist(a, b)
        for i in range(1, max(1, math.ceil(span / SAMPLE_M)) + 1):
            f = i / max(1, math.ceil(span / SAMPLE_M))
            out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), d + f * span))
        d += span
    return out


def set_off(fact):
    """Degrees the base must turn (left positive) from the way it faces to the way the route sets off."""
    x, y, d = min(sample(fact["route"]), key=lambda q: abs(q[2] - SET_OFF_M))
    if d < 0.3:
        return 0
    way = math.degrees(math.atan2(y - fact["start"][1], x - fact["start"][0])) - fact["start"][2]
    return round((way + 180) % 360 - 180)


def heading(samples, d):
    """The direction of travel at distance d along the sampled route."""
    i = min(range(len(samples)), key=lambda k: abs(samples[k][2] - d))
    a, b = samples[max(0, i - 2)], samples[min(len(samples) - 1, i + 2)]
    return math.atan2(b[1] - a[1], b[0] - a[0])


# ------------------------------------------------------------------ the sentence
def sentence(fact):
    """A route instruction built from one record by fixed rules: how to set off, then the doorways,
    turns and landmarks in the order the route meets them, then where to stop."""
    say = lambda name: str(name).replace("_", " ")
    target = say(fact["target"])
    if fact["kind"] == "room":
        stop = f"stop inside the {target}"
    else:
        stop = f"stop at the {target}" + (f" on the {say(fact['target_on'])}" if fact.get("target_on") else
                                          f" next to the {say(fact['target_near'])}" if fact.get("target_near") else "")
    if fact["length_m"] < 0.3:
        return (f"You are in the {target}: stop here." if fact["kind"] == "room" else stop.capitalize() + " right next to you.")

    def turn(angle, direction):
        return "turn around" if angle >= 150 else f"turn slightly {direction}" if angle < SAID_TURN_DEG else f"turn {direction}"

    first = abs(fact["start_turn_deg"])
    events = [(0.0, turn(first, "left" if fact["start_turn_deg"] > 0 else "right") if first >= TURN_DEG else "walk forward")]
    for i, door in enumerate(fact["doorways"]):
        through = f"through the doorway to the {say(door['to'])}"
        events.append((door["after_m"], (f"leave the {say(door['from'])} {through}" if i == 0 else f"go {through}")
                       if door["doorway"] else f"walk on into the {say(door['to'])}"))
    events += [(t["after_m"], turn(t["angle_deg"], t["direction"])) for t in fact["turns"]
               if t["after_m"] >= SET_OFF_M and t["angle_deg"] >= SAID_TURN_DEG]
    events += [(t["after_m"], f"walk past the {say(t['category'])} on your {t['side']}") for t in fact["landmarks"]]
    clauses = [text for _, text in sorted(events, key=lambda e: e[0])]
    if fact["kind"] == "room" and fact["doorways"] and clauses[-1].endswith(f"the {target}"):
        stop = "stop just inside"
    text = ", ".join(clauses) + ", and " + stop + "."
    return text[0].upper() + text[1:]


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    records = [json.loads(line) for file in sorted(run.glob("*/route_facts.jsonl")) for line in file.read_text().splitlines()]
    instructions = {}
    for fact in records:
        # A leg needs travel unless it begins at its target (within 0.8 m of the thing, or inside the
        # room, after the start rule): the reference path, cut where it counts as arrived, is then
        # its first point alone. Such a leg gets no instruction, so it is skipped and not scored.
        if "route" in fact:
            fact["needs_travel"] = len(fact["route"]) > 1
            fact["start_turn_deg"] = set_off(fact)
        if fact.get("needs_travel"):
            instructions.setdefault(fact["episode"], []).append(
                {"call": fact["call"], "target": fact["target"], "instruction": sentence(fact)})
    out.mkdir(parents=True, exist_ok=True)
    (out / "route_facts.json").write_text(json.dumps(records, indent=1) + "\n")
    (out / "route_instructions.json").write_text(json.dumps(instructions, indent=1) + "\n")
    told = sum(len(v) for v in instructions.values())
    print(f"{len(records)} navigate calls in {len({f['episode'] for f in records})} episodes; {told} with an instruction")
    for fact in records:
        if not fact.get("needs_travel"):
            print(f"  none for {fact['episode']} call {fact['call']} ({fact.get('target')}): {fact.get('error', 'begins at its target')}")


if __name__ == "__main__":
    main()
