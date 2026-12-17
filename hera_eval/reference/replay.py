"""Replay an episode's scripted reference through the agent's tools, in the simulator.

Scripted replays default to sighted registration and known fixtures.

    cd simulator && python scripts/run_sim_check.py hera_eval/reference/replay.py EPISODE_JSON --out DIR

The reference is converted to tool calls before anything runs (`hera_eval.reference.conversion.convert`)
and each call goes through the same `PlanningSession` an agent uses. The replay has no way of
acting that an agent lacks. It differs from an agent in what it knows: it is a scripted
solution, so it knows which thing it wants and, when a look around has not shown that thing,
where the reference stood to reach it.

Written to DIR: `replay.jsonl` (one line per call), and what every run writes (`hera_eval.episode.launch`). The official scorer decides whether the replay solved the case.
With HERA_ROUTE_FACTS=1 also `route_facts.jsonl`, one record per navigate call (`hera_eval/reference/route_instructions.py`).
With HERA_MANIPULATOR_PAIRS=1 (and a model as HERA_MANIPULATOR) a pick whose set-down the reference does
from the same stance is first given to the model as one complete pick-and-place attempt (`hera_eval/models/manipulation/manipulator.py`).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

if not __package__:
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "paths.py"), run_name="__main__")

SCAN = [(pan, tilt) for tilt in (-20, -45) for pan in (0, 60, -60, 120, -120, 175)]   # a look around
VISIT_THING_M = 1.2          # a visit point this close to a thing is a visit to that thing, else to its room


class Replay:
    def __init__(self, session, env, episode, log, pairs=None):
        self.session, self.env, self.episode, self.log = session, env, episode, log
        self.heard = []
        self.pairs = pairs or {}                    # pick call index -> its place call from the same stance

    # ------------------------------------------------------------- names
    def name_of(self, internal):
        return "floor" if internal == "floor" else self.session.registry.public_name(internal)

    def look_around_for(self, internal):
        for pan, tilt in SCAN:
            if self.name_of(internal) is not None or self.session.done:
                break
            self.session.look(pan, tilt)
        return self.name_of(internal)

    def find(self, internal, pose):
        """The public name of a thing the reference wants, looking for it if need be."""
        name = self.name_of(internal) or self.look_around_for(internal)
        if name is None and pose:
            # A scripted solution knows where its things are; an agent would search room by room.
            self.session.drive_to_reference_pose(pose)
            name = self.look_around_for(internal)
        return name

    def thing_at(self, spots, held):
        """The public name of the thing a coordinate lies on or in, among those the session knows."""
        from hera_eval.reference.conversion import placement_service, resolve_spot
        service = placement_service(self.env)
        session = self.session
        offered = {tid: relations for tid, relations in session._relations.items()
                   if tid.startswith("surface:floor:") or session.entity_for_target(tid) is not None}
        interiors = dict(service._interiors(include_static=False))
        interiors.update(service._static_interiors())
        _relation, target = resolve_spot(spots, offered, interiors, service._surfaces(), service._bounds,
                                         exclude=(held,) if held else ())
        if target is None:
            return None
        return "floor" if target.startswith("surface:floor:") else session.entity_for_target(target)

    def near_thing(self, xy):
        """Where to drive for a point: the known fixed thing beside it, else the room it is in,
        else (a doorway between rooms) the nearest known fixed thing however far."""
        session, things = self.session, []
        for internal, entity in session.registry._by_internal.items():
            if entity.kind == "object" or internal == "floor":
                continue
            where = session._where(internal)
            if where is not None:
                things.append((math.hypot(where[0] - xy[0], where[1] - xy[1]), entity.name))
        nearest = min(things) if things else None
        if nearest and nearest[0] <= VISIT_THING_M:
            return nearest[1]
        return session.room_at(xy[0], xy[1]) or (nearest[1] if nearest else None)

    def argument(self, call, value):
        if not isinstance(value, dict):
            return value
        if "internal" in value:
            return self.find(value["internal"], call.get("pose"))
        held = self.env.ctx.grasp.held_object_id if getattr(self.env.ctx, "grasp", None) is not None else None
        if "spot" in value:
            name = self.thing_at(value["spot"], held)
            if call["tool"] == "navigate" and name in (None, "floor") and value["spot"]:
                return self.near_thing(value["spot"][0][:2])
            return name
        return None

    def unknown_report(self, call):
        """Evaluator side: what the simulator holds about a thing the session has no name for."""
        from hera_eval.reference.conversion import placement_service
        out = []
        for value in call["args"].values():
            internal = value.get("internal") if isinstance(value, dict) else None
            if internal is None or self.name_of(internal) is not None:
                continue
            try:
                service = placement_service(self.env)
                tracker = service.world.perception
                out.append(f"{internal}: tracked {internal in tracker.object_ids()}, seen {tracker.is_known(internal)}, "
                           f"registered {service.ctx.registry.get(internal) is not None}, "
                           f"within reach {self.session._reachable(internal)}, "
                           f"cavity {internal in service._interiors(include_static=False)}, "
                           f"container {service.world.containers is not None and service.world.containers.is_container(internal)}, "
                           f"offered {sorted(t for t in service.known if internal in t)}")
            except Exception as error:
                out.append(f"{internal}: no report ({type(error).__name__}: {error})")
        return "; ".join(out)

    def door_report(self, call):
        """Evaluator side: where a door that did not move stands, and what is around the robot."""
        from hera_eval.primitives.navigation import surroundings
        internal = call["args"]["target"].get("internal")
        try:
            doors = self.env.ctx.appliances
            x, y, yaw = self.env._base_pose()
            return (f"joint {doors.joint_position(internal):.3f}, reads {doors.state(internal)}, "
                    f"base ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg), "
                    f"step back: {getattr(self.session.navigator, 'last_detail', '')}; {surroundings(self.env)}")
        except Exception as error:
            return f"door report unavailable ({type(error).__name__}: {error})"

    # ------------------------------------------------------------- one call
    def run(self, index, call):
        from hera_eval.episode.service import ARGUMENTS
        tool = call["tool"]
        given = {k: self.argument(call, v) for k, v in call["args"].items()}
        missing = [k for k, v in call["args"].items() if isinstance(v, dict) and given[k] is None]
        started = time.time()
        visit = call["args"].get("target") if tool == "navigate" else None
        if isinstance(visit, dict) and "visit" in visit:
            # Evaluator side: a leg the reference drove only to make something happen (to come within
            # 2 m of a person, to cross a doorway). An agent's own routes do that; a replay has none.
            arrived = self.session.drive_to_reference_pose({"xy": visit["visit"]})
            out = dict(self.session.status(), ok=arrived, reason=None if arrived else "path_blocked")
            given = {"target": "point:%.2f,%.2f" % tuple(visit["visit"])}
        elif missing:
            out = {"ok": False, "reason": "unknown_name", "time": self.session.status()["time"], "holding": None}
        elif index in self.pairs:
            # The set-down that follows from the same stance: the model gets both as one instruction.
            place = self.pairs[index]
            then = {k: self.argument(place, v) for k, v in place["args"].items()}
            given = dict(given, then=then if then["target"] is not None else "target not known: not paired")
            out = self.session.pick(given["target"], None, (then["relation"], then["target"], then["next_to"])
                                    if then["target"] is not None else None)
        else:
            out = getattr(self.session, tool)(*[given.get(k) for k in ARGUMENTS[tool]])
        said = self.session.take_messages()
        self.heard += said
        # Evaluator side: the simulator's own words for a failure, never shown to an agent.
        detail = None if out["ok"] else " | ".join(filter(None, [
            self.unknown_report(call) if missing else "",
            self.session._text(self.session.last_ack) if tool != "navigate" else "",
            getattr(self.session.navigator, "last_detail", "") if tool == "navigate" else "",
            self.door_report(call) if tool in ("open", "close") else ""]))
        self.log.write(json.dumps({"index": index, "tool": tool, "args": given, "source_step": call["source_step"],
                                   "ok": out["ok"], "reason": out.get("reason"), "time": out.get("time"),
                                   "holding": out.get("holding"), "said": said, "detail": detail,
                                   "wall_s": round(time.time() - started, 1)}, default=str) + "\n")
        self.log.flush()
        shown = " ".join(str(v) for v in given.values() if v is not None)
        print(f'[replay] {"ok  " if out["ok"] else "FAIL"} #{index} {tool} {shown} '
              f'{"" if out["ok"] else out.get("reason")} t={out.get("time")}'
              f'{"" if out["ok"] else " [" + str(detail)[:700] + "]"}', flush=True)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode_json")
    ap.add_argument("--out", required=True, type=Path)
    args, extra = ap.parse_known_args(argv)

    from hera_eval.episode.launch import episode
    from hera_eval.reference.conversion import convert, same_stance_pairs

    with episode(args.episode_json, args.out, "replay", extra) as (session, env, spec, report):
        plan = convert(spec)
        calls, done, stopped = plan["calls"], 0, None
        report.update(calls=len(calls), notes=plan["notes"])
        with open(args.out / "replay.jsonl", "w") as log:
            paired = same_stance_pairs(calls) if getattr(session.manipulator, "pairs", False) else {}
            replay = Replay(session, env, spec, log, {i: calls[j] for i, j in paired.items()})
            report.update(pairs=len(paired))
            if os.environ.get("HERA_ROUTE_FACTS"):
                # Evaluator side: a record of every navigate call's route, for route instructions.
                from hera_eval.reference.route_instructions import record
                record(session, env, report["episode"], args.out / "route_facts.jsonl")
            replay.heard += session.take_messages()
            for index, call in enumerate(calls):
                if session.done:
                    stopped = f"the episode ended before call #{index}"
                    break
                out = replay.run(index, call)
                # A drive that falls short is not the end: the next call may still be within reach.
                if not out["ok"] and call["tool"] != "navigate" and not call.get("optional"):
                    stopped = f'#{index} {call["tool"]}: {out.get("reason")}'
                    break
                done = index + 1
            for _ in range(3):                      # finish; a late reply is taken and finish is called again
                if session.done or session.finish()["ok"]:
                    break
                replay.heard += session.take_messages()
            report.update(stopped=stopped, done=done, heard=replay.heard)
        print(f'[replay] {"COMPLETED" if stopped is None else "STOPPED"} {report["episode"]}: '
              f'{"" if stopped is None else stopped + " "}{done}/{len(calls)}', flush=True)
    return 0 if report.get("error") is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
