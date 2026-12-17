#!/usr/bin/env python3
"""Export scored agent and reference episodes as a folder that can be zipped and opened anywhere.

    export_trajectories.py OUT_DIR [RUN ...]

OUT_DIR/
  index.html                      the viewer; open it in a browser (no server needed)
  README.txt                      what is where
  data/index.json, index.js       the runs and, per episode, each run's outcome
  data/<run>/<episode>.json       one trajectory: people's messages, the agent's text, every tool call
                                  with its arguments and full result, and the paths of its frames
  data/<run>/<episode>.js         the same, wrapped so that index.html can load it from file://
  images/<run>/<episode>/NNN_K.jpg  frame K of tool call NNN, as the tool returned it (640x360)

Run paths are read-only. With no run paths, export the bundled references.
"""
import argparse
import base64
import json
from pathlib import Path

if __package__:
    from . import trajectory_viewer as V
else:
    import trajectory_viewer as V


def export(out, root, episode):
    run = root.name
    target = out / "data" / run / f"{episode}.json"
    d = V.load(root, episode)
    model, harness, note = d["info"]
    m, u = d["metrics"], d["usage"]
    steps, n = [], 0
    for s in d["steps"]:
        if s["kind"] != "tool":
            steps.append({"kind": s["kind"], "text": s.get("text", "")})
            continue
        n += 1
        paths = []
        folder = out / "images" / run / episode
        for k, image in enumerate(s["images"]):
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{n:03d}_{k}.jpg"
            path.write_bytes(base64.b64decode(image))
            paths.append(f"images/{run}/{episode}/{path.name}")
        steps.append({"kind": "tool", "n": n, "tool": s["tool"], "args": s["args"], "note": s.get("note"),
                      "result": s.get("result") or {}, "wall_s": s.get("wall_s"), "frames": paths})
    failed = [{"kind": x.get("kind"), "label": x.get("label"), "status": x.get("status"), "reason": x.get("reason")}
              for x in d["units"] if x.get("kind") != "diagnostic" and x.get("status") != "full"]
    units = [x for x in d["units"] if x.get("kind") != "diagnostic"]
    summary = {"run": run, "episode": episode, "solved": bool(m.get("accepted_complete")), "gcr": m.get("gcr"),
               "pcr": m.get("pcr"), "event": V.event_rate(m), "units_full": sum(x.get("status") == "full" for x in units),
               "units": len(units), "calls": d["calls"], "wall_s": u.get("wall_s"), "sim_s": u.get("sim_time"),
               "ended": m.get("termination_cause"), "frames": sum(len(s.get("frames", [])) for s in steps)}
    doc = {"summary": summary, "model": model, "harness": harness, "effort": u.get("effort") or "—", "delivery": u.get("delivery") or "unspecified",
           "note": note, "usage": {k: u.get(k) for k in ("input_tokens", "cached_input_tokens", "output_tokens", "cost_usd")},
           "messages": d["messages"], "not_passed": failed, "steps": steps}
    if (root / episode / "replay.jsonl").is_file():
        doc["trace"] = V.rows(root / episode / "replay.jsonl")
        summary["authored_calls"] = len(doc["trace"])
        summary["path_length_m"] = m.get("path_length_m")
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, ensure_ascii=False)
    target.with_suffix(".js").write_text(f"HERA.episode({text});\n")
    target.write_text(text)
    return summary, {key: doc[key] for key in ("model", "harness", "delivery", "effort", "note")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", nargs="*", type=Path, help="scored run directories (default bundled references)")
    args = parser.parse_args(argv)
    out = args.out
    runs, summaries = [], []
    for root in args.runs or [V.REFERENCE]:
        root = root.resolve()
        if any(r["run"] == root.name for r in runs):
            parser.error("run directory names must be distinct")
        folders = sorted(p.parent.parent for p in root.glob("*/score/episode_metrics.jsonl"))
        if not folders:
            parser.error(f"no scored episodes in {root}")
        solved = 0
        for folder in folders:
            summary, info = export(out, root, folder.name)
            summaries.append(summary)
            solved += summary["solved"]
        runs.append(dict(info, run=root.name, episodes=len(folders), solved=solved))
    index = {"runs": runs, "episodes": sorted({s["episode"] for s in summaries}), "results": summaries}
    text = json.dumps(index, ensure_ascii=False)
    (out / "data/index.json").write_text(text)
    (out / "data/index.js").write_text(f"HERA.index({text});\n")
    here = Path(__file__).resolve().parent
    (out / "index.html").write_bytes((here / "index.html").read_bytes())
    (out / "README.txt").write_bytes((here / "README.template.txt").read_bytes())
    for r in index["runs"]:
        print(f'{r["model"]:18s} {r["delivery"]:6s} episodes {r["episodes"]:3d} solved {r["solved"]:3d}')
    print("frames", sum(s["frames"] for s in summaries), "| wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
