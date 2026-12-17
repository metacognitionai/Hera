#!/usr/bin/env python3
"""One episode as run by several agents, side by side, in one HTML file.

    trajectory_viewer.py EPISODE OUT.html [RUN ...]

For each run: what the people said and when, what the agent wrote or thought (as far as its
harness records it), every tool call with its result, and the images the tool returned.
Read-only on the run folders. Images are reduced to thumbnails and embedded.
"""
import base64, html, io, json, sys
from pathlib import Path
REFERENCE = Path(__file__).resolve().parents[2] / "reference_trajectories"


def metadata(folder):
    replay = folder / "replay.json"
    if replay.is_file():
        return json.loads(replay.read_text())
    return {}


def describe(folder, usage):
    if (folder / "replay.json").is_file():
        return ("Reference", "Scripted replay", "Sighted reference. Calls include searches and finish.")
    harness = usage.get("harness") or "agent"
    return (usage.get("model") or folder.parent.name, harness, "Text and frames depend on the harness log.")


def rows(path):
    try:
        with path.open() as stream:
            return [json.loads(line) for line in stream if line.strip()]
    except OSError:
        return []


def thumb(data):
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
        im.thumbnail((360, 360))
        out = io.BytesIO(); im.save(out, "JPEG", quality=62)
        return base64.b64encode(out.getvalue()).decode()
    except Exception:
        return None


def claude_steps(log):
    steps, by_id = [], {}
    for d in log:
        t = d.get("type")
        if t == "user":
            c = d["message"]["content"]
            if isinstance(c, str):
                steps.append({"kind": "user", "text": c})
            else:
                for block in c:
                    if block.get("type") != "tool_result": continue
                    step = by_id.get(block.get("tool_use_id"))
                    if step is None: continue
                    for part in block.get("content") or []:
                        if isinstance(part, dict) and part.get("type") == "image":
                            step["images"].append(part["source"]["data"])
        elif t == "assistant":
            for block in d["message"]["content"]:
                if block.get("type") == "thinking" and block.get("thinking", "").strip():
                    steps.append({"kind": "think", "text": block["thinking"]})
                elif block.get("type") == "text" and block.get("text", "").strip():
                    steps.append({"kind": "say", "text": block["text"]})
                elif block.get("type") == "tool_use":
                    step = {"kind": "tool", "tool": block["name"].replace("mcp__hera__", ""), "args": block.get("input") or {}, "images": []}
                    by_id[block["id"]] = step; steps.append(step)
    return steps


def codex_steps(log):
    steps = []
    for d in log:
        if d.get("method") != "item/completed": continue
        item = d["params"]["item"]; t = item.get("type")
        if t == "userMessage":
            steps.append({"kind": "user", "text": " ".join(c.get("text", "") for c in item.get("content") or [])})
        elif t == "agentMessage" and item.get("text", "").strip():
            steps.append({"kind": "say", "text": item["text"]})
        elif t == "reasoning":
            text = "\n".join(str(x.get("text", x) if isinstance(x, dict) else x) for x in (item.get("summary") or []) + (item.get("content") or []))
            if text.strip(): steps.append({"kind": "think", "text": text})
        elif t == "mcpToolCall":
            images = [c["data"] for c in ((item.get("result") or {}).get("content") or []) if c.get("type") == "image"]
            steps.append({"kind": "tool", "tool": item["tool"], "args": item.get("arguments") or {}, "images": images})
    return steps


def agy_steps(log):
    steps = []
    def add_text(kind, text):
        if steps and steps[-1]["kind"] == kind: steps[-1]["text"] += text
        else: steps.append({"kind": kind, "text": text})
    for d in log:
        u = (d.get("params") or {}).get("update") or {}
        k = u.get("sessionUpdate")
        text = (u.get("content") or {}).get("text", "") if isinstance(u.get("content"), dict) else ""
        if k == "user_message_chunk": add_text("user", text)
        elif k == "agent_thought_chunk": add_text("think", text)
        elif k == "agent_message_chunk": add_text("say", text)
        elif k == "tool_call":
            name = u.get("name", "")
            if name.startswith("mcp_hera_"):
                args = dict(u.get("rawInput") or {}); note = args.pop("toolSummary", None)
                steps.append({"kind": "tool", "tool": name[len("mcp_hera_"):], "args": args, "images": [], "note": note})
            elif name == "read_file":
                steps.append({"kind": "opened", "text": str((u.get("rawInput") or {}).get("Path", "")).split("/steps/")[-1]})
            else:
                steps.append({"kind": "say", "text": f"[harness tool: {name}]"})
    return [s for s in steps if s["kind"] in ("tool", "opened") or s.get("text", "").strip()]


def load(run, episode):
    folder = Path(run) / episode
    log = rows(folder / "agent.jsonl")
    usage = json.loads((folder / "usage.json").read_text()) if (folder / "usage.json").exists() else {}
    info = describe(folder, usage)
    loaders = {"codex": codex_steps, "agy": agy_steps, "antigravity": agy_steps,
               "claude": claude_steps, "claude code": claude_steps}
    loader = loaders.get(info[1].lower())
    steps = loader(log) if loader else []
    replay = metadata(folder)
    messages = replay.get("heard") or rows(folder / "messages.jsonl")
    if replay:
        usage.update(sim_time=replay.get("time") or 0, delivery="scripted")
    results = rows(folder / "tools.jsonl") or rows(folder / "actions.jsonl")
    calls = [s for s in steps if s["kind"] == "tool"]
    if not calls:
        for row in results:
            step = {"kind": "tool", "tool": row.get("action") or row.get("tool"),
                    "args": row.get("args") or {}, "images": []}
            steps.append(step)
            calls.append(step)
    for step, row in zip(calls, results):
        step["result"] = row.get("result") or {}
        step["wall_s"] = row.get("wall_s")
    metrics = (rows(folder / "score/episode_metrics.jsonl") or [{}])[0]
    units = [u for u in rows(folder / "score/unit_results.jsonl") if u.get("applicability") == "applicable"]
    return {"info": info, "messages": messages, "steps": steps, "metrics": metrics, "units": units, "usage": usage, "calls": len(calls), "matched": min(len(calls), len(results)), "logged": len(results)}


E = html.escape


def result_line(r):
    if not r: return '<span class="muted">no result recorded</span>'
    bits = [f'<b class="{"ok" if r.get("ok") else "bad"}">{"ok" if r.get("ok") else "failed"}</b>']
    if r.get("reason"): bits.append(f'<span class="bad">{E(str(r["reason"]))}</span>')
    if r.get("time") is not None: bits.append(f't = {r["time"]:g} s')
    if r.get("holding"): bits.append(f'holding {E(str(r["holding"]))}')
    seen = [o.get("id", "") for o in r.get("objects") or []]
    if seen: bits.append("sees " + E(", ".join(seen[:8])) + (" …" if len(seen) > 8 else ""))
    for s in r.get("sounds") or []: bits.append("hears " + E(json.dumps(s, ensure_ascii=False))[:160])
    return " · ".join(bits)


def event_rate(m):
    """Events handled over events that came up (handled or missed), from the scorer's families."""
    fam = (m.get("event_families") or {}).values()
    seen = sum(f.get("handled", 0) + f.get("missed", 0) for f in fam)
    return sum(f.get("handled", 0) for f in fam) / seen if seen else None


def column(run, data):
    model, harness, note = data["info"]
    m, u = data["metrics"], data["usage"]
    solved = bool(m.get("accepted_complete"))
    pct = lambda v: "–" if v is None else f"{100 * v:.0f}%"
    out = [f'<section class="col"><header><h2>{E(model)}</h2><div class="harness">{E(harness)}</div>',
           f'<div class="verdict {"ok" if solved else "bad"}">{"Solved" if solved else "Not solved"}</div>',
           f'<div class="scores">Goal {pct(m.get("gcr"))} · Process {pct(m.get("pcr"))} · Event {pct(event_rate(m))}</div>',
           f'<div class="muted">{data["calls"]} tool calls · {(u.get("wall_s") or 0) / 60:.0f} min · sim {u.get("sim_time", 0):g} s · ended: {E(str(m.get("termination_cause", "?")))}</div>']
    failed = [x for x in data["units"] if x.get("kind") != "diagnostic" and x.get("status") != "full"]
    if failed:
        out.append('<ul class="units">' + "".join(f'<li><b>{E(x.get("kind", ""))}</b> {E(x.get("label", ""))}: <span class="bad">{E(x.get("status", ""))}</span><div class="muted">{E(str(x.get("reason", "")))}</div></li>' for x in failed) + "</ul>")
    else:
        out.append('<div class="muted">Every applicable checkpoint unit is full.</div>')
    out.append(f'<p class="note">{E(note)}</p></header><ol class="steps">')
    n = 0
    for s in data["steps"]:
        k = s["kind"]
        if k == "user":
            out.append(f'<li class="user"><span class="tag">person</span>{E(s["text"])}</li>')
        elif k == "think":
            short = len(s["text"]) < 500
            out.append(f'<li class="think"><details{" open" if short else ""}><summary>thinking · {len(s["text"])} chars</summary><pre>{E(s["text"].strip())}</pre></details></li>')
        elif k == "say":
            out.append(f'<li class="say"><span class="tag">agent</span>{E(s["text"].strip())}</li>')
        elif k == "opened":
            out.append(f'<li class="opened">opened image {E(s["text"])}</li>')
        else:
            n += 1
            r = s.get("result") or {}
            imgs = [t for t in (thumb(i) for i in s["images"]) if t]
            labels = r.get("frames") or []
            pics = "".join(f'<figure><img loading="lazy" src="data:image/jpeg;base64,{t}" alt="frame">{f"<figcaption>{E(str(labels[i]))}</figcaption>" if i < len(labels) else ""}</figure>' for i, t in enumerate(imgs))
            none = f'<div class="muted small">{len(labels)} image(s) returned, not in this harness log</div>' if labels and not imgs else ""
            out.append(f'<li class="tool {"" if r.get("ok", True) else "failed"}"><div class="call"><span class="n">{n}</span><b>{E(s["tool"])}</b> <code>{E(json.dumps(s["args"], ensure_ascii=False))}</code></div>'
                       + (f'<div class="muted small">{E(s["note"])}</div>' if s.get("note") else "")
                       + f'<div class="res">{result_line(r)}</div>{f"<div class=pics>{pics}</div>" if pics else none}'
                       + f'<details class="raw"><summary>raw result</summary><pre>{E(json.dumps(r, ensure_ascii=False, indent=1))}</pre></details></li>')
    out.append("</ol></section>")
    return "".join(out)


CSS = """
:root{--bg:#f6f5f1;--card:#fff;--ink:#1c2b36;--muted:#6b7785;--rule:#dcdfe3;--ok:#0b7f6f;--bad:#b3261e;--person:#fff3d6;--personb:#e2b23c;--think:#f1eefb;--say:#eaf3ff;--code:#f1f2f4}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#14181c;--card:#1d2329;--ink:#e6e9ec;--muted:#98a3ae;--rule:#333c45;--ok:#4fd1bd;--bad:#ff8a80;--person:#3a3016;--personb:#b8902c;--think:#2a2540;--say:#1d2c40;--code:#262d34}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
.top{padding:20px 24px 8px}h1{margin:0 0 4px;font-size:20px}.muted{color:var(--muted)}.small{font-size:12px}
.said{margin:10px 0 0;padding:0;list-style:none}.said li{background:var(--person);border-left:3px solid var(--personb);padding:6px 10px;margin:4px 0;border-radius:4px}
.grid{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(340px,1fr);gap:14px;padding:14px 24px 40px;overflow-x:auto;align-items:start}
.col{background:var(--card);border:1px solid var(--rule);border-radius:8px;min-width:0}
.col header{padding:14px 14px 8px;border-bottom:1px solid var(--rule);position:sticky;top:0;background:var(--card);border-radius:8px 8px 0 0;z-index:1}
h2{margin:0;font-size:16px}.harness{color:var(--muted);font-size:12px}.verdict{font-weight:700;margin-top:6px}.ok{color:var(--ok)}.bad{color:var(--bad)}
.scores{font-variant-numeric:tabular-nums}.units{margin:6px 0 0;padding-left:16px;font-size:12px}.note{font-size:12px;color:var(--muted);margin:8px 0 0}
.steps{list-style:none;margin:0;padding:10px 12px}.steps li{margin:8px 0;border-radius:6px;padding:8px 10px;overflow-wrap:anywhere}
.user{background:var(--person);border-left:3px solid var(--personb)}.think{background:var(--think)}.say{background:var(--say)}
.opened{color:var(--muted);font-size:12px;padding:0 10px!important;margin:2px 0!important}
.tool{border:1px solid var(--rule)}.tool.failed{border-color:var(--bad)}.tag{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin-right:8px}
.n{display:inline-block;min-width:22px;color:var(--muted);font-variant-numeric:tabular-nums}code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:12px}
.res{font-size:12.5px;margin-top:4px}.pics{display:flex;gap:6px;overflow-x:auto;margin-top:6px}figure{margin:0;flex:none}img{height:130px;border-radius:4px;display:block;cursor:zoom-in}
img.big{height:auto;max-width:92vw;max-height:92vh;position:fixed;inset:0;margin:auto;z-index:9;box-shadow:0 0 0 100vmax rgba(0,0,0,.75);cursor:zoom-out}
figcaption{font-size:10.5px;color:var(--muted);text-align:center}pre{white-space:pre-wrap;margin:6px 0 0;font:12px/1.4 ui-monospace,Menlo,monospace}
summary{cursor:pointer;color:var(--muted);font-size:12px}.raw{margin-top:4px}
"""


def main():
    episode, out = sys.argv[1], Path(sys.argv[2])
    runs = sys.argv[3:] or [REFERENCE]
    data = {r: load(r, episode) for r in runs if (Path(r) / episode).is_dir()}
    if not data:
        raise SystemExit(f"No trajectories for {episode}")
    said = next(iter(data.values()))["messages"]
    head = (f'<div class="top"><h1>{E(episode)}</h1><div class="muted">The same episode run by {len(data)} runs. '
            f'Steps are in each agent\'s own order; t is simulated time.</div><ul class="said">'
            + "".join(f'<li><b>{E(m["speaker"])}</b> at {m["time"]:g} s: {E(m["text"])}</li>' for m in said)
            + '</ul><div class="muted small">What the people say in this episode (taken from the first run; later lines depend on what the agent does, so they can differ between agents).</div></div>')
    body = '<div class="grid">' + "".join(column(r, d) for r, d in data.items()) + "</div>"
    js = "<script>document.addEventListener('click',e=>{if(e.target.tagName==='IMG')e.target.classList.toggle('big')})</script>"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{E(episode)} · trajectories</title><style>{CSS}</style></head><body>{head}{body}{js}</body></html>')
    for r, d in data.items():
        print(f"{d["info"][0]:18s} steps {len(d['steps']):3d}  tool calls {d['calls']:3d} (bridge log {d['logged']})  images {sum(len(s.get('images', [])) for s in d['steps'])}")
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
