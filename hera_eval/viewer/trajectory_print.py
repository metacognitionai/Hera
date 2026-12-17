#!/usr/bin/env python3
"""One episode as run by several agents, laid out for printing (A4 landscape) from a browser.

    trajectory_print.py EPISODE OUT.html [RUN ...]

Page 1: what was asked, and the outcome of each agent with the checkpoints it missed.
Then "after each request": for every thing a person said, what each agent did next, side by side.
Then one section per agent: every tool call in order with its result, the frame the call ended on,
and what the agent wrote or thought before it (as far as its harness records that).
Read-only on the run folders; uses the loaders of trajectory_viewer.py.
"""
import html, json, sys
from pathlib import Path

if __package__:
    from . import trajectory_viewer as V
else:
    import trajectory_viewer as V

E = html.escape


def call_text(s):
    args = ", ".join(str(v) for v in s["args"].values())
    return f'{s["tool"]}({args})'


def segments(steps):
    """Steps grouped by the person message that precedes them: [(message or None, [steps])]."""
    out = [(None, [])]
    for s in steps:
        if s["kind"] == "user":
            out.append((s["text"], []))
        else:
            out[-1][1].append(s)
    return [seg for seg in out if seg[0] or seg[1]]


def chips(steps, limit=14):
    calls = [s for s in steps if s["kind"] == "tool"]
    bits = []
    for s in calls[:limit]:
        ok = (s.get("result") or {}).get("ok", True)
        reason = (s.get("result") or {}).get("reason")
        bits.append(f'<span class="chip{"" if ok else " bad"}">{E(call_text(s))}{"" if ok else " ✗ " + E(str(reason))}</span>')
    if len(calls) > limit:
        bits.append(f'<span class="more">… {len(calls) - limit} more calls</span>')
    said = [s["text"].strip() for s in steps if s["kind"] == "say" and "API error" not in s["text"]]
    note = f'<div class="said">“{E(said[-1][:260])}{"…" if len(said[-1]) > 260 else ""}”</div>' if said else ""
    return " ".join(bits) + note


def summary_row(run, d):
    model, harness, _ = d["info"]
    m, u = d["metrics"], d["usage"]
    solved = bool(m.get("accepted_complete"))
    pct = lambda v: "–" if v is None else f"{100 * v:.0f}%"
    failed = [x for x in d["units"] if x.get("kind") != "diagnostic" and x.get("status") != "full"]
    why = "<br>".join(f'<b>{E(x.get("kind", ""))}</b>: {E(x.get("label", ""))} <span class="muted">({E(str(x.get("reason", ""))[:150])})</span>' for x in failed) or "every applicable checkpoint passed"
    return (f'<tr><td><b>{E(model)}</b><br><span class="muted">{E(harness)}</span></td>'
            f'<td class="{"ok" if solved else "bad"}"><b>{"Solved" if solved else "Not solved"}</b></td>'
            f'<td>{pct(m.get("gcr"))}</td><td>{pct(m.get("pcr"))}</td><td>{pct(V.event_rate(m))}</td>'
            f'<td>{d["calls"]}</td><td>{(u.get("wall_s") or 0) / 60:.0f} min</td><td>{u.get("sim_time", 0):.0f} s</td><td class="why">{why}</td></tr>')


def agent_section(run, d):
    model, harness, note = d["info"]
    out = [f'<section class="agent"><h2>{E(model)} <span class="muted">in {E(harness)}</span></h2><p class="muted">{E(note)}</p><table class="steps"><thead><tr><th>#</th><th>t (s)</th><th>Call</th><th>Result</th><th>Before the call, the agent wrote or thought</th><th>Frame</th></tr></thead><tbody>']
    n, pending = 0, []
    for s in d["steps"]:
        k = s["kind"]
        if k == "user":
            out.append(f'<tr class="person"><td colspan="6"><b>Person:</b> {E(s["text"])}</td></tr>')
        elif k in ("think", "say"):
            if "API error" not in s["text"]:
                pending.append(("thought" if k == "think" else "said", " ".join(s["text"].split())))
        elif k == "tool":
            n += 1
            r = s.get("result") or {}
            ok = r.get("ok", True)
            res = ("ok" if ok else f'failed: {r.get("reason")}') + (f'; holding {r["holding"]}' if r.get("holding") else "")
            seen = [o.get("id", "") for o in r.get("objects") or []]
            if seen: res += "; sees " + ", ".join(seen[:6]) + (" …" if len(seen) > 6 else "")
            text = "<br>".join(f'<i>{kind}:</i> {E(t[:420])}{"…" if len(t) > 420 else ""}' for kind, t in pending[-2:])
            pending = []
            thumb = V.thumb(s["images"][-1]) if s["images"] else None
            img = f'<img src="data:image/jpeg;base64,{thumb}" alt="">' if thumb else ""
            t = r.get("time")
            out.append(f'<tr class="{"" if ok else "failed"}"><td>{n}</td><td>{"" if t is None else f"{t:.0f}"}</td><td class="call">{E(call_text(s))}</td><td>{E(res)}</td><td class="txt">{text}</td><td class="frame">{img}</td></tr>')
    if pending:
        out.append(f'<tr><td colspan="6" class="txt"><i>at the end:</i> {E(pending[-1][1][:600])}</td></tr>')
    out.append("</tbody></table></section>")
    return "".join(out)


CSS = """
@page { size: A4 landscape; margin: 11mm 10mm; }
* { box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font: 9.5pt/1.35 "Helvetica Neue", Helvetica, Arial, sans-serif; color: #111; margin: 0; padding: 12px 18px; }
h1 { font-size: 17pt; margin: 0 0 2px; } h2 { font-size: 13pt; margin: 0 0 4px; } h3 { font-size: 11pt; margin: 14px 0 4px; }
.muted { color: #666; font-weight: normal; } .ok { color: #0b6b5d; } .bad { color: #b3261e; }
table { border-collapse: collapse; width: 100%; } th, td { text-align: left; vertical-align: top; padding: 3px 6px; border-bottom: 0.5pt solid #ccc; }
thead th { border-top: 1pt solid #111; border-bottom: 0.7pt solid #111; font-weight: 600; }
table { border-bottom: 1pt solid #111; }
.why { font-size: 8.5pt; } .asked li { margin: 2px 0; }
.compare td { width: 23%; font-size: 8.5pt; } .compare td.when { width: 8%; font-size: 9pt; }
.chip { display: inline-block; background: #eef2f6; border-radius: 3px; padding: 0 4px; margin: 1px 1px; font-family: Menlo, Consolas, monospace; font-size: 7.6pt; white-space: nowrap; }
.chip.bad { background: #fbe4e1; color: #8c1d18; } .more { color: #666; font-size: 8pt; }
.said { color: #333; font-style: italic; margin-top: 3px; } .heard { background: #fff3d6; border-left: 2px solid #e2b23c; padding: 1px 5px; margin-bottom: 3px; }
section.agent { break-before: page; } .steps td { font-size: 8.5pt; } .steps tr { break-inside: avoid; }
.steps td.call { font-family: Menlo, Consolas, monospace; font-size: 8pt; white-space: nowrap; } .steps td.txt { color: #333; width: 38%; }
.steps td.frame { width: 96px; padding: 2px; } .steps img { width: 92px; display: block; border-radius: 2px; }
tr.person td { background: #fff3d6; } tr.failed td.call, tr.failed td:nth-child(4) { color: #b3261e; }
.compare { break-before: page; } .foot { color: #666; font-size: 8pt; margin-top: 8px; }
@media screen { body { max-width: 1180px; margin: 0 auto; } }
"""


def main():
    episode, out = sys.argv[1], Path(sys.argv[2])
    runs = sys.argv[3:] or [V.REFERENCE]
    data = {r: V.load(r, episode) for r in runs if (Path(r) / episode).is_dir()}
    if not data:
        raise SystemExit(f"No trajectories for {episode}")
    said = next(iter(data.values()))["messages"]
    case = episode.split("@")[0]
    head = (f'<h1>{E(case.replace("_", " "))} <span class="muted">· layout {E(episode.split("@")[1])}</span></h1>'
            f'<p class="muted">HERA episode {E(episode)}, run by {len(data)} runs. '
            'Times are simulated seconds. An agent sees only camera frames, the names of things it has seen, and what people say.</p>'
            '<h3>What the people say</h3><ul class="asked">' + "".join(f'<li><b>{E(m["speaker"])}</b>, {m["time"]:.0f} s: “{E(m["text"])}”</li>' for m in said)
            + f'</ul><p class="muted">As heard in the run of {E(next(iter(data.values()))["info"][0])}; later lines depend on what the robot does, so their times and wording can differ between agents.</p>'
            '<h3>Outcome</h3><table><thead><tr><th>Agent</th><th>Episode</th><th>Goal</th><th>Process</th><th>Event</th><th>Calls</th><th>Wall time</th><th>Sim time</th><th>Checkpoints not passed</th></tr></thead><tbody>'
            + "".join(summary_row(r, d) for r, d in data.items()) + "</tbody></table>")
    segs = {r: segments(d["steps"]) for r, d in data.items()}
    rows = max(len(s) for s in segs.values())
    comp = ['<div class="compare"><h2>After each request: what each agent did next</h2><p class="muted">One row per thing a person said, in the order each agent heard it. Calls are in order; a red call failed, with the reason the tool gave.</p><table class="compare"><thead><tr><th>Request</th>'
            + "".join(f'<th>{E(data[r]["info"][0])}</th>' for r in data) + "</tr></thead><tbody>"]
    for i in range(rows):
        comp.append(f'<tr><td class="when">{"start" if i == 0 and all((s[0][0] is None) for s in segs.values() if s) else "#" + str(i + 1)}</td>')
        for r in data:
            if i < len(segs[r]):
                msg, steps = segs[r][i]
                comp.append(f'<td>{f"<div class=heard>{E(msg)}</div>" if msg else ""}{chips(steps)}</td>')
            else:
                comp.append('<td class="muted">–</td>')
        comp.append("</tr>")
    comp.append("</tbody></table></div>")
    body = head + "".join(comp) + "".join(agent_section(r, d) for r, d in data.items())
    foot = '<p class="foot">Generated from the run folders on the evaluation controller. To make a PDF: print from the browser (A4, landscape, background graphics on).</p>'
    out.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{E(episode)}</title><style>{CSS}</style></head><body>{body}{foot}</body></html>')
    print("agents:", [data[r]["info"][0] for r in data], "| wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
