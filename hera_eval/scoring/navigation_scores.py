#!/usr/bin/env python3
"""Navigation scores of a run with a navigation model behind `navigate`, over its legs.

    nav_scores.py RUN_DIR

A leg is one `navigate` call (a row of <episode>/navigation.jsonl). Per leg:
  SR     1 when the leg ended at its target (within 0.8 m of the thing, or inside the room)
  SPL    SR x reference length / max(length driven, reference length)
  nDTW   exp(-DTW(driven path, reference path) / (points of the reference x 0.8 m)), both paths
         resampled every 0.2 m
The reference is the planner's path from where the leg began, cut where it would count as arrived
(logged by hera_eval/models/navigation/navigator.py). A leg that began at its target has a reference of length 0: its
SPL is its SR. Legs for which the planner found no way are left out of SPL and nDTW and counted.
A leg starts, and its reference with it, where the start rule left the base (`backed_out_m`).
Legs skipped for want of a route instruction (HERA_NAVIGATOR_INSTRUCTIONS) are left out and counted.
Also printed per group: the legs on which the base moved at least 10 cm, and of the moves the
model asked for, the share of which nothing was carried out and the share that slid.
"""
import glob
import json
import math
import sys

STEP_M, THRESHOLD_M = 0.2, 0.8


def length(path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def resample(path):
    out, carry = [list(path[0])], 0.0
    for a, b in zip(path, path[1:]):
        d = math.dist(a, b)
        while d > 0 and carry + d >= STEP_M:
            t = (STEP_M - carry) / d
            a = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
            out.append(a)
            d, carry = math.dist(a, b), 0.0
        carry += d
    if math.dist(out[-1], path[-1]) > 1e-6:
        out.append(list(path[-1]))
    return out


def dtw(p, q):
    row = [math.inf] * (len(q) + 1)
    row[0] = 0.0
    for a in p:
        new = [math.inf] * (len(q) + 1)
        for j, b in enumerate(q, 1):
            new[j] = math.dist(a, b) + min(row[j], row[j - 1], new[j - 1])
        row = new
    return row[-1]


def main():
    rows = [json.loads(line) for f in sorted(glob.glob(sys.argv[1] + "/*/navigation.jsonl")) for line in open(f)]
    legs = [d for d in rows if not d.get("skipped")]
    if len(rows) > len(legs):
        print(f"skipped, no route instruction: {len(rows) - len(legs)} legs")
    for name, group in (("all legs", legs),
                        ("legs that need travel", [d for d in legs if d.get("reference") and len(d["reference"]) > 1]),
                        ("legs that begin at the target", [d for d in legs if d.get("reference") and len(d["reference"]) == 1])):
        scored = [d for d in group if d.get("reference")]
        if not group:
            continue
        spl, ndtw = [], []
        for d in scored:
            ref, driven = length(d["reference"]), length(d["path"])
            spl.append(float(d["ok"]) * (1.0 if max(ref, driven) < 1e-6 else ref / max(ref, driven)))
            r, p = resample(d["reference"]), resample(d["path"])
            ndtw.append(math.exp(-dtw(p, r) / (len(r) * THRESHOLD_M)))
        mean = lambda v: 100 * sum(v) / len(v) if v else float("nan")
        # Every move the model asked for: what the base did of it (`move`, `later_moves`), and whether it slid.
        done = [m for d in group for c in d["calls"] for m in ([c["move"]] if "move" in c else []) + c.get("later_moves", [])]
        slid = [how for d in group for c in d["calls"] for how in c.get("slid", [])]
        print(f"{name:30s} n={len(group):3d}  SR {mean([float(d['ok']) for d in group]):5.1f}  SPL {mean(spl):5.1f}  nDTW {mean(ndtw):5.1f}"
              f"  (no reference: {len(group) - len(scored)})  moved {sum(d['travel_m'] >= 0.1 for d in group):3d}"
              f"  moves {len(done)}: refused {mean([all(abs(v) < 1e-6 for v in m) for m in done]):.0f}%, slid {mean([bool(h) for h in slid]):.0f}%")


if __name__ == "__main__":
    main()
