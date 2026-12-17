"""Success per skill of a manipulation model measured call by call.

    python hera_eval/scoring/manipulation_scores.py RUN_DIR [RUN_DIR ...]

RUN_DIR holds one folder per episode with the `manipulation.jsonl` of a reference replay that had a
model behind the manipulation skills (HERA_MANIPULATOR_THEN=assisted). The rows of each episode are
matched, skill by skill and in order, to `hera_eval/reference/manipulation_instructions.jsonl`; a row whose
sentence differs from the list's is reported. Per skill: the instructions listed, those attempted
(a row exists and is not void), those succeeded; for picks also how many attempts touched the thing
with a finger and how many held it for at least one control step; for set-downs how many let go;
for doors and switches how many moved the joint by more than 2 % of its travel. For set-downs the
fall from where the thing was let go to where it came to rest is listed too (median and largest):
a set-down that succeeds by a long fall is a drop onto a wide target, not a placement.

A run of complete pick-and-place instructions (HERA_MANIPULATOR_PAIRS=1) is listed attempt by attempt
instead: how far the pick got, whether the thing was let go, how far it fell, whether it succeeded.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

LISTED = Path(__file__).resolve().parents[1] / "reference/manipulation_instructions.jsonl"
SKILLS = ("pick", "place", "open", "close", "turn_on", "turn_off")


def table(run: Path) -> dict:
    listed = defaultdict(list)
    for line in LISTED.read_text().splitlines():
        row = json.loads(line)
        listed[(row["episode"], row["skill"])].append(row)
    count = {skill: defaultdict(int) for skill in SKILLS}
    notes, falls = [], defaultdict(list)
    for (episode, skill), wanted in sorted(listed.items()):
        count[skill]["listed"] += len(wanted)
        log = run / episode / "manipulation.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        rows = [row for row in rows if row.get("skill", "pick") == skill]
        if len(rows) < len(wanted):
            notes.append(f"{episode}: {len(wanted) - len(rows)} of {len(wanted)} {skill} not reached")
        for want, row in zip(wanted, rows):
            c = count[skill]
            if row["instruction"] != want["sentence"]:
                notes.append(f"{episode} #{want['call']}: sentence {row['instruction']!r}, listed {want['sentence']!r}")
            if row.get("void"):
                c["void"] += 1
                notes.append(f"{episode} #{want['call']} {skill}: void ({row['void']})")
                continue
            c["attempted"] += 1
            c["succeeded"] += int(bool(row.get("success", row.get("picked"))))
            c["errors"] += int(row.get("error") is not None)
            if row.get("error"):
                notes.append(f"{episode} #{want['call']} {skill}: {row['error']}")
            if skill == "pick":
                c["touched"] += int(row.get("most_fingers_touching", 0) > 0)
                c["held"] += int(row.get("steps_held", 0) > 0)
            elif skill == "place":
                c["let go"] += int(bool(row.get("released")))
                if row.get("released_at") and row.get("rests_at"):
                    falls[(skill, bool(row.get("success")))].append(round(row["released_at"][2] - row["rests_at"][2], 3))
                if (row.get("placed") or {}).get("judge_error"):
                    notes.append(f"{episode} #{want['call']} place: {row['placed']['judge_error']}")
            else:
                c["moved"] += int(row.get("most_progress", 0) > 0.02)
            if row.get("assisted_ok") is False:
                notes.append(f"{episode} #{want['call']} {skill}: the primitive did not complete it ({row.get('assisted_detail')})")
    for (skill, ok), heights in sorted(falls.items()):
        heights.sort()
        notes.insert(0, f"{skill}, {'succeeded' if ok else 'failed'}: fell {heights[len(heights) // 2]} m (median), "
                        f"{heights[-1]} m (largest) over {len(heights)} set-downs let go")
    return {"run": str(run), "skills": {skill: dict(c) for skill, c in count.items()}, "notes": notes}


def pairs(run: Path) -> list:
    """The `pick_and_place` attempts of a run, one line each, and a line of totals."""
    rows = [(log.parent.name, json.loads(line)) for log in sorted(run.glob("*/manipulation.jsonl"))
            for line in log.read_text().splitlines()]
    rows = [(episode, row) for episode, row in rows if row.get("skill") == "pick_and_place"]
    stage = ("touched", "held", "picked", "released")
    got = lambda row, name: row.get("reached") in stage[stage.index(name):]                # noqa: E731
    lines = [f"{episode:34s} {row['instruction']!r:44s} " + " ".join(f"{name} {'yes' if got(row, name) else 'no ':3s}" for name in stage)
             + f" fell {row.get('fall_m')} m  there before {row.get('there_at_start')}  "
             + f"{'SUCCEEDED' if row.get('success') else 'failed'} ({row.get('error') or row.get('why')})" for episode, row in rows]
    if rows:
        lines.append(f"{len(rows)} attempts: " + ", ".join(f"{name} {sum(got(row, name) for _e, row in rows)}" for name in stage)
                     + f", succeeded {sum(bool(row.get('success')) for _e, row in rows)}")
    return lines


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        if pairs(Path(folder)):
            print(folder, *pairs(Path(folder)), sep="\n  ")
            continue
        out = table(Path(folder))
        print(out["run"])
        for skill, c in out["skills"].items():
            extra = ", ".join(f"{key} {c.get(key, 0)}" for key in ("touched", "held", "let go", "moved", "void", "errors") if key in c)
            print(f"  {skill:9s} listed {c.get('listed', 0):3d}  attempted {c.get('attempted', 0):3d}  "
                  f"succeeded {c.get('succeeded', 0):3d}" + (f"  ({extra})" if extra else ""))
        for note in out["notes"]:
            print("  -", note)
