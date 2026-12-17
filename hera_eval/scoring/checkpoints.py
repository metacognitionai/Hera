#!/usr/bin/env python3
"""Every authored checkpoint as passed (1), not passed (0) or not applicable, for scored episode folders.

    checkpoints.py RUN_DIR [REFERENCE_DIR] [--episodes]

RUN_DIR and REFERENCE_DIR hold one folder per episode with the official scorer's `score/` output;
REFERENCE_DIR is the replay of the episodes' own references. Nothing is run or rescored here.

A checkpoint that the scorer compiles into goal, process or event units passes when all of them are
full. The scorer only records the others (a value or a category); they are decided here:

  rooms         passes when no room off the route was entered
  time          passes when the agent itself ended the episode inside its time limit with every
                applicable goal met
  path length   not a checkpoint: reported as SPL / SPE (success x reference length / max(length, reference))
  anything else passes when it matches what the reference did: the same category, the same
                yes/no and named choices, and no count above the reference's

A recorded checkpoint with nothing of that kind to compare (only times or free lists) is left out
and counted as `unscorable`. Capabilities come from the scoring specification's checkpoint_capabilities.json.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

if not __package__:
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "paths.py"), run_name="__main__")

from hera_eval.paths import REFERENCE_DIR, ensure_simulator_importable, scoring_capabilities_path

ensure_simulator_importable()
from evaluation_benchmarks.hera_scoring import spec  # noqa: E402

DIMENSIONS = ("goal", "process", "event_handling", "navigation")
PATH = re.compile(r"path length|base path|base distance", re.I)
TIME = re.compile(r"\btimes?\b|duration", re.I)
SCORED = "GPR"


def rows(path):
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except OSError:
        return []


def kind(criterion: str, text: str) -> str:
    if criterion.split(".")[1] == "navigation":
        if PATH.search(text):
            return "path"
        if TIME.search(text) and "rooms entered" not in text.lower():
            return "time"
    return "other"


def agrees(value, reference):
    """True / False when the two can be compared, None when there is nothing to compare."""
    if isinstance(value, bool) or isinstance(reference, bool) or isinstance(value, str) or isinstance(reference, str):
        return value == reference
    if isinstance(value, int) and isinstance(reference, int):
        return value <= reference                       # a count: no more than the reference needed
    if isinstance(value, dict) and isinstance(reference, dict):
        if "other_rooms" in value:
            return not value["other_rooms"]
        parts = [agrees(value.get(key), ref) for key, ref in reference.items()]
        parts = [p for p in parts if p is not None]
        return all(parts) if parts else None
    return None                                          # times, lengths, free lists


def recorded(entry):
    """(category, value) of the first recorded unit of a checkpoint."""
    for unit, got in sorted((entry.get("category_or_value") or {}).items()):
        if unit.split(".")[1][0] not in SCORED:
            return got.get("category"), got.get("value")
    return None, None


def paired_folder(reference_dir: Path, name: str) -> Path:
    """Accept both episode IDs and legacy run-folder separators."""
    exact = reference_dir / name
    if exact.is_dir():
        return exact
    alternate = name.replace("--", "@", 1) if "--" in name else name.replace("@", "--", 1)
    return reference_dir / alternate


def episode(folder: Path, reference: Path, text):
    """{checkpoint: 1 | 0 | None | 'unscorable' | 'path'} for one scored episode."""
    metrics = (rows(folder / "score/episode_metrics.jsonl") or [{}])[0]
    in_time = metrics.get("termination_cause") == "agent_stop" and metrics.get("gcr") == 1.0
    theirs = {r["criterion_id"]: r for r in rows(reference / "score/criterion_evidence.jsonl")}
    out = {}
    for entry in rows(folder / "score/criterion_evidence.jsonl"):
        criterion = entry["criterion_id"]
        got = entry.get("category_or_value") or {}
        scored = [v.get("status") for u, v in got.items() if u.split(".")[1][0] in SCORED]
        what = kind(criterion, text.get(criterion, ""))
        if scored:
            live = [s for s in scored if s != "not_applicable"]
            out[criterion] = None if not live else int(all(s == "full" for s in live))
        elif what == "path":
            out[criterion] = "path"
        elif what == "time":
            out[criterion] = int(in_time)
        else:
            category, value = recorded(entry)
            ref_category, ref_value = recorded(theirs.get(criterion) or {})
            if category == "not_applicable":
                out[criterion] = None
            elif category is not None and ref_category not in (None, "not_applicable"):
                out[criterion] = int(category == ref_category)
            else:
                same = agrees(value, ref_value)
                out[criterion] = "unscorable" if same is None else int(same)
    return out, metrics


def path_length(folder: Path):
    for row in reversed(rows(folder / "case_log.jsonl")):
        if row.get("kind") == "episode_end":
            return (row.get("summary") or {}).get("base_path_m")
    return None


def parse_run(argv=None, *, detailed=False, description=None):
    parser = argparse.ArgumentParser(description=description or __doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("reference", nargs="?", metavar="REFERENCE_REPLAY_DIR", type=Path)
    choice.add_argument("--reference-dir", type=Path, help="defaults to bundled reference trajectories")
    if detailed:
        parser.add_argument("--episodes", action="store_true", help="one line per episode as well")
    args = parser.parse_args(argv)
    args.reference = args.reference_dir or args.reference or REFERENCE_DIR
    for path in (args.run, args.reference):
        if not path.is_dir():
            parser.error(f"missing directory: {path}")
    return args


def main(argv=None) -> None:
    args = parse_run(argv, detailed=True)
    cases = [p.stem for p in sorted(spec.CASES_DIR.glob("*.json"))]
    text = {c["id"]: c["text"] for case in cases for c in spec.criteria(case)}
    capability = json.loads(scoring_capabilities_path().read_text())["checkpoints"]

    by_dimension, by_capability = defaultdict(Counter), defaultdict(Counter)
    left_out, spl, solved, count = Counter(), [], 0, 0
    for folder in sorted(p for p in args.run.iterdir() if (p / "score/criterion_evidence.jsonl").exists()):
        paired = paired_folder(args.reference, folder.name)
        results, metrics = episode(folder, paired, text)
        count += 1
        success = bool(metrics.get("accepted_complete"))
        solved += success
        length, ref_length = path_length(folder), path_length(paired)
        if length and ref_length:
            spl.append(success * ref_length / max(length, ref_length))
        tally = Counter()
        for criterion, result in results.items():
            if result in ("unscorable", "path") or result is None:
                left_out[{None: "not_applicable"}.get(result, result)] += 1
                continue
            dimension = criterion.split(".")[1]
            for table, key in ((by_dimension, dimension), (by_capability, capability.get(criterion, "unmapped"))):
                table[key]["passed"] += result
                table[key]["of"] += 1
            tally["passed"] += result
            tally["of"] += 1
        if args.episodes:
            print(f"{folder.name:44s} SR {int(success)}  checkpoints {tally['passed']}/{tally['of']}")

    def line(name, c):
        return f"  {name:24s} {c['passed']:5d} / {c['of']:5d}  {100 * c['passed'] / max(c['of'], 1):5.1f}%"

    total = Counter()
    for c in by_dimension.values():
        total.update(c)
    print(f"{count} episodes, {solved} solved; SPE/SPL {sum(spl) / len(spl):.3f} over {len(spl)}" if spl
          else f"{count} episodes, {solved} solved")
    print(line("all checkpoints", total))
    print("by dimension")
    for name in DIMENSIONS:
        print(line(name, by_dimension[name]))
    print("by capability")
    for name in sorted(by_capability):
        print(line(name, by_capability[name]))
    print("left out:", dict(left_out))


if __name__ == "__main__":
    main()
