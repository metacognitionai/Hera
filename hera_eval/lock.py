"""Freeze and verify the parts of the benchmark that define a result.

    python3 hera_eval/lock.py freeze    # write LOCK.json from the working tree
    python3 hera_eval/lock.py verify    # exit 1 and list every file that changed

A result is only comparable with another if both were produced under the same
LOCK.json. Seven groups cover the episode set and scene definitions, the agent-facing
tools and prompt, the scorer and its specification, the event and case runtime,
the stopping rules, navigation evaluation and paired references. The lock records content hashes.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "LOCK.json"
BENCHMARK_SCOPE = "simulator/scenes/benchmark_scope80.json"

# group -> glob patterns relative to the repository root
GROUPS = {
    "1_scenarios": [BENCHMARK_SCOPE, "simulator/scenes/splits.json", "simulator/scenes/*/episodes/*.json"],
    "2_tools": ["hera_eval/interface/*.py", "hera_eval/primitives/*.py", "hera_eval/models/**/*.py",
                "hera_eval/__main__.py", "hera_eval/paths.py", "hera_eval/splits.py",
                "hera_eval/reference/replay.py", "hera_eval/reference/conversion.py", "hera_eval/reference/known.py", "hera_eval/episode/*.py",
                "hera_eval/agents/mcp_bridge.py",
                "simulator/src/evaluation_benchmarks/__init__.py",
                "simulator/src/evaluation_benchmarks/runtime_api.py",
                "simulator/src/evaluation_benchmarks/core/*.py",
                "simulator/src/evaluation_benchmarks/isaac_runtime/*.py",
                "simulator/src/evaluation_benchmarks/robots/*.py",
                "simulator/src/evaluation_benchmarks/scenario/direct_placement*.py",
                "simulator/src/evaluation_benchmarks/manipulation/*.py",
                "simulator/src/evaluation_benchmarks/vla/*.py"],
    "3_scorer": ["simulator/src/evaluation_benchmarks/hera_scoring/**/*.py",
                 "simulator/scoring_spec/**/*", "hera_eval/scoring/*.py", "hera_eval/reporting/report.py"],
    "4_events": ["simulator/src/evaluation_benchmarks/scenario/*.py"],
    "5_stopping": ["hera_eval/interface/session.py", "hera_eval/episode/service.py", "hera_eval/episode/serve.py",
                   "simulator/src/evaluation_benchmarks/scenario/case_runtime.py"],
    "6_navigation_eval": ["simulator/src/evaluation_benchmarks/navigation_benchmark/*.py",
                          "simulator/scripts/evaluate_navigation.py"],
    "7_references": ["reference_trajectories/manifest.json"],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot():
    groups = {}
    for name, patterns in GROUPS.items():
        files = {}
        for pattern in patterns:
            for p in sorted(ROOT.glob(pattern)):
                if p.is_file() and "__pycache__" not in p.parts:
                    files[p.relative_to(ROOT).as_posix()] = sha(p)
        digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        groups[name] = {"files": len(files), "sha256": digest, "by_file": files}
    return groups


def episodes():
    scope = json.loads((ROOT / BENCHMARK_SCOPE).read_text())
    def walk(x):
        if isinstance(x, dict):
            if x.get("split") == "active" and "episode" in x:
                yield x["episode"]
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
    return sorted(set(walk(scope)))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        active = episodes()
        LOCK.write_text(json.dumps({"schema": "hera-lock/v1",
                                    "active_episodes": len(active), "episodes": active,
                                    "groups": snapshot()}, indent=1) + "\n")
        print(f"wrote {LOCK} ({len(active)} active episodes)")
    elif cmd == "verify":
        document = json.loads(LOCK.read_text())
        locked = document["groups"]
        now = snapshot()
        bad = 0
        for name in GROUPS:
            a, b = locked[name]["by_file"], now[name]["by_file"]
            changed = sorted(k for k in a.keys() & b.keys() if a[k] != b[k])
            added, removed = sorted(b.keys() - a.keys()), sorted(a.keys() - b.keys())
            state = "ok" if not (changed or added or removed) else "CHANGED"
            print(f"{state:8s} {name}: {len(b)} files")
            for label, items in (("changed", changed), ("added", added), ("removed", removed)):
                for item in items:
                    bad += 1
                    print(f"   {label}: {item}")
        if not bad and document["episodes"] != episodes():
            print("CHANGED  active episode IDs")
            bad += 1
        if not bad and now["7_references"]["files"]:
            root = ROOT / "reference_trajectories"
            records = json.loads((root / "manifest.json").read_text())["episodes"]
            if sorted(r["episode"] for r in records) != document["episodes"]:
                print("CHANGED  reference episode IDs")
                bad += 1
            for record in records:
                for name, digest in record["sha256"].items():
                    path = root / record["episode"] / name
                    if not path.is_file() or sha(path) != digest:
                        print(f"CHANGED  {path.relative_to(ROOT)}")
                        bad += 1
            if not bad:
                print(f"ok       {len(records)} paired trajectories")
        sys.exit(1 if bad else 0)
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
