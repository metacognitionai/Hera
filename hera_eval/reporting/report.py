#!/usr/bin/env python3
"""Read official scored episode folders; no simulator, scorer execution or model calls."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

if not __package__:
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "paths.py"), run_name="__main__")

from hera_eval.paths import REPO_ROOT as ROOT, REFERENCE_DIR, ensure_simulator_importable, scoring_capabilities_path
from hera_eval.scoring import checkpoints as rules

ensure_simulator_importable()
from evaluation_benchmarks.hera_scoring import spec  # noqa: E402

METRICS = {"SR": "success", "GCR": "gcr", "PCR": "pcr", "ERS": "ers", "SPE": "spe"}
STATES = ("full", "partial", "fail", "not_applicable", "pending", "unknown", "missing")
USAGE = ("input_tokens", "cached_tokens", "output_tokens", "cost_usd", "wall_s",
         "simulated_s", "turns", "tool_calls")
PROCESS_CLASSES = ("floor_contact", "touching_or_collision", "tilting_or_tipping", "other")


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read(path, issues, lines=False):
    """A broken or absent file is missing evidence, never an empty measurement."""
    try:
        text = path.read_text()
        result = [json.loads(s) for s in text.splitlines() if s.strip()] if lines else json.loads(text)
        if not all(isinstance(r, dict) for r in (result if lines else [result])):
            raise ValueError("expected JSON objects")
        return result
    except (OSError, ValueError) as exc:
        issues.append({"file": str(path), "reason": str(exc)})
        return None


def identity(name):
    case, scene = name.replace("--", "@", 1).split("@", 1)
    return spec.package_case(case.split("_", 1)[0]), scene


def catalog():
    out = {}
    for case in spec.CASE_IDS:
        criteria = {c["id"]: c["text"] for c in spec.criteria(case)}
        for kind, unit in spec.units(case):
            row = dict(unit, kind=kind, case=case, repo_case=spec.repo_case(case))
            row["criterion_text"] = " ".join(criteria[c] for c in unit["source_criteria"])
            if kind == "process":
                row["process_class"] = process_class(row)
            out[unit["id"]] = row
    return out


def process_class(unit):
    # Exclusive classes: floor first, then tilt, then other contacts.
    text = " ".join(str(unit.get(k) or "") for k in
                    ("label", "full_condition", "partial_condition")).lower()
    if re.search(r"\bfloor\b", text):
        return "floor_contact"
    if re.search(r"\b(?:tilt\w*|tip|tips|tipped|tipping|toppl\w*|upright)\b", text):
        return "tilting_or_tipping"
    if re.search(r"\b(?:touch\w*|contact\w*|colli\w*|bump\w*|knock\w*)\b", text):
        return "touching_or_collision"
    return "other"


def measurement(value=None, reason=None, source=None):
    return {"value": value, "reason": reason if value is None else None, "source": source}


def episode(path, planned, units, reference_dir=REFERENCE_DIR):
    case, scene = identity(planned)
    row = {"episode": planned, "case": case, "repo_case": spec.repo_case(case), "layout": scene,
           "path": str(path) if path else None, "issues": [], "units": {}, "metrics": {},
           "usage": {}, "tool_counts": {}, "tool_failures": {}, "action_outcomes": {},
           "events": [], "requests": [], "navigation": [], "incidents": []}
    issues = row["issues"]
    ex = read(path / "exit.json", issues) if path else None
    score = read(path / "score/episode_metrics.jsonl", issues, True) if path else None
    m = score[0] if score and len(score) == 1 else {}
    if score and len(score) != 1:
        issues.append({"file": str(path / "score/episode_metrics.jsonl"),
                       "reason": "expected exactly one episode metric record"})
    if m and (spec.package_case(m.get("case_id", "")), m.get("scene_id")) != (case, scene):
        issues.append({"file": str(path), "reason": "score identity disagrees with planned episode"})
        m = {}
    row["exit"] = ex
    row["run_failed"] = bool(ex and ex.get("exit") not in (None, 0))
    if m.get("validity") == "valid":
        row.update(status="scored", status_reason=None)
    elif not path or (not m and (not ex or row["run_failed"])):
        row.update(status="failed_to_run", status_reason=("episode folder absent" if not path else
                   "no valid score; execution failed or has no exit record"))
    else:
        row.update(status="unscorable", status_reason=("; ".join(m.get("validity_reasons", []))
                   or "official episode metrics absent, malformed, or invalid"))
    row["not_started"] = path is None
    row["official_episode_metrics"] = m or None
    valid = row["status"] == "scored"
    for name, key in METRICS.items():
        if name == "ERS":
            families = m.get("event_families", {})
            rates = []
            unknown = False
            for family in families.values():
                h, missed, u = (family.get(k, 0) for k in ("handled", "missed", "unknown"))
                unknown |= bool(u)
                if h + missed:
                    rates.append(h / (h + missed))
            value = statistics.mean(rates) if rates and not unknown else None
            reason = "unknown event verdicts" if unknown else "no observed event opportunity"
        else:
            value = m.get(key)
            reason = (m.get("spe_unavailable_reason") or "reference or path evidence unavailable") if name == "SPE" else "official metric is null or absent"
        row["metrics"][name] = measurement(value if valid and number(value) else None,
                                                       reason if valid else row["status_reason"], "episode_metrics.jsonl")
    length = m.get("path_length_m")
    ref = m.get("reference_length_m") if m.get("reference_eligible") else None
    if valid and (path / "case_log.jsonl").is_file():
        measured = rules.path_length(path)
        paired = rules.path_length(rules.paired_folder(reference_dir, planned))
        if number(measured) and measured > 0 and number(paired) and paired > 0 and number(m.get("success")):
            length, ref = measured, paired
            row["metrics"]["SPE"] = measurement(m["success"] * ref / max(length, ref),
                                                 source="paired case_log.jsonl")
    if path:
        for filename, key in (("event_opportunities", "events"), ("request_timings", "requests"),
                              ("incidents", "incidents")):
            data = read(path / f"score/{filename}.jsonl", issues, True)
            row[key] = data
        ur = read(path / "score/unit_results.jsonl", issues, True)
        for u in ur or []:
            uid = u.get("unit_id")
            if uid not in units or units[uid]["case"] != case:
                raise ValueError(f"{path}: unexpected unit {uid}")
            if uid in row["units"]:
                raise ValueError(f"{path}: duplicate unit {uid}")
            row["units"][uid] = u
        row["criterion_evidence"] = read(path / "score/criterion_evidence.jsonl", issues, True)
        row["aggregate_metrics"] = read(path / "score/aggregate_metrics.json", issues)
        absent = [uid for uid, u in units.items() if u["case"] == case and uid not in row["units"]]
        if valid and absent:
            issues.append({"file": str(path / "score/unit_results.jsonl"),
                           "reason": "expected units absent: " + ", ".join(absent)})
    # Diagnostics retain the scorer's structured values and explanation, including unavailable fields.
    for uid, u in row["units"].items():
        if any(".navigation." in cid for cid in units[uid]["source_criteria"]):
            row["navigation"].append(dict(u, specification=units[uid]["full_condition"]))
    for request in row["requests"] or []:
        start, issued = request.get("response_start_s"), request.get("issued_s")
        latency = start - issued if number(start) and number(issued) and start >= issued else None
        request["said_to_first_action_s"] = latency
        request["latency_missing_reason"] = None if latency is not None else (request.get("response_start_basis") or "request or first relevant action timestamp missing")
    for event in row["events"] or []:
        trigger = event.get("trigger_time")
        status = event.get("status", "unknown")
        event["occurred"] = True if number(trigger) or status.startswith("observed_") else (
            False if status in ("avoided_validly", "unreached") else None)
        start, available = event.get("first_relevant_action_time"), event.get("first_available_time")
        event["availability_to_first_action_s"] = start - available if number(start) and number(available) and start >= available else None
    load_usage(row, path, m)
    row["navigation_measurements"] = {
        "path_length_m": measurement(length, "path length not logged"),
        "path_length_ratio": measurement(
            length / ref if number(length) and number(ref) and ref > 0 else None,
            m.get("spe_unavailable_reason") or "no eligible positive reference length"),
        "time_s": row["usage"]["simulated_s"],
    }
    return row


def load_usage(row, path, metrics):
    usage = read(path / "usage.json", row["issues"]) if path else None
    usage = usage or {}
    tokens = usage.get("tokens") or {}
    aliases = {
        "input_tokens": ("input_tokens", "input"),
        "cached_tokens": ("cached_tokens", "cached_input_tokens", "cached_input", "cached"),
        "output_tokens": ("output_tokens", "output"),
        "cost_usd": ("cost_usd", "cost"), "wall_s": ("wall_s", "wall_time_s", "wall_time_seconds"),
        "simulated_s": ("simulated_s", "sim_time_s"), "turns": ("turns", "num_turns"),
        "tool_calls": ("tool_calls", "num_tool_calls"),
    }
    for field, names in aliases.items():
        candidates = [obj[n] for obj in (usage, tokens if field.endswith("tokens") else {})
                      for n in names if n in obj]
        value = next((v for v in candidates if number(v) and v >= 0), None)
        row["usage"][field] = measurement(value, "usage.json or numeric field absent", "usage.json")
    if row["usage"]["wall_s"]["value"] is None and number((row["exit"] or {}).get("wall_s")):
        row["usage"]["wall_s"] = measurement(row["exit"]["wall_s"], source="exit.json (whole episode)")
    if number(metrics.get("sim_duration_s")):
        row["usage"]["simulated_s"] = measurement(metrics["sim_duration_s"], source="episode_metrics.jsonl")
    actions = read(path / "actions.jsonl", row["issues"], True) if path else None
    if actions is not None:
        declared = row["usage"]["tool_calls"]["value"]
        if declared is not None and declared != len(actions):
            row["issues"].append({"file": str(path / "actions.jsonl"), "reason": f"{len(actions)} action rows disagree with usage tool_calls={declared}"})
        row["usage"]["tool_calls"] = measurement(len(actions), source="actions.jsonl")
        for action in actions:
            tool = action.get("action") or action.get("tool") or action.get("name") or "unknown_tool"
            result = action.get("result") or {}
            outcome = "success" if result.get("ok") is True else "failure" if result.get("ok") is False else "unknown"
            row["tool_counts"][tool] = row["tool_counts"].get(tool, 0) + 1
            row["action_outcomes"][outcome] = row["action_outcomes"].get(outcome, 0) + 1
            if outcome == "failure":
                reason = result.get("reason") or "unspecified_failure"
                key = f"{tool}:{reason}"
                row["tool_failures"][key] = row["tool_failures"].get(key, 0) + 1


def stats(measurements):
    values = [m["value"] for m in measurements if number(m.get("value"))]
    reasons = Counter(m.get("reason") or "value missing" for m in measurements if not number(m.get("value")))
    return {"mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "total": sum(values) if values else None, "n": len(values),
            "planned": len(measurements), "missing": len(measurements) - len(values),
            "missing_reasons": dict(reasons),
            "unavailable_reason": None if values else ("no records logged" if not measurements else "no measured values; see missing_reasons"),
            "total_complete": len(values) == len(measurements) and bool(values)}


def distribution(observations):
    counts = Counter(observations)
    total = sum(counts.values())
    return {"denominator": total, "counts": {s: counts[s] for s in STATES},
            "shares": {s: counts[s] / total if total else None for s in STATES},
            "unavailable_reason": None if total else "no units in this class on the planned episode grid"}


def unit_state(ep, uid):
    if ep["status"] != "scored":
        return "missing"
    status = ep["units"].get(uid, {}).get("status", "missing")
    if status not in STATES:
        raise ValueError(f"{ep['path']}: unsupported scored-unit status {status!r}")
    return status


def summary(episodes, units):
    coverage = Counter(e["status"] for e in episodes)
    return {"coverage": dict(planned=len(episodes), scored=coverage["scored"],
                             failed_to_run=coverage["failed_to_run"], unscorable=coverage["unscorable"],
                             not_started=sum(e["not_started"] for e in episodes),
                             execution_failed=sum(e["run_failed"] for e in episodes)),
            "metrics": {m: stats([e["metrics"][m] for e in episodes]) for m in METRICS},
            "usage": {u: stats([e["usage"][u] for e in episodes]) for u in USAGE},
            "aspects": {kind: distribution([unit_state(e, uid) for e in episodes
                        for uid, u in units.items() if u["case"] == e["case"] and u["kind"] == kind])
                        for kind in ("goal", "process", "event")},
            "process_classes": {cls: distribution([unit_state(e, uid) for e in episodes
                        for uid, u in units.items() if u["case"] == e["case"] and u.get("process_class") == cls])
                        for cls in PROCESS_CLASSES}}


def load_run(path, grid, units, reference_dir=REFERENCE_DIR):
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"run directory does not exist: {path}")
    planned = {identity(name): name for name in grid}
    found = {}
    is_episode = any((path / f).exists() for f in ("score", "actions.jsonl", "exit.json", "runs.json"))
    dirs = [path] if is_episode else sorted(
        p for p in path.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))
    )
    for folder in dirs:
        # exit/runs/score metadata resolves probe labels that differ from the real episode name.
        candidates = []
        for filename, lines in (("exit.json", False), ("runs.json", True),
                                ("score/episode_metrics.jsonl", True)):
            try:
                if filename == "runs.json":
                    data = json.loads((folder / filename).read_text())
                else:
                    data = read(folder / filename, [], lines)
                for item in (data if isinstance(data, list) else [data]):
                    if not item:
                        continue
                    if item.get("scene_id") and item.get("case_id"):
                        candidates.append((spec.package_case(item["case_id"]), item["scene_id"]))
                    if "@" in item.get("episode", ""):
                        candidates.append(identity(item["episode"]))
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        if not candidates:
            try:
                candidates = [identity(folder.name)]
            except ValueError:
                raise ValueError(f"cannot identify episode directory: {folder}") from None
        try:
            folder_id = identity(folder.name)
            if folder_id in planned:
                candidates.append(folder_id)
        except ValueError:
            pass
        if len(set(candidates)) != 1:
            raise ValueError(f"conflicting episode identities in {folder}: {candidates}")
        key = candidates[0]
        if key not in planned:
            raise ValueError(f"episode outside LOCK.json planned grid: {folder} ({key})")
        if key in found:
            raise ValueError(f"duplicate episode slot {key}: {found[key]} and {folder}; report probe variants separately")
        found[key] = folder
    episodes = [episode(found.get(identity(name)), name, units, reference_dir) for name in grid]
    groups = {"overall": {"all": summary(episodes, units)},
              "tier": {tier: summary([e for e in episodes if e["case"].startswith(prefix)], units)
                       for prefix, tier in spec.TIERS.items()},
              "case": {case: summary([e for e in episodes if e["case"] == case], units) for case in spec.CASE_IDS},
              "layout": {scene: summary([e for e in episodes if e["layout"] == scene], units)
                         for scene in sorted({e["layout"] for e in episodes})}}
    checkpoints = {uid: dict(u, **distribution([unit_state(e, uid) for e in episodes if e["case"] == u["case"]]))
                   for uid, u in units.items() if u["kind"] != "diagnostic"}
    mapping = json.loads(scoring_capabilities_path().read_text())["checkpoints"]
    texts = {c["id"]: c["text"] for case in spec.CASE_IDS for c in spec.criteria(case)}
    capabilities = defaultdict(lambda: defaultdict(list))
    for ep in episodes:
        if ep["status"] != "scored" or not ep.get("criterion_evidence"):
            continue
        results, _ = rules.episode(Path(ep["path"]), rules.paired_folder(reference_dir, ep["episode"]), texts)
        decided = defaultdict(list)
        for criterion, passed in results.items():
            if passed in (0, 1):
                decided[mapping.get(criterion, "unmapped")].append(passed)
        for capability, values in decided.items():
            capabilities[capability][ep["case"]].append(statistics.mean(values))
    scores = {name: {"value": statistics.mean(statistics.mean(v) for v in cases.values()),
                     "scenarios": len(cases)} for name, cases in capabilities.items()}
    return {"path": str(path), "groups": groups, "checkpoints": checkpoints, "episodes": episodes, "capabilities": scores}


def make_tables(runs, units):
    tables = {name: [] for name in ("comparison", "coverage", "usage", "aspects", "checkpoints",
              "process_classes", "process_units", "events", "event_summary", "request_timings",
              "request_latency", "navigation", "navigation_summary", "tools", "tool_failures",
              "failure_reasons", "action_outcomes", "episodes", "missing_evidence", "capabilities")}
    # Wide comparison puts all supplied runs side by side, with a denominator in each cell.
    first = next(iter(runs.values()))
    for scope, groups in first["groups"].items():
        for group in groups:
            for metric in METRICS:
                row = {"scope": scope, "group": group, "metric": metric}
                for name, run in runs.items():
                    s = run["groups"][scope][group]["metrics"][metric]
                    for field in ("mean", "total", "n", "planned", "missing", "missing_reasons"):
                        row[f"{name}:{field}"] = s[field]
                tables["comparison"].append(row)
    for name, run in runs.items():
        for scope, groups in run["groups"].items():
            for group, s in groups.items():
                base = {"run": name, "scope": scope, "group": group}
                tables["coverage"].append(dict(base, **s["coverage"]))
                for field, val in s["usage"].items():
                    tables["usage"].append(dict(base, quantity=field, **val))
                for category in ("aspects", "process_classes"):
                    for kind, d in s[category].items():
                        tables[category].append(dict(base, kind=kind, denominator=d["denominator"],
                            unavailable_reason=d["unavailable_reason"], **d["counts"],
                            **{f"{k}_share": v for k, v in d["shares"].items()}))
        for uid, u in run["checkpoints"].items():
            tables["checkpoints"].append({"run": name, "unit": uid, "case": u["case"], "repo_case": u["repo_case"],
                "kind": u["kind"], "label": u["label"], "checkpoint": u["checkpoint"],
                "mandatory_for_success": u["mandatory_for_success"], "denominator": u["denominator"],
                **u["counts"], **{f"{k}_share": v for k, v in u["shares"].items()}})
        all_eps = run["episodes"]
        tool_total = sum(sum(e["tool_counts"].values()) for e in all_eps)
        failure_total = sum(sum(e["tool_failures"].values()) for e in all_eps)
        for key, table, denom in (("tool_counts", "tools", tool_total), ("tool_failures", "tool_failures", failure_total),
                                   ("action_outcomes", "action_outcomes", tool_total)):
            counts = Counter()
            for e in all_eps:
                counts.update(e[key])
            for label, count in sorted(counts.items()):
                tables[table].append({"run": name, "category": label, "count": count,
                                      "denominator": denom, "share": count / denom if denom else None})
        reasons = Counter()
        for e in all_eps:
            for label, count in e["tool_failures"].items():
                reasons[label.split(":", 1)[1]] += count
        for reason, count in sorted(reasons.items()):
            tables["failure_reasons"].append({"run": name, "reason": reason, "count": count,
                "denominator": failure_total, "share": count / failure_total})
        events = [v for e in all_eps if e["status"] == "scored" for v in e["events"] or []]
        for family in sorted({v["family"] for v in events}):
            ev = [v for v in events if v["family"] == family]
            for status, count in sorted(Counter(v["status"] for v in ev).items()):
                tables["event_summary"].append({"run": name, "family": family, "status": status,
                                               "count": count, "denominator": len(ev), "share": count / len(ev)})
        requests = [r for e in all_eps for r in e["requests"] or []]
        tables["request_latency"].append({"run": name, **stats([
            measurement(r["said_to_first_action_s"], r["latency_missing_reason"]) for r in requests])})
        for quantity in ("path_length_m", "path_length_ratio", "time_s"):
            tables["navigation_summary"].append({"run": name, "quantity": quantity,
                **stats([e["navigation_measurements"][quantity] for e in all_eps])})
        for e in all_eps:
            base = {"run": name, "episode": e["episode"], "episode_status": e["status"]}
            tables["episodes"].append(dict(base, case=e["case"], layout=e["layout"], status=e["status"],
                reason=e["status_reason"], **{k: v["value"] for k, v in e["metrics"].items()},
                **{k: v["value"] for k, v in e["usage"].items()}))
            for key, table in (("events", "events"), ("requests", "request_timings"), ("navigation", "navigation")):
                for v in e[key] or []:
                    tables[table].append(dict(base, **v))
            for issue in e["issues"]:
                tables["missing_evidence"].append(dict(base, **issue))
        for capability, score in runs[name]["capabilities"].items():
            tables["capabilities"].append({"run": name, "capability": capability, **score})
    for uid, u in units.items():
        if u["kind"] == "process":
            tables["process_units"].append({"unit": uid, "class": u["process_class"], "label": u["label"],
                                           "full_condition": u["full_condition"], "criterion_text": u["criterion_text"]})
    return tables


def cell(value):
    if value is None:
        return "missing"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(round(value, 6)) if isinstance(value, float) else str(value)


def write_report(out, result):
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    md = ["# Scored run tables", "", result["methodology"], ""]
    for name, rows in result["tables"].items():
        columns = list(dict.fromkeys(k for row in rows for k in row)) or ["run", "reason"]
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows({k: cell(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)
        md += [f"## {name.replace('_', ' ')}", "", f"CSV: [{name}.csv]({name}.csv)", ""]
        if not rows:
            md += ["Missing: no records logged for this table; see episode coverage and missing evidence.", ""]
            continue
        md += ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
        for row in rows:
            md.append("| " + " | ".join(cell(row.get(k)).replace("|", "\\|").replace("\n", "<br>") for k in columns) + " |")
        md.append("")
    (out / "tables.md").write_text("\n".join(md) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="scored runs, optionally followed by a replay directory")
    parser.add_argument("--reference-dir", type=Path,
                        help="paired replays for SPE and Rule-A (default bundled trajectories)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    # Preserve multi-run comparisons while accepting a trailing replay as a baseline.
    if args.reference_dir is None:
        last = args.runs[-1]
        if len(args.runs) > 1 and any(last.glob("*/replay.json")):
            args.reference_dir = last
        else:
            args.reference_dir = REFERENCE_DIR
    try:
        grid = json.loads((ROOT / "LOCK.json").read_text())["episodes"]
        units = catalog()
        if not args.reference_dir.is_dir():
            raise ValueError(f"missing reference directory: {args.reference_dir}")
        runs, seen = {}, set()
        for path in args.runs:
            resolved = str(path.resolve())
            if resolved in seen:
                raise ValueError(f"run supplied twice: {path}")
            seen.add(resolved)
            name = path.resolve().name
            suffix = 2
            while name in runs:
                name = f"{path.resolve().name} ({suffix})"
                suffix += 1
            runs[name] = load_run(path, grid, units, args.reference_dir)
        result = {"schema": "hera-run-report/v1", "planned_episodes": len(grid), "grid": grid,
                  "reference_dir": str(args.reference_dir), "scored_units": sum(u["kind"] != "diagnostic" for u in units.values()),
                  "diagnostic_units": sum(u["kind"] == "diagnostic" for u in units.values()),
                  "scorer_package_hashes": spec.package_hashes(),
                  "methodology": "Metrics are arithmetic means of measured episode values (ERS is the mean of observed family rates within each episode). Every mean carries n, planned, missing, and missing reasons. Unscored episodes remain missing; they receive no invented zero. Unit shares use all planned unit/episode slots, with pending, unknown and missing separate. Usage totals cover n measured episodes and are complete only when n equals planned. Navigation items are diagnostics. Process text classes are exclusive: floor, tilt/tip/upright, other contact/collision, other, in that precedence. Rule-A capability scores average decided checkpoints per episode, then layouts per scenario, then scenarios.",
                  "runs": runs, "tables": make_tables(runs, units)}
        write_report(args.out, result)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"report: {exc}\n")
    print(f"Wrote numbers.json, tables.md and {len(result['tables'])} CSV tables to {args.out}")


if __name__ == "__main__":
    main()
