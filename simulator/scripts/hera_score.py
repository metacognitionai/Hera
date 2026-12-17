#!/usr/bin/env python3
"""HERA scoring command line (pure Python, no simulator).

    # replay the reference rollouts' smoke logs (the scripted reference policy: an evaluator calibration)
    PYTHONPATH=src python -B scripts/hera_score.py replay [--case E07 ...] [--brief]
    # full outputs for the reference replay or for a policy's runs, plus detailed per-run reports
    PYTHONPATH=src python -B scripts/hera_score.py score --reference --out outputs/hera_scoring/reference_replay
    PYTHONPATH=src python -B scripts/hera_score.py score --discover vla_mymodel --repeats 3 --out outputs/hera_scoring/mymodel
    PYTHONPATH=src python -B scripts/hera_score.py score --runs runs.json --label my_model --out outputs/hera_scoring/my_model
    # the detailed failure report of one scored run (Markdown)
    PYTHONPATH=src python -B scripts/hera_score.py report <out dir> --run-id <run id>

``score`` writes the specification's output files (run_manifest.json, criterion_evidence.jsonl,
unit_results.jsonl, event_opportunities.jsonl, episode_metrics.jsonl, aggregate_metrics.json) and
``reports/<run>.md`` / ``.json`` per run plus ``reports/summary.md``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from evaluation_benchmarks.hera_scoring import runs, spec  # noqa: E402
from evaluation_benchmarks.hera_scoring.cases import adapter  # noqa: E402
from evaluation_benchmarks.hera_scoring.evidence import Episode  # noqa: E402
from evaluation_benchmarks.hera_scoring.score import score_run  # noqa: E402


def _cases(args):
    return [spec.package_case(c) for c in args.case] if args.case else list(spec.CASE_IDS)


def cmd_replay(args):
    slots = [s for s in runs.reference_runs() if s['case_id'] in _cases(args)]
    refs = runs.references(slots, runtime_changed=runs.RUNTIME_CHANGED,
                           success=runs.reference_success(_cases(args)))
    for s in slots:
        if not s.get('case_log'):
            print(f'{s["run_id"]}: NO RUN (no passing reference smoke of the stored rollout)')
            continue
        ep = Episode.from_files(*runs.input_paths(s))
        r = score_run(ep, adapter(s['case_id']), s, refs.get((s['case_id'], s['scene_id'])))
        e = r['episode']
        fams = {k: (v['rate'], v['status_counts']) for k, v in e['event_families'].items()}
        print(f'{s["run_id"]}: S={e["success"]} GCR={e["gcr"]} PCR={e["pcr"]} SPE={e["spe"]} '
              f'branch={e["accepted_branch"]} complete={e["accepted_complete"]} ERS={fams}')
        if args.brief:
            continue
        for u in r['units']:
            if u['kind'] != 'diagnostic' and u['status'] not in ('full', 'not_applicable'):
                print(f'    {u["unit_id"]:9s} {u["status"]:8s} {u["reason"][:160]}')
            elif args.diagnostics and u['kind'] == 'diagnostic':
                print(f'    {u["unit_id"]:9s} diag     {json.dumps(u["value"])[:60]}  {u["reason"][:100]}')


def _safe(run_id: str) -> str:
    return ''.join(c if c.isalnum() or c in '-_.@' else '_' for c in run_id)


def _jsonl(path: Path, rows):
    with open(path, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + '\n')


def _error(exc: Exception) -> str:
    """Save the exception type and message without the interpreter's local stack paths."""
    return runs.portable_diagnostic(f'{type(exc).__name__}: {exc}')


def cmd_score(args):
    from evaluation_benchmarks.hera_scoring.cases import scheduling_roles
    from evaluation_benchmarks.hera_scoring.report import grid_report, run_report
    from evaluation_benchmarks.hera_scoring.score import EVALUATOR_VERSION, aggregate
    from evaluation_benchmarks.hera_scoring.request_timing import (
        VERSION as TIMING_VERSION, add_reference_comparison, load_reference_timing, measure_requests)

    if args.reference:
        slots, policy, kind = runs.reference_runs(), 'reference_rollout (scripted reference policy)', 'reference'
        label = args.label or 'reference_replay'
    elif args.discover:
        slots, policy, kind = runs.discover_policy_runs(args.discover, args.repeats), args.policy or args.discover, 'model'
        label = args.label or args.discover
    else:
        slots, policy, kind = runs.policy_runs(args.runs), args.policy or args.label, 'model'
        label = args.label or Path(args.runs).stem
    cases = set(_cases(args))
    slots = [s for s in slots if s['case_id'] in cases]
    # a reference is an SPE denominator only when it is itself a successful accepted branch
    ref_success = runs.reference_success(cases)
    refs = runs.references(slots, runtime_changed=runs.RUNTIME_CHANGED, success=ref_success)
    if args.reference_variants:
        refs = runs.add_branch_references(refs, args.reference_variants)
    out = Path(args.out)
    (out / 'reports').mkdir(parents=True, exist_ok=True)
    results, errors, timing_errors = [], [], []
    frozen_by_run, reference_timing_cache = {}, {}
    for s in slots:
        if not s.get('case_log'):
            continue
        try:
            log, episode = runs.input_paths(s)
            ep = Episode.from_files(log, episode)
            frozen_by_run[s['run_id']] = runs.frozen_configuration(ep.config, ep.meta.get('config_source', 'unavailable'))
            r = score_run(ep, adapter(s['case_id']), s, refs.get((s['case_id'], s['scene_id'])))
        except Exception as exc:
            errors.append({'run_id': s['run_id'], 'error': _error(exc)})
            continue
        try:
            reference = refs.get((s['case_id'], s['scene_id']), {})
            if reference.get('branches'):
                reference = reference['branches'].get(r['episode']['accepted_branch'], {})
            if reference.get('reference_id') != r['episode'].get('reference_id'):
                reference = {}
            else:
                reference = dict(reference, eligible=r['episode']['reference_eligible'])
            # A snapshot suffices for scoring. Comparing clocks requires the current episode too.
            current = json.loads(episode.read_text()) if episode and episode.is_file() else None
            timing = measure_requests(ep, r, adapter(s['case_id']), current_config=current)
            ref_key = (reference.get('reference_id'), bool(reference.get('eligible')), episode)
            if ref_key not in reference_timing_cache:
                try:
                    reference_timing_cache[ref_key] = load_reference_timing(
                        reference, s['case_id'], s['scene_id'], current, ROOT)
                except Exception as exc:
                    timing_errors.append({'run_id': s['run_id'], 'scope': 'reference_timing',
                                          'error': _error(exc)})
                    reference_timing_cache[ref_key] = None
            r['request_timing'] = add_reference_comparison(timing, reference_timing_cache[ref_key], reference)
        except Exception as exc:
            # Timing is diagnostic. Its absence must be visible and cannot
            # change the established five scoring metrics or hide a scored run.
            timing_errors.append({'run_id': s['run_id'], 'error': _error(exc)})
            r['request_timing'] = {'version': TIMING_VERSION, 'requests': [],
                                   'coverage': {'error': timing_errors[-1]['error']}}
        results.append(r)
        rep = run_report(r, ep, label=policy)
        name = _safe(s['run_id'])
        (out / 'reports' / f'{name}.md').write_text(rep['markdown'])
        (out / 'reports' / f'{name}.json').write_text(json.dumps(rep['json'], indent=1, default=str))
    agg = aggregate(results, slots, scheduling=scheduling_roles())
    agg['label'], agg['kind'], agg['evaluator_errors'] = label, kind, errors
    man = runs.manifest(slots, refs, policy=policy, label=label, evaluator_version=EVALUATOR_VERSION,
                        frozen_by_run=frozen_by_run,
                        notes=[f'kind: {kind}', f'report-only request timing: {TIMING_VERSION}']
                        + ([f'evaluator errors: {len(errors)}'] if errors else []))
    (out / 'run_manifest.json').write_text(json.dumps(man, indent=1, default=str))
    _jsonl(out / 'criterion_evidence.jsonl', [c for r in results for c in r['criteria']])
    _jsonl(out / 'unit_results.jsonl', [u for r in results for u in r['units']])
    _jsonl(out / 'event_opportunities.jsonl', [o for r in results for o in r['opportunities']])
    _jsonl(out / 'episode_metrics.jsonl', [r['episode'] for r in results])
    _jsonl(out / 'incidents.jsonl', [i for r in results for i in r['incidents']])
    _jsonl(out / 'request_timings.jsonl', [
        {k: r['episode'][k] for k in ('run_id', 'case_id', 'scene_id', 'repeat_id')} | timing
        for r in results for timing in r['request_timing']['requests']])
    (out / 'request_timing_coverage.json').write_text(json.dumps({
        'version': TIMING_VERSION, 'scores_unchanged': True, 'errors': timing_errors,
        'runs': [{'run_id': r['episode']['run_id'], **r['request_timing']} for r in results]}, indent=1, default=str))
    (out / 'aggregate_metrics.json').write_text(json.dumps(agg, indent=1, default=str))
    (out / 'reports' / 'summary.md').write_text(grid_report(results, agg, label=label, kind=kind))
    a = agg
    print(f'[score] {label}: {len(results)}/{len(slots)} runs scored, {len(errors)} evaluator errors -> {out}')
    print(f'        HERA-SR {a["hera_sr"]["all"]["value"]}  GCR {a["gcr"]["all"]["value"]}  '
          f'PCR {a["pcr"]["all"]["value"]}  SPE {a["spe"]["all"]["value"]}  '
          f'ERS {(a.get("ers") or {}).get("all", {}).get("value")}')
    for e in errors[:10]:
        print(f'  ERROR {e["run_id"]}: {e["error"].strip().splitlines()[-1]}')
    for e in timing_errors[:10]:
        print(f'  TIMING UNAVAILABLE {e["run_id"]}: {e["error"].strip().splitlines()[-1]}')
    return 1 if errors else 0


def cmd_report(args):
    out = Path(args.out)
    name = _safe(args.run_id)
    p = out / 'reports' / f'{name}.md'
    if not p.exists():
        cands = sorted(x.name for x in (out / 'reports').glob('*.md') if args.run_id in x.name)
        if len(cands) == 1:
            p = out / 'reports' / cands[0]
        else:
            print(f'no report for {args.run_id}; candidates: {cands[:20]}')
            return 1
    print(p.read_text())
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('replay', help='score the reference smoke logs and print summaries')
    p.add_argument('--case', nargs='*', default=[])
    p.add_argument('--brief', action='store_true')
    p.add_argument('--diagnostics', action='store_true')
    p.set_defaults(fn=cmd_replay)
    p = sub.add_parser('score', help='score a grid and write the output files and per-run reports')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--reference', action='store_true', help='the reference rollouts (evaluator calibration)')
    g.add_argument('--runs', help='a run-list JSON of policy runs')
    g.add_argument('--discover', metavar='RUN_PREFIX', help='policy runs named <prefix>* (HeraEnvConfig.run_name)')
    p.add_argument('--repeats', type=int, default=1, help='repeats per instantiation in the declared grid (--discover)')
    p.add_argument('--label', default='')
    p.add_argument('--policy', default='')
    p.add_argument('--case', nargs='*', default=[])
    p.add_argument('--out', required=True)
    p.add_argument('--reference-variants', help='JSON run list of measured alternate reference branches')
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser('report', help='print the detailed report of one scored run')
    p.add_argument('out')
    p.add_argument('--run-id', required=True)
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
