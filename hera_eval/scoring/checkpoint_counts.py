#!/usr/bin/env python3
"""Summary values of one agent run for the paper's figures, as JSON on stdout.

    python3 -m hera_eval.scoring.checkpoint_counts RUN_DIR [REFERENCE_DIR]

Counts only (episodes, checkpoints passed / applicable by aspect, capability, tier and case; usage
totals). Checkpoints are decided by hera_eval/scoring/checkpoints.py; nothing is rescored here.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

if not __package__:
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "paths.py"), run_name="__main__")

from hera_eval.paths import ensure_simulator_importable, scoring_capabilities_path

ensure_simulator_importable()
from evaluation_benchmarks.hera_scoring import spec  # noqa: E402

from hera_eval.scoring import checkpoints as C  # noqa: E402


def main(argv=None):
    args = C.parse_run(argv, description=__doc__.splitlines()[0])
    run, reference = args.run, args.reference
    cases = [p.stem for p in sorted(spec.CASES_DIR.glob('*.json'))]
    text = {c['id']: c['text'] for case in cases for c in spec.criteria(case)}
    capability = json.loads(scoring_capabilities_path().read_text())['checkpoints']
    pair = lambda: [0, 0]
    tier, aspect, cap, cap_aspect = defaultdict(pair), defaultdict(pair), defaultdict(pair), defaultdict(lambda: defaultdict(pair))
    tier_aspect = defaultdict(lambda: defaultdict(pair))
    by_case = defaultdict(lambda: {'solved': [], 'aspect': defaultdict(pair)})
    usage, spl, status, n = Counter(), [], Counter(), 0
    meta = {}  # Empty runs and reference replays have no agent usage.json.
    for folder in sorted(p for p in run.iterdir() if (p / 'score/criterion_evidence.jsonl').exists()):
        paired = C.paired_folder(reference, folder.name)
        results, metrics = C.episode(folder, paired, text)
        n += 1
        case = folder.name.split('_')[0]; t = case[0]
        ok = int(bool(metrics.get('accepted_complete')))
        tier[t][0] += ok; tier[t][1] += 1
        by_case[case]['solved'].append(ok)
        length, ref = C.path_length(folder), C.path_length(paired)
        if length and ref:
            spl.append(ok * ref / max(length, ref))
        for criterion, r in results.items():
            if r in ('unscorable', 'path') or r is None:
                continue
            a = criterion.split('.')[1]; c = capability.get(criterion, 'unmapped')
            for cell in (aspect[a], cap[c], cap_aspect[c][a], tier_aspect[t][a], by_case[case]['aspect'][a]):
                cell[0] += r; cell[1] += 1
        try:
            u = json.loads((folder / 'usage.json').read_text())
            status[u.get('status')] += 1
            for k in ('input_tokens', 'cached_input_tokens', 'output_tokens', 'wall_s', 'tool_calls', 'sim_time', 'cost_usd', 'harness_image_reads', 'harness_schema_reads'):
                usage[k] += u.get(k) or 0
            meta = {k: u.get(k) for k in ('model', 'effort', 'harness', 'harness_version', 'delivery')}
        except OSError:
            status['no usage'] += 1
    print(json.dumps({'run': run.name, 'episodes': n, 'solved': sum(v[0] for v in tier.values()), 'meta': meta, 'status': status,
                      'tier': tier, 'aspect': aspect, 'capability': cap, 'capability_aspect': cap_aspect, 'tier_aspect': tier_aspect,
                      'case': by_case, 'usage': usage, 'spl': [round(sum(spl) / len(spl), 4), len(spl)] if spl else None}))


if __name__ == '__main__':
    main()
