#!/usr/bin/env python3
"""The paper's metrics for one agent run, aggregated as Sec. 3 defines them, as JSON on stdout.

    python3 -m hera_eval.scoring.paper_metrics RUN_DIR [REFERENCE_DIR]

SR, GCR, PCR, ERS and SPE per episode come from the official scorer's output (score/), SPE from the
logged base path against the reference replay's. Aggregation: mean over the layouts of a scenario,
then mean over scenarios; ERS first per event family, families weighted equally within a scenario.
Capability scores: per episode, the share of the capability's decided checkpoints that passed
(hera_eval/scoring/checkpoints.py), aggregated the same way. Nothing is rescored here.
"""
import json
from collections import defaultdict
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
    mean = lambda v: sum(v) / len(v) if v else None


    def hierarchical(per_episode):
        """{scenario: [values of its layouts, None where undefined]} -> mean over scenarios of the layout mean."""
        scen = [mean([x for x in v if x is not None]) for v in per_episode.values()]
        scen = [x for x in scen if x is not None]
        return [mean(scen), len(scen)]


    sr, gcr, pcr, spe = (defaultdict(list) for _ in range(4))
    families = defaultdict(lambda: defaultdict(list))            # scenario -> family -> [rate per layout]
    caps = defaultdict(lambda: defaultdict(list))                # capability -> scenario -> [share per layout]
    parts = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # capability -> aspect -> scenario -> [share]
    notes, solved, n = [], 0, 0
    for folder in sorted(p for p in run.iterdir() if (p / 'score/episode_metrics.jsonl').exists()):
        paired = C.paired_folder(reference, folder.name)
        m = C.rows(folder / 'score/episode_metrics.jsonl')[0]
        scenario = folder.name.split('_')[0]
        n += 1
        s = int(bool(m.get('accepted_complete'))); solved += s
        sr[scenario].append(s)
        g, p = m.get('gcr'), m.get('pcr')
        if g is None or p is None:                               # a run without an end: from its units
            units = [u for u in C.rows(folder / 'score/unit_results.jsonl') if u.get('applicability') == 'applicable']
            goal = [u for u in units if u.get('kind') == 'goal']; proc = [u for u in units if u.get('kind') == 'process']
            g = mean([float(u.get('status') == 'full') for u in goal]) if goal else None
            p = float(all(u.get('status') == 'full' for u in proc)) if proc else None
            notes.append(f'{folder.name}: no episode end in the log; GCR and PCR taken from its units')
        gcr[scenario].append(g); pcr[scenario].append(p)
        for name, f in (m.get('event_families') or {}).items():
            seen = f.get('handled', 0) + f.get('missed', 0)
            families[scenario][name].append(f.get('handled', 0) / seen if seen else None)
        length, ref = C.path_length(folder), C.path_length(paired)
        spe[scenario].append(s * ref / max(length, ref) if length and ref else None)
        results, _ = C.episode(folder, paired, text)
        tally, split = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        for criterion, r in results.items():
            if r in (0, 1):
                name = capability.get(criterion, 'unmapped')
                for cell in (tally[name], split[(name, criterion.split('.')[1])]):
                    cell[0] += r; cell[1] += 1
        for c, (a, b) in tally.items():
            caps[c][scenario].append(a / b)
        for (c, aspect), (a, b) in split.items():
            parts[c][aspect][scenario].append(a / b)
    ers_scen = {}
    for scenario, fam in families.items():
        per_family = [mean([x for x in v if x is not None]) for v in fam.values()]
        per_family = [x for x in per_family if x is not None]
        if per_family:
            ers_scen[scenario] = mean(per_family)
    print(json.dumps({'run': run.name, 'episodes': n, 'solved': solved,
                      'SR': hierarchical(sr), 'GCR': hierarchical(gcr), 'PCR': hierarchical(pcr),
                      'ERS': [mean(list(ers_scen.values())), len(ers_scen)], 'SPE': hierarchical(spe),
                      'capability': {c: hierarchical(v) for c, v in caps.items()},
                      'capability_aspect': {c: {a: hierarchical(v) for a, v in by.items()} for c, by in parts.items()}, 'notes': notes}))


if __name__ == '__main__':
    main()
