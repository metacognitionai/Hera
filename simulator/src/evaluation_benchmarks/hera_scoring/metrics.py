"""Compute HERA-SR, GCR, PCR, ERS (conditional, with opportunity coverage) and SPE
per episode and on the fixed run grid.

The conformance tests check `conjunction`, `episode_metrics`, `fixed_grid_macro` and `event_case_rates`
against ``tests/hera_scoring/fixtures/metric_reference.py`` using 19 synthetic fixtures. The other functions
prepare the case adapter's verdicts and keep the counts used in reports.
"""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

KNOWN_NONFULL = {'partial', 'fail', 'pending'}
STATUSES = KNOWN_NONFULL | {'full', 'unknown', 'not_applicable'}


# ---------------------------------------------------------------------------------------- reference formulas
def _active(statuses):
    if any(s not in STATUSES for s in statuses):
        raise ValueError('Unsupported unit status')
    return [s for s in statuses if s != 'not_applicable']


def conjunction(statuses, empty=1.0):
    states = _active(statuses)
    if not states:
        return empty
    if any(s in KNOWN_NONFULL for s in states):
        return 0.0
    if 'unknown' in states:
        return None
    return 1.0


def episode_metrics(record):
    """Applicability must already be known; unknown applicability is adapter-invalid."""
    goals = _active(record['goals'])
    process = _active(record['process'])
    events = _active(record['mandatory_events'])
    complete = record['accepted_complete']
    if complete is not None and not isinstance(complete, bool):
        raise ValueError('accepted_complete must be bool or null')
    if complete is True and not goals:
        raise ValueError('A complete branch cannot contain zero applicable goals')
    full = goals.count('full')
    unknown = goals.count('unknown')
    n = len(goals)
    gcr = full / n if n and not unknown else None
    bounds = [full / n, (full + unknown) / n] if n else None
    completion_status = 'unknown' if complete is None else ('full' if complete else 'fail')
    success = conjunction([completion_status] + goals + process + events)
    pcr = conjunction(process, empty=None)
    spe = None
    if record.get('reference_eligible', False):
        reference = record.get('reference_length')
        length = record.get('path_length')
        if reference is not None and (not isfinite(reference) or reference <= 0):
            raise ValueError('Reference length must be positive and finite')
        if length is not None and (not isfinite(length) or length < 0):
            raise ValueError('Path length must be nonnegative and finite')
        if reference is not None:
            if success == 0:
                spe = 0.0
            elif success == 1 and length is not None:
                spe = reference / max(length, reference)
    return {'success': success, 'gcr': gcr, 'gcr_bounds': bounds,
            'applicable_goal_count': n, 'full_goal_count': full,
            'pcr': pcr, 'spe': spe}


def fixed_grid_macro(rows, key='value'):
    """Rows must include EVERY scheduled slot on one declared eligible grid.

    Unknown slots stay null. Return exact hierarchical lower/upper bounds rather
    than dropping rows. This function does not know which rows an adapter omitted;
    compare row identities with run_manifest.json before calling it.
    """
    groups = defaultdict(lambda: defaultdict(list))
    slots = set()
    for row in rows:
        identity = (row['case_id'], row['scene_id'], row['repeat_id'])
        if identity in slots:
            raise ValueError('Duplicate scheduled slot')
        slots.add(identity)
        value = row[key]
        if value is not None and (not isfinite(value) or not 0 <= value <= 1):
            raise ValueError('Expected [0,1] score or null')
        groups[row['case_id']][row['scene_id']].append(value)
    if not groups:
        return {'value': None, 'lower': None, 'upper': None, 'cases': 0, 'slots': 0, 'known_slots': 0}
    case_bounds = []
    for scenes in groups.values():
        scene_bounds = []
        for values in scenes.values():
            scene_bounds.append((sum(v or 0 for v in values)/len(values),
                                 sum(1 if v is None else v for v in values)/len(values)))
        case_bounds.append(tuple(sum(b[j] for b in scene_bounds)/len(scene_bounds) for j in (0,1)))
    lower, upper = (sum(b[j] for b in case_bounds)/len(case_bounds) for j in (0,1))
    known = sum(row[key] is not None for row in rows)
    return {'value': lower if known == len(rows) else None, 'lower': lower,
            'upper': upper, 'cases': len(groups), 'slots': len(rows), 'known_slots': known}


def event_case_rates(rows):
    """Each row is one scheduled run-family on the declared opportunity registry.

    Fields: case_id, scene_id, repeat_id, family, handled, missed, unknown.
    Other opportunity status counts are retained by the caller for coverage.
    No observed instances gives null; unknown instances prevent a finalized rate.
    """
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seen = set()
    for row in rows:
        slot = (row['case_id'], row['scene_id'], row['repeat_id'], row['family'])
        if slot in seen:
            raise ValueError('Duplicate run-family slot')
        seen.add(slot)
        h, m, u = (row[k] for k in ('handled', 'missed', 'unknown'))
        if any(not isinstance(v,int) or isinstance(v,bool) or v < 0 for v in (h,m,u)):
            raise ValueError('Opportunity counts must be nonnegative integers')
        value = None if u or h+m == 0 else h/(h+m)
        grouped[row['case_id']][row['family']][row['scene_id']].append((value, bool(u), h+m))
    case_results = {}
    for case, families in grouped.items():
        family_values = []
        unresolved_case = False
        for scenes in families.values():
            scene_values = []
            unresolved_family = False
            for runs in scenes.values():
                unresolved_family |= any(u for _,u,_ in runs)
                observed = [v for v,_,n in runs if n and v is not None]
                if observed:
                    scene_values.append(sum(observed)/len(observed))
            unresolved_case |= unresolved_family
            if scene_values and not unresolved_family:
                family_values.append(sum(scene_values)/len(scene_values))
        case_results[case] = None if unresolved_case or not family_values else sum(family_values)/len(family_values)
    return case_results


# ---------------------------------------------------------------------------------------- beyond the reference
def mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def macro(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, Any]:
    """`fixed_grid_macro` over all rows plus the E / M / H tiers (separate statistics, not a headline)."""
    out = {'all': fixed_grid_macro(rows, key)}
    for t, name in (('E', 'easy'), ('M', 'medium'), ('H', 'hard')):
        sub = [r for r in rows if r['case_id'].startswith(t)]
        out[name] = fixed_grid_macro(sub, key) if sub else None
    return out


def ers_aggregate(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute ERS on the fixed grid by averaging run-family rates within scene, scene-family rates
    within case (`event_case_rates`), observed family rates within case, then case rates over cases with measured
    opportunities; E / M / H the same way. Rows: one per scheduled run x declared family, with ``handled``,
    ``missed``, ``unknown`` and the other status counts."""
    cases = event_case_rates([{k: r[k] for k in ('case_id', 'scene_id', 'repeat_id', 'family', 'handled',
                                                   'missed', 'unknown')} for r in rows])

    def over(case_ids):
        vals = [cases[c] for c in case_ids if cases.get(c) is not None]
        unresolved = [c for c in case_ids if cases.get(c) is None and any(
            r['unknown'] for r in rows if r['case_id'] == c)]
        return {'value': None if unresolved else mean(vals), 'provisional_known_data': mean(vals),
                'measured_cases': len(vals), 'cases': len(set(case_ids)), 'unresolved_cases': sorted(unresolved)}

    all_cases = sorted({r['case_id'] for r in rows})
    out = {'by_case': cases, 'all': over(all_cases)}
    for t, name in (('E', 'easy'), ('M', 'medium'), ('H', 'hard')):
        sub = [c for c in all_cases if c.startswith(t)]
        out[name] = over(sub) if sub else None
    # coverage: declared families, families observed at least once, slots with an observed opportunity, statuses
    declared = sorted({(r['case_id'], r['family']) for r in rows})
    observed = sorted({(r['case_id'], r['family']) for r in rows if r['handled'] + r['missed'] > 0})
    status_counts: Dict[str, int] = defaultdict(int)
    for r in rows:
        for s, n in (r.get('status_counts') or {}).items():
            status_counts[s] += n
    slots_obs = sorted({(r['case_id'], r['scene_id'], r['repeat_id']) for r in rows if r['handled'] + r['missed'] > 0})
    out['coverage'] = {'declared_families': len(declared), 'observed_families': len(observed),
                       'runs_with_observed_opportunity': len(slots_obs),
                       'scenes_with_observed_opportunity': len({(c, s) for c, s, _ in slots_obs}),
                       'status_counts': dict(status_counts)}
    return out
