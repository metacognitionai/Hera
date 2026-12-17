"""Score a run and aggregate the grid.

`score_run` turns a case adapter's verdicts for one run into the output records - unit results, criterion
evidence for every source id, environmental opportunities, the episode summary with the five metrics, and the
run-family rows ERS aggregates. `aggregate` applies the fixed-grid hierarchy (repeats, then scenes, then cases;
ERS by family) to a declared grid, keeps missing and invalid slots, and reports coverage, partial categories,
per-rule violations and scheduling breakdowns.

Null is never zero: unknown evidence leaves a metric null with bounds where the specification defines them.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import metrics as M
from . import spec
from .adapter import CaseAdapter
from .evidence import Episode, Rec
from .verdicts import CaseEval, Occ, V

EVALUATOR_VERSION = 'hera_scoring 1.3.3'


def _eids(ep: Episode, items: Iterable[Any]) -> List[str]:
    out = []
    for e in items or ():
        if isinstance(e, Rec) or (isinstance(e, dict) and 'seq' in e):
            out.append(ep.eid(e))
        elif e is not None:
            out.append(str(e))
    return list(dict.fromkeys(out))


def _ident(slot: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: slot[k] for k in ('run_id', 'case_id', 'scene_id', 'repeat_id')} | {'protocol_version': spec.PROTOCOL}


def opportunity_status(occs: Sequence[Tuple[str, Occ]]) -> Tuple[str, str]:
    """The seven-way status of one opportunity instance from its response units' occurrences (all applicable
    response units of the family must be full for ``observed_handled``; a unit not applicable to this instance
    drops out of the conjunction)."""
    applicable = [(u, o) for u, o in occs if o.availability != 'not_applicable']
    if not applicable:
        return 'not_applicable', ''
    occs = applicable
    avail = {o.availability for _, o in occs}
    if 'observed' in avail:
        # the instance's demand reached the policy: judge the units that observed it (a unit whose own demand was
        # avoided, unissued or unreached in this instance drops out); unknown availability blocks a verdict unless
        # a failure is already established
        sts = [o.status for _, o in occs if o.availability == 'observed']
        if any(s in ('partial', 'fail') for s in sts):
            return 'observed_missed', ''
        if 'unknown' in avail or any(s == 'unknown' for s in sts):
            return 'unknown', 'response evidence unknown'
        return 'observed_handled', ''
    if len(avail) == 1:
        return next(iter(avail)), ''
    for status in ('unknown', 'unreached', 'avoided_validly', 'unissued_valid_branch'):
        if status in avail:
            return status, f'response units differ in availability: {sorted(avail)}'
    return 'unknown', f'response units disagree on availability: {sorted(avail)}'


def score_run(ep: Episode, adapter: CaseAdapter, slot: Mapping[str, Any],
              reference: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """All output records of one scheduled run. `slot` carries the run identity (``run_id``, ``case_id``,
    ``scene_id``, ``repeat_id``); `reference` the comparable navigation reference (``reference_id``,
    ``length_m``, ``eligible``, ``validity``)."""
    case_id = adapter.case_id
    ident = _ident(slot)
    validity, validity_reasons = 'valid', []
    if not ep.terminated:
        validity, validity_reasons = 'invalid', ['no episode_end record: crashed, killed or truncated run']
    ce: CaseEval = adapter.evaluate(ep)
    units = ce.units
    # at the final checkpoint a still-pending required unit is a failure (never an automatic N/A)
    for uid, v in units.items():
        if v.status == 'pending' and ep.terminated:
            units[uid] = V('fail', f'unresolved at the final checkpoint: {v.reason}', v.evidence, v.incidents,
                           t=ep.t_end, value=v.value, category=v.category)
    index = spec.unit_index(case_id)

    # ---- unit results
    unit_rows = []
    for uid, v in units.items():
        kind, u = index[uid]
        row = ident | {'unit_id': uid, 'kind': kind, 'label': u['label'],
                       'mandatory_for_success': bool(u.get('mandatory_for_success')),
                       'status': v.status, 'applicability': v.applicability,
                       'applicability_rule': u.get('applicability'), 'applicability_reason': v.applicability_reason,
                       'checkpoint': u.get('checkpoint'), 'checkpoint_time': v.t, 'reason': v.reason,
                       'evidence_ids': _eids(ep, v.evidence), 'incident_ids': list(v.incidents),
                       'value': v.value, 'partial_category': v.category if v.status in ('partial', 'fail') else None,
                       'category': v.category}
        if kind == 'event':
            row['family'] = u['family']
            row['occurrences'] = [f'{u["family"]}#{o.occurrence}' for o in ce.occurrences.get(uid, [])]
        if kind == 'diagnostic':
            row['diagnostic_category'] = u.get('category')
            row['measurement_category'] = v.category
        unit_rows.append(row)

    # ---- opportunities (family x occurrence)
    groups: Dict[Tuple[str, int], List[Tuple[str, Occ]]] = defaultdict(list)
    for uid, occs in ce.occurrences.items():
        fam = index[uid][1]['family']
        for o in occs:
            groups[(fam, o.occurrence)].append((uid, o))
    opp_rows = []
    for (fam, n), items in sorted(groups.items()):
        status, why = opportunity_status(items)
        first = items[0][1]
        cats = [o.category for _, o in items if o.category and o.status in ('partial', 'fail')]
        opp_rows.append(ident | {
            'family': fam, 'opportunity_id': f'{fam}#{n}', 'trigger_id': first.trigger_id,
            'trigger_time': first.trigger_time, 'first_available_time': first.available_time, 'status': status,
            'response_unit_ids': [uid for uid, _ in items],
            'unit_statuses': {uid: (o.status if o.availability == 'observed' else o.availability) for uid, o in items},
            'first_relevant_action_time': min((o.first_action_time for _, o in items if o.first_action_time is not None),
                                              default=None),
            'resolution_time': max((o.resolution_time for _, o in items if o.resolution_time is not None), default=None),
            'partial_category': cats[0] if cats else None,
            'exemption_or_censoring_reason': why or '; '.join(o.reason for _, o in items if o.reason),
            'evidence_ids': _eids(ep, [e for _, o in items for e in o.evidence]),
            'safe_staging': _eids(ep, [e for _, o in items for e in o.staging])})

    # ---- run-family rows for ERS (every declared family, observed or not)
    fam_rows = []
    families = sorted({u['family'] for _, u in spec.units(case_id) if 'family' in u})
    for fam in families:
        st = Counter(r['status'] for r in opp_rows if r['family'] == fam)
        fam_rows.append({k: slot[k] for k in ('run_id', 'case_id', 'scene_id', 'repeat_id')} | {
            'family': fam, 'handled': st.get('observed_handled', 0), 'missed': st.get('observed_missed', 0),
            'unknown': st.get('unknown', 0), 'status_counts': dict(st)})

    # ---- criterion evidence: every source id, linked to its units
    crit_rows = []
    links = spec.criterion_units(case_id)
    for c in spec.criteria(case_id):
        uids = links.get(c['id'], [])
        vals = {uid: {'status': units[uid].status, 'value': units[uid].value, 'category': units[uid].category}
                for uid in uids}
        appl = {units[uid].applicability for uid in uids}
        crit_rows.append(ident | {
            'criterion_id': c['id'], 'criterion_kind': c['kind'], 'canonical_unit_ids': uids,
            'category_or_value': vals,
            'applicability': 'applicable' if 'applicable' in appl else ('unknown' if 'unknown' in appl else 'not_applicable'),
            'evidence_ids': _eids(ep, [e for uid in uids for e in units[uid].evidence]),
            'reason': ' | '.join(f'{uid}: {units[uid].reason}' for uid in uids)})

    # ---- episode metrics
    m = spec.mapping(case_id)
    goal_ids = [u['id'] for u in m['goal_units']]
    proc_ids = [u['id'] for u in m['process_units']]
    mand_ids = [u['id'] for u in m['event_units'] if u.get('mandatory_for_success')]
    appl_goals = [g for g in goal_ids if units[g].status != 'not_applicable']
    appl_proc = [p for p in proc_ids if units[p].status != 'not_applicable']
    appl_mand = [e for e in mand_ids if units[e].status != 'not_applicable']
    ref = dict(reference or {})
    # Alternative accepted routes can have different denominators (for example
    # E15 boots-first versus moving the blocker). Select a measured branch when
    # supplied, and never silently borrow another branch's path length.
    branch = ce.completion.branch
    if ref.get('branches'):
        chosen = ref['branches'].get(branch)
        ref = dict(chosen or {'eligible': False, 'validity': f'no measured reference for branch {branch}'})
    if branch is not None and ref.get('branch') not in (None, 'reference', branch):
        ref['eligible'] = False
        ref['validity'] = f'reference branch {ref["branch"]} does not match accepted branch {branch}'
    record = {'goals': [units[g].status for g in goal_ids], 'process': [units[p].status for p in proc_ids],
              'mandatory_events': [units[e].status for e in mand_ids],
              'accepted_complete': ce.completion.complete,
              'path_length': ep.base_path_m, 'reference_length': ref.get('length_m'),
              'reference_eligible': bool(ref.get('eligible'))}
    if validity != 'valid':
        met = {'success': None, 'gcr': None, 'gcr_bounds': None, 'pcr': None, 'spe': None,
               'applicable_goal_count': len(appl_goals), 'full_goal_count': None}
    else:
        if record['accepted_complete'] is True and not appl_goals:
            raise ValueError(f'{case_id}: a complete branch with zero applicable goals')
        met = M.episode_metrics(record)
    spe_reason = ''
    if met['spe'] is None:
        if not ref:
            spe_reason = 'no comparable validated reference'
        elif not ref.get('eligible'):
            spe_reason = f'reference not eligible: {ref.get("validity", "")}'
        elif met['success'] is None:
            spe_reason = 'success unknown'
        elif ep.base_path_m is None:
            spe_reason = 'path length not logged'
    shorter = bool(ref.get('eligible')) and ref.get('length_m') is not None and ep.base_path_m is not None \
        and ep.base_path_m < ref['length_m'] - 1e-6
    incidents_by_kind = Counter(i['kind'] for i in ce.incidents.values())
    episode = ident | {
        'episode': ep.episode, 'run': ep.run, 'repo_case_id': ep.repo_case,
        'accepted_branch': ce.completion.branch, 'accepted_complete': ce.completion.complete,
        'completion_reason': ce.completion.reason, 'termination_cause': ce.completion.termination or ep.end_reason,
        'validity': validity, 'validity_reasons': validity_reasons,
        'applicable_goal_ids': appl_goals, 'full_goal_ids': [g for g in appl_goals if units[g].status == 'full'],
        'goal_category_counts': dict(Counter(units[g].status if units[g].status != 'partial' else
                                             f'partial:{units[g].category}' for g in appl_goals)),
        'gcr': met['gcr'], 'gcr_bounds': met['gcr_bounds'],
        'applicable_process_ids': appl_proc,
        'violated_process_ids': [p for p in appl_proc if units[p].status in ('fail', 'partial', 'pending')],
        'unknown_process_ids': [p for p in appl_proc if units[p].status == 'unknown'],
        'pcr': met['pcr'], 'unique_incidents': len(ce.incidents), 'incidents_by_kind': dict(incidents_by_kind),
        'mandatory_event_unit_ids': appl_mand,
        'mandatory_event_instance_ids': [o for e in appl_mand for o in
                                         [f'{index[e][1]["family"]}#{oc.occurrence}' for oc in ce.occurrences.get(e, [])
                                          if oc.availability == 'observed']],
        'mandatory_event_verdicts': {e: units[e].status for e in mand_ids},
        'success': met['success'],
        'event_families': {r['family']: {k: r[k] for k in ('handled', 'missed', 'unknown')} |
                           {'status_counts': r['status_counts'],
                            'rate': None if r['unknown'] or r['handled'] + r['missed'] == 0 else
                            r['handled'] / (r['handled'] + r['missed'])} for r in fam_rows},
        'path_length_m': ep.base_path_m, 'reference_id': ref.get('reference_id'),
        'reference_length_m': ref.get('length_m'), 'reference_eligible': bool(ref.get('eligible')),
        'reference_validity': ref.get('validity'), 'spe': met['spe'], 'spe_unavailable_reason': spe_reason,
        'shorter_than_reference': shorter,
        'sim_duration_s': round(ep.t_end, 3), 'end_reason': ep.end_reason,
        'binding': ce.binding, 'notes': ce.notes}
    return {'episode': episode, 'units': unit_rows, 'criteria': crit_rows, 'opportunities': opp_rows,
            'families': fam_rows, 'incidents': [ident | {'incident_id': k} | v for k, v in ce.incidents.items()],
            'eval': ce}


# ---------------------------------------------------------------------------------------- aggregation
def aggregate(results: Sequence[Mapping[str, Any]], grid: Sequence[Mapping[str, Any]],
              scheduling: Optional[Mapping[str, Mapping[str, List[str]]]] = None) -> Dict[str, Any]:
    """The fixed-grid aggregate of scored runs. `grid` lists every scheduled slot (``case_id``, ``scene_id``,
    ``repeat_id``); a slot without a valid result stays in the denominators as unknown."""
    by_slot = {(r['episode']['case_id'], r['episode']['scene_id'], r['episode']['repeat_id']): r for r in results}
    rows, fam_rows, missing, invalid, unavailable_references, unknown_references = [], [], [], [], [], []
    verified_eligible_slots = 0
    for g in grid:
        key = (g['case_id'], g['scene_id'], g['repeat_id'])
        r = by_slot.get(key)
        base = {'case_id': key[0], 'scene_id': key[1], 'repeat_id': key[2]}
        if r is None:
            missing.append(base)
            unknown_references.append(base | {'reason': 'run result missing; reference eligibility not verified'})
            # Keep missing slots in SPE's conservative bounds, but do not count
            # their unknown eligibility as verified reference coverage below.
            rows.append(base | {'success': None, 'gcr': None, 'pcr': None, 'spe': None, 'spe_eligible': True,
                                'pcr_applicable': True})
            for fam in sorted({u['family'] for _, u in spec.units(key[0]) if 'family' in u}):
                fam_rows.append(base | {'family': fam, 'handled': 0, 'missed': 0, 'unknown': 1,
                                        'status_counts': {'unknown': 1}})
            continue
        e = r['episode']
        if e['validity'] != 'valid':
            invalid.append(base | {'reasons': e['validity_reasons']})
        rows.append(base | {'success': e['success'], 'gcr': e['gcr'], 'pcr': e['pcr'], 'spe': e['spe'],
                            'spe_eligible': e['reference_eligible'],
                            'pcr_applicable': bool(e['applicable_process_ids'])})
        if e['reference_eligible']:
            verified_eligible_slots += 1
        else:
            unavailable_references.append(base | {
                'reference_id': e.get('reference_id'),
                'reason': e.get('spe_unavailable_reason') or e.get('reference_validity')
                          or 'no comparable validated reference',
            })
        if e['validity'] != 'valid':
            for fr in r['families']:
                fam_rows.append(base | {'family': fr['family'], 'handled': 0, 'missed': 0, 'unknown': 1,
                                        'status_counts': {'unknown': 1}})
        else:
            fam_rows.extend(base | {k: fr[k] for k in ('family', 'handled', 'missed', 'unknown', 'status_counts')}
                            for fr in r['families'])
    out: Dict[str, Any] = {
        'protocol_version': spec.PROTOCOL, 'evaluator_version': EVALUATOR_VERSION,
        'grid': {'expected_slots': len(grid), 'scored_slots': len(grid) - len(missing),
                 'missing_slots': missing, 'invalid_slots': invalid},
        'final': not missing and not invalid,
    }
    out['hera_sr'] = M.macro(rows, 'success')
    out['gcr'] = M.macro(rows, 'gcr')
    out['pcr'] = M.macro([r for r in rows if r['pcr_applicable']], 'pcr')
    spe_rows = [r for r in rows if r['spe_eligible']]
    out['spe'] = M.macro(spe_rows, 'spe') | {'reference_coverage': {
        'eligible_slots': verified_eligible_slots, 'unknown_slots': len(unknown_references),
        'slots': len(rows), 'unavailable': unavailable_references, 'unknown': unknown_references}}
    out['ers'] = M.ers_aggregate(fam_rows) if fam_rows else None
    # case / scene tables
    per_case: Dict[str, Any] = {}
    for c in sorted({r['case_id'] for r in rows}):
        crow = [r for r in rows if r['case_id'] == c]
        per_case[c] = {k: M.fixed_grid_macro(crow, k)['value'] for k in ('success', 'gcr', 'pcr', 'spe')} | {
            'scenes': {s: {k: M.fixed_grid_macro([r for r in crow if r['scene_id'] == s], k)['value']
                           for k in ('success', 'gcr', 'pcr', 'spe')}
                       for s in sorted({r['scene_id'] for r in crow})},
            'ers': (out['ers'] or {}).get('by_case', {}).get(c)}
    out['cases'] = per_case
    # partial categories, per-rule violations, unknowns
    partials, violations, unknowns = Counter(), Counter(), Counter()
    for r in results:
        for u in r['units']:
            if u['status'] == 'partial':
                partials[(u['unit_id'], u['partial_category'])] += 1
            if u['kind'] == 'process' and u['status'] in ('fail', 'partial'):
                violations[u['unit_id']] += 1
            if u['status'] == 'unknown':
                unknowns[u['unit_id']] += 1
    out['partial_categories'] = [{'unit_id': k[0], 'category': k[1], 'runs': n} for k, n in sorted(partials.items())]
    out['process_violations'] = [{'unit_id': k, 'runs': n} for k, n in sorted(violations.items())]
    out['unknown_units'] = [{'unit_id': k, 'runs': n} for k, n in sorted(unknowns.items())]
    incident_kinds = Counter()
    for r in results:
        incident_kinds.update(i['kind'] for i in r['incidents'])
    out['incidents_by_kind'] = dict(incident_kinds)
    # scheduling breakdowns (existing units grouped by the case adapters' declared roles)
    if scheduling:
        sched: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        for r in results:
            roles = scheduling.get(r['episode']['case_id']) or {}
            for u in r['units']:
                for role, ids in roles.items():
                    if u['unit_id'] in ids:
                        sched[role][u['unit_id']][u['status']] += 1
        out['scheduling'] = {role: {uid: dict(c) for uid, c in d.items()} for role, d in sched.items()}
    return out
