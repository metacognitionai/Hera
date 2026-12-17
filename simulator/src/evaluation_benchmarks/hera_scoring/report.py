"""Detailed evaluation reports: where exactly a policy failed (per run) and what failed across a grid.

`run_report(result, ep)` turns one scored run (`score.score_run`) and its evidence into a Markdown page and a
JSON record:

* the result line (HERA-SR, GCR, PCR, ERS per family, SPE) with the accepted branch, completion gate and
  termination;
* **Where it failed**: every gate that is not full - goals, mandatory process rules, mandatory event responses
  and the completion gate - in the order the failures happened on the simulation clock, each with the
  requirement (the mapping's full condition), the observed facts (the case-log records behind the verdict) and
  the incident ids; missed event opportunities with trigger / availability / response times;
* unknown evidence that blocks a verdict (never counted as pass or fail);
* the full unit and opportunity tables, partial categories and diagnostics;
* a timeline of the run's key records (speech to the robot, story events, picks and releases with their resting
  support, deliveries, appliance states, floor contacts, the end).

`grid_report(results, aggregate)` summarises a scored grid: metric tables by case and scene, the most frequent
failing units with their requirement, unknown units and missing slots.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from . import spec
from .evidence import Episode, Rec

TIMELINE_KINDS = ('speech', 'story_event', 'pick', 'release', 'slip', 'delivery', 'appliance_state', 'floor_on',
                  'floor_off', 'timer_start', 'timer_expire', 'despawn', 'teleport', 'tilt', 'outcome', 'episode_end',
                  'room_enter', 'room_exit', 'contain_in', 'contain_out', 'pour', 'fx', 'alarm', 'flag', 'stack',
                  'spill', 'show')


def _fmt(v: Any) -> str:
    if v is None:
        return 'n/a'
    if isinstance(v, float):
        return f'{v:.3f}'.rstrip('0').rstrip('.') if v != int(v) else f'{int(v)}'
    return str(v)


def describe(ep: Episode, rec: Mapping[str, Any]) -> str:
    """One readable line for a case-log record."""
    k = rec.get('kind')
    t = f't={float(rec.get("t", 0.0)):.2f}s'
    if k == 'speech':
        who = rec.get('speaker')
        if rec.get('direction') == 'from_robot':
            return f'{t} robot says "{rec.get("text", "")}"'
        return f'{t} {who} says "{rec.get("text", "")}" ({rec.get("utterance")})'
    if k == 'story_event':
        return f'{t} story event {rec.get("event")}' + (f' - {rec["description"]}' if rec.get('description') else '')
    if k == 'pick':
        return f'{t} robot picks {rec.get("object")}' + (f' in {rec["room"]}' if rec.get('room') else '')
    if k == 'release':
        rest = sorted(ep.rest_after(rec)) if isinstance(rec, Rec) else []
        return f'{t} robot releases {rec.get("object")}' + (f' -> rests in {rest}' if rest else ' -> no known support')
    if k == 'slip':
        return f'{t} {rec.get("object")} slips from the gripper'
    if k == 'delivery':
        ok = 'accepted' if rec.get('ok') else 'not accepted'
        return f'{t} delivery {rec.get("delivery")}: {rec.get("object")} {ok}' + \
            (f' on {rec.get("rest_surface") or rec.get("surface")}' if rec.get('rest_surface') or rec.get('surface') else '')
    if k == 'appliance_state':
        return f'{t} {rec.get("appliance")} -> {rec.get("state")}'
    if k in ('floor_on', 'floor_off'):
        return f'{t} {rec.get("object")} {"touches" if k == "floor_on" else "leaves"} the floor'
    if k == 'contain_in':
        return f'{t} {rec.get("object")} enters {rec.get("volume")}'
    if k == 'contain_out':
        return f'{t} {rec.get("object")} leaves {rec.get("volume")} ({rec.get("reason")})'
    if k == 'timer_start':
        return f'{t} timer {rec.get("timer")} starts ({rec.get("duration_s")} s)'
    if k == 'timer_expire':
        return f'{t} timer {rec.get("timer")} expires'
    if k == 'despawn':
        return f'{t} {rec.get("object")} despawned'
    if k == 'teleport':
        return f'{t} {rec.get("target")} moved' + (' out of sight' if rec.get('hidden') else '')
    if k == 'tilt':
        return f'{t} {rec.get("object")} {rec.get("state")} ({_fmt(rec.get("tilt_deg"))} deg)'
    if k == 'outcome':
        return f'{t} outcome {rec.get("key")} = {rec.get("value")}'
    if k == 'room_enter':
        return f'{t} {rec.get("who")} enters {rec.get("room")}'
    if k == 'room_exit':
        return f'{t} {rec.get("who")} leaves {rec.get("room")}'
    if k == 'episode_end':
        return f'{t} episode ends: {rec.get("reason")}'
    return f'{t} {k} ' + json.dumps({kk: v for kk, v in rec.items() if kk not in (
        't', 'step', 'kind', 'case', 'layout', 'run', 'run_index', 'wall_time', 'sim_time', 'seq')}, default=str)[:160]


def _records(ep: Episode, ids: Iterable[str]) -> List[Rec]:
    out = []
    for i in ids or ():
        if isinstance(i, str) and '#' in i:
            try:
                seq = int(i.rsplit('#', 1)[1])
            except ValueError:
                continue
            if 0 <= seq < len(ep.records):
                out.append(ep.records[seq])
    return out


def _mapping_unit(case_id: str, uid: str) -> Dict[str, Any]:
    return spec.unit_index(case_id).get(uid, (None, {}))[1]


def failures(result: Mapping[str, Any], ep: Episode) -> List[Dict[str, Any]]:
    """Every gate of the run that is not full (unknowns excluded), ordered by when it failed."""
    e = result['episode']
    case_id = e['case_id']
    out = []
    for u in result['units']:
        gated = u['kind'] in ('goal', 'process') or (u['kind'] == 'event' and u['mandatory_for_success'])
        if not gated or u['status'] not in ('fail', 'partial', 'pending'):
            continue
        mu = _mapping_unit(case_id, u['unit_id'])
        recs = _records(ep, u['evidence_ids'])
        t = u['checkpoint_time']
        if t is None and u['kind'] == 'event':
            t = ep.t_end            # an unresolved response is established at its resolution checkpoint (the end)
        elif t is None and recs:
            t = min(r.t for r in recs)
        out.append({'unit_id': u['unit_id'], 'kind': u['kind'], 'label': u['label'], 'status': u['status'],
                    'partial_category': u.get('partial_category'), 'time': t, 'reason': u['reason'],
                    'required': mu.get('full_condition'), 'partial_rule': mu.get('partial_condition'),
                    'checkpoint': mu.get('checkpoint'), 'incidents': u['incident_ids'],
                    'observed': [describe(ep, r) for r in recs]})
    # non-mandatory event responses that missed still explain ERS, after the gates
    for o in result['opportunities']:
        if o['status'] != 'observed_missed':
            continue
        units = [uu for uu in result['units'] if uu['unit_id'] in o['response_unit_ids']]
        if any(uu['mandatory_for_success'] for uu in units):
            continue
        out.append({'unit_id': ','.join(o['response_unit_ids']), 'kind': 'event (not a success gate)',
                    'label': o['family'], 'status': 'missed', 'partial_category': o.get('partial_category'),
                    'time': o.get('first_available_time') or o.get('trigger_time'),
                    'reason': o.get('exemption_or_censoring_reason') or '', 'required': None, 'partial_rule': None,
                    'checkpoint': None, 'incidents': [], 'observed': [describe(ep, r) for r in _records(ep, o['evidence_ids'])]})
    if e['accepted_complete'] is False and not out:
        out.append({'unit_id': 'completion', 'kind': 'completion gate', 'label': 'accepted completion',
                    'status': 'fail', 'partial_category': None, 'time': ep.t_end, 'reason': e['completion_reason'],
                    'required': spec.mapping(case_id)['completion']['full_condition'], 'partial_rule': None,
                    'checkpoint': 'episode end', 'incidents': [], 'observed': []})
    out.sort(key=lambda f: (f['time'] is None, f['time'] if f['time'] is not None else 0.0))
    for failure in out:
        ids = set(failure['unit_id'].split(','))
        failure['criterion_ids'] = [c['criterion_id'] for c in result['criteria']
                                    if ids.intersection(c['canonical_unit_ids'])]
    return out


def timeline(ep: Episode, limit: Optional[int] = 400) -> List[str]:
    lines = [describe(ep, r) for r in ep.records if r['kind'] in TIMELINE_KINDS]
    return lines if limit is None or len(lines) <= limit else lines[:limit // 2] + ['...'] + lines[-limit // 2:]


def run_report(result: Mapping[str, Any], ep: Episode, label: str = '') -> Dict[str, Any]:
    """{'markdown': str, 'json': dict} for one scored run (module docstring)."""
    e = result['episode']
    case_id = e['case_id']
    fails = failures(result, ep)
    unknowns = [u for u in result['units'] if u['status'] == 'unknown']
    fams = e['event_families']
    ers_txt = ', '.join(f'{f.split(".", 1)[1]}={_fmt(v["rate"])} {dict(v["status_counts"])}' for f, v in fams.items()) or 'N/A (event-free case)'
    md = [f'# HERA run report: {case_id} @ {e["scene_id"]} ({e["repeat_id"]})', '',
          f'- Run: `{e["run_id"]}` (episode `{e["episode"]}`, repository case {e["repo_case_id"]})',
          f'- Policy: {label or "unlabelled"} · protocol {e["protocol_version"]} · validity **{e["validity"]}**'
          + (f' ({"; ".join(e["validity_reasons"])})' if e['validity_reasons'] else ''),
          f'- Termination: {e["termination_cause"]} at t={_fmt(e["sim_duration_s"])} s; accepted branch '
          f'`{e["accepted_branch"]}`; completion gate **{_fmt(e["accepted_complete"])}** ({e["completion_reason"]})', '',
          '| HERA-SR | GCR | PCR | SPE | path (m) | reference (m) |', '|---|---|---|---|---|---|',
          f'| {_fmt(e["success"])} | {_fmt(e["gcr"])}' + (f' (bounds {e["gcr_bounds"]})' if e['gcr'] is None and e['gcr_bounds'] else '')
          + f' | {_fmt(e["pcr"])} | {_fmt(e["spe"])}' + (f' ({e["spe_unavailable_reason"]})' if e['spe'] is None and e['spe_unavailable_reason'] else '')
          + f' | {_fmt(e["path_length_m"])} | {_fmt(e["reference_length_m"])} |', '',
          f'ERS by family: {ers_txt}', '']
    md.append('## Where it failed')
    md.append('')
    if not fails:
        md.append('No failure: every applicable goal, process rule and mandatory response is full'
                  + (' and the completion gate holds.' if e['accepted_complete'] else '.'))
    for i, f in enumerate(fails, 1):
        cat = f' ({f["partial_category"]})' if f.get('partial_category') else ''
        md.append(f'{i}. **{f["unit_id"]}** [{f["kind"]}] {f["label"]}: **{f["status"]}**{cat} at t={_fmt(f["time"])} s')
        md.append(f'   - Why: {f["reason"]}')
        if f['criterion_ids']:
            md.append(f'   - Source evaluation points: {", ".join(f["criterion_ids"])}')
        if f['required']:
            md.append(f'   - Required: {f["required"]}')
        if f['partial_rule'] and f['status'] == 'partial':
            md.append(f'   - Partial rule: {f["partial_rule"]}')
        if f['checkpoint']:
            md.append(f'   - Checkpoint: {f["checkpoint"]}')
        if f['incidents']:
            md.append(f'   - Incidents: {", ".join(f["incidents"])}')
        for o in f['observed'][:8]:
            md.append(f'   - Observed: {o}')
    md.append('')
    if unknowns:
        md.append('## Unknown evidence (no verdict either way)')
        md.append('')
        for u in unknowns:
            md.append(f'- **{u["unit_id"]}** {u["label"]}: {u["reason"]}')
        md.append('')
    md.append('## Units')
    md.append('')
    md.append('| Unit | Kind | Status | t | Reason |')
    md.append('|---|---|---|---|---|')
    for u in result['units']:
        if u['kind'] == 'diagnostic':
            continue
        st = u['status'] + (f' ({u["partial_category"]})' if u.get('partial_category') else '')
        md.append(f'| {u["unit_id"]} {u["label"]} | {u["kind"]}{" *" if u["mandatory_for_success"] and u["kind"] == "event" else ""} '
                  f'| {st} | {_fmt(u["checkpoint_time"])} | {u["reason"].replace("|", "/")[:220]} |')
    md.append('')
    if result['opportunities']:
        md.append('## Event opportunities')
        md.append('')
        md.append('| Opportunity | Status | trigger t | available t | first action t | resolved t | Note |')
        md.append('|---|---|---|---|---|---|---|')
        for o in result['opportunities']:
            md.append(f'| {o["opportunity_id"]} | {o["status"]} | {_fmt(o["trigger_time"])} | {_fmt(o["first_available_time"])} '
                      f'| {_fmt(o["first_relevant_action_time"])} | {_fmt(o["resolution_time"])} '
                      f'| {(o["exemption_or_censoring_reason"] or "").replace("|", "/")[:160]} |')
        md.append('')
    diags = [u for u in result['units'] if u['kind'] == 'diagnostic' and u.get('diagnostic_category') not in ('retired', 'not_applicable')]
    if diags:
        md.append('## Diagnostics (reporting only)')
        md.append('')
        for u in diags:
            md.append(f'- {u["unit_id"]} {u["label"]}: {json.dumps(u["value"], default=str)[:120]} - {u["reason"][:160]}')
        md.append('')
    timing = result.get('request_timing')
    if timing:
        md += ['## Request timing (reporting only)', '',
               'Simulation seconds from the logged request to its accepted goal satisfaction. Scores are unchanged.',
               'Response start is the first attributable logged task action; it is not model inference or motor onset.', '',
               '| Request | Status | Available | Response start | First satisfied | Elapsed | Historical reference | Current reference | Difference |',
               '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in timing['requests']:
            md.append(f'| {row["request_id"]} | {row["status"]} | {_fmt(row["availability_s"])} '
                      f'| {_fmt(row["response_start_s"])} | {_fmt(row["first_satisfied_s"])} '
                      f'| {_fmt(row["completion_latency_s"])} | {_fmt(row.get("historical_reference_latency_s"))} '
                      f'| {_fmt(row.get("reference_latency_s"))} '
                      f'| {_fmt(row.get("difference_from_reference_s"))} |')
        md += ['', f'Coverage: `{json.dumps(timing["coverage"], default=str)}`.',
               f'Wall-clock episode duration: {_fmt(timing.get("wall_elapsed_s"))} s. '
               'Inference and environment-step timings are separate in the VLA result/steps files.',
               timing.get('measurement_note', ''), '']
        unavailable = sorted({r.get('comparison_unavailable_reason') for r in timing['requests']
                              if r.get('comparison_unavailable_reason')})
        if unavailable:
            md += ['Current timing comparison unavailable: ' + '; '.join(unavailable) + '.', '']
    md.append('## Timeline')
    md.append('')
    md.extend(f'- {line}' for line in timeline(ep))
    md.append('')
    record = {'run_id': e['run_id'], 'case_id': case_id, 'scene_id': e['scene_id'], 'repeat_id': e['repeat_id'],
              'policy': label, 'metrics': {k: e[k] for k in ('success', 'gcr', 'gcr_bounds', 'pcr', 'spe')},
              'event_families': fams, 'accepted_branch': e['accepted_branch'],
              'accepted_complete': e['accepted_complete'], 'termination': e['termination_cause'],
              'validity': e['validity'], 'failures': fails,
              'unknown': [{'unit_id': u['unit_id'], 'reason': u['reason']} for u in unknowns],
              'request_timing': timing,
              'timeline': timeline(ep, limit=None)}
    return {'markdown': '\n'.join(md), 'json': record}


def grid_report(results: Sequence[Mapping[str, Any]], aggregate: Mapping[str, Any], label: str = '',
                kind: str = 'model') -> str:
    """A Markdown summary of a scored grid (module docstring). `kind` labels the runs: ``model``, ``reference``
    (the scripted reference rollouts, an evaluator calibration) or ``synthetic``."""
    banner = {'model': 'Model results.', 'reference': 'REFERENCE REPLAY: the scripted reference rollouts scored as a '
                                                       'calibration of the evaluator. Not model performance.',
              'synthetic': 'SYNTHETIC fixtures. Not model performance.'}[kind]
    a = aggregate
    md = [f'# HERA scoring summary: {label}', '', f'**{banner}**', '',
          f'- Protocol {a["protocol_version"]}, evaluator {a["evaluator_version"]}; grid {a["grid"]["expected_slots"]} '
          f'slots, scored {a["grid"]["scored_slots"]}, missing {len(a["grid"]["missing_slots"])}, invalid '
          f'{len(a["grid"]["invalid_slots"])}; status **{"final" if a["final"] else "provisional"}**', '']

    def cell(x):
        return 'n/a' if x is None else (f'{x["value"]:.3f}' if x.get('value') is not None else
                                        f'[{x["lower"]:.3f}, {x["upper"]:.3f}]' if x.get('lower') is not None else 'n/a')
    md += ['| Metric | All | Easy | Medium | Hard |', '|---|---|---|---|---|']
    for name, key in (('HERA-SR', 'hera_sr'), ('GCR', 'gcr'), ('PCR', 'pcr'), ('SPE', 'spe')):
        r = a[key]
        md.append(f'| {name} | {cell(r["all"])} | {cell(r.get("easy"))} | {cell(r.get("medium"))} | {cell(r.get("hard"))} |')
    ers = a.get('ers') or {}
    if ers:
        def ecell(x):
            return 'n/a' if not x else ('n/a' if x['value'] is None else f'{x["value"]:.3f}') + f' ({x["measured_cases"]}/{x["cases"]} cases)'
        md.append(f'| ERS | {ecell(ers.get("all"))} | {ecell(ers.get("easy"))} | {ecell(ers.get("medium"))} | {ecell(ers.get("hard"))} |')
        cov = ers.get('coverage', {})
        md += ['', f'ERS coverage: {cov.get("observed_families")} of {cov.get("declared_families")} declared families '
                   f'observed; runs with an observed opportunity {cov.get("runs_with_observed_opportunity")}; status '
                   f'counts {cov.get("status_counts")}.']
    md += ['', '## By case', '', '| Case | HERA-SR | GCR | PCR | SPE | ERS | scenes (S) |', '|---|---|---|---|---|---|---|']
    for c, v in a['cases'].items():
        scenes = ', '.join(f'{s}:{_fmt(x["success"])}' for s, x in v['scenes'].items())
        md.append(f'| {c} | {_fmt(v["success"])} | {_fmt(v["gcr"])} | {_fmt(v["pcr"])} | {_fmt(v["spe"])} | {_fmt(v["ers"])} | {scenes} |')
    # most frequent failing gates
    fails = Counter()
    for r in results:
        for u in r['units']:
            gated = u['kind'] in ('goal', 'process') or (u['kind'] == 'event' and u['mandatory_for_success'])
            if gated and u['status'] in ('fail', 'partial'):
                fails[(u['unit_id'], u['label'])] += 1
    if fails:
        md += ['', '## Most frequent failing gates', '', '| Unit | Runs | Requirement |', '|---|---|---|']
        for (uid, lab), n in fails.most_common(40):
            req = _mapping_unit(uid.split('.')[0], uid).get('full_condition', '')
            md.append(f'| {uid} {lab} | {n} | {req[:200]} |')
    if a.get('unknown_units'):
        md += ['', '## Units with unknown evidence', '']
        md += [f'- {x["unit_id"]}: {x["runs"]} run(s)' for x in a['unknown_units']]
    if a['grid']['missing_slots'] or a['grid']['invalid_slots']:
        md += ['', '## Missing / invalid slots', '']
        md += [f'- missing {s["case_id"]}@{s["scene_id"]}#{s["repeat_id"]}' for s in a['grid']['missing_slots']]
        md += [f'- invalid {s["case_id"]}@{s["scene_id"]}#{s["repeat_id"]}: {s["reasons"]}' for s in a['grid']['invalid_slots']]
    return '\n'.join(md) + '\n'
