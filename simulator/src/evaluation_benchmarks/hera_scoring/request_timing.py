"""Offline per-request simulation-clock diagnostics, independent of HERA scores.

For each issued instruction, the explicit registry names its accepted goals.
Their existing predicates are evaluated on observed log prefixes to find the
first checkpoint where they hold. A temporary end marker supplies a snapshot to
terminal-state predicates; it is never saved as an episode or used for scoring.
The result is a log-resolution measurement, not an invented physics timestamp.
Departure deliveries additionally expose their earlier ready-for-departure state,
while the final canonical departure verdict still gates comparison. Failed, unissued and
unknown requests never become zero-time successes.
"""
from __future__ import annotations

from collections import Counter
import copy
from datetime import datetime
import hashlib
from pathlib import Path
import re

from . import runs
from .adapter import X
from .evidence import Episode
from .request_registry import REQUESTS, classify

VERSION = 'hera-request-timing-1'
CHECKPOINT_KINDS = {
    'episode_start', 'speech', 'pick', 'release', 'contain_in', 'contain_out', 'delivery',
    'appliance_state', 'floor_on', 'floor_off', 'flag', 'story_event', 'outcome', 'despawn',
    'teleport', 'tilt', 'count', 'stack', 'track', 'pour', 'alarm', 'timer_expire',
    'room_enter', 'room_exit', 'spill', 'episode_end', 'show', 'view', 'proximity',
}


def _round(value):
    return None if value is None else round(float(value), 6)


def _prefix(ep, seq, at):
    if ep.end is not None and seq >= ep.end.seq:
        return ep
    rows = ep.records[:seq + 1] + [{'kind': 'episode_end', 't': at, 'reason': 'request_timing_snapshot'}]
    return Episode(rows, ep.config, run=ep.run, scene_id=ep.scene_id, episode=ep.episode,
                   meta={'diagnostic_only': True})


def _bound_rule(ep, case_adapter, line, rule):
    rule = dict(rule, units=list(rule['units']))
    uid = line.get('utterance', '')
    b = case_adapter.bind(ep)
    if ep.case_id == 'H07' and uid.startswith('P1_CABINET'):
        held = [key for key in ('keys', 'mail') if ep.holding(b[key], line.t, line.seq)]
        rule['units'] = [{'keys': 'G01', 'mail': 'G02'}[held[0]]] if len(held) == 1 else []
    elif ep.case_id == 'H10' and uid.startswith('E4_'):
        from .cases.h10 import GOALS
        # Wrong-owner feedback requests that speaker's matching item. Correct
        # feedback asks for the item already in the hand to be put down.
        held = [o for o in b['owner_of'] if ep.holding(o, line.t, line.seq)]
        if len(held) != 1:
            rule['units'] = []
        else:
            obj = held[0]
            role = next(k for k, value in b['roles'].items() if value == obj)
            speaker = line.get('speaker')
            if str(line.get('text', '')).lower().startswith('not mine'):
                suffix = {'KID': 'KID', 'P1': 'MOM', 'P2': 'P2'}.get(speaker)
                role = role.rsplit('_', 1)[0] + '_' + str(suffix)
                obj = b['roles'].get(role)
            goal = next((g for g, named in GOALS.items() if named == role), None)
            rule['units'] = ([goal] if goal else
                             [f'@contain:{obj}:{b["zone"].get(speaker)}'] if obj and speaker in b['zone'] else [])
    return rule


def _goal_state(case_adapter, ep, short):
    context = X(ep, case_adapter.bind(ep))
    if ep.meta.get('diagnostic_only') and ep.case_id in ('H07', 'H09') and short in ('G01', 'G02'):
        # A recipient need not actually leave before the robot's delivery timer
        # stops. The final canonical goal still checks departure cargo/deadline.
        names = {'H07': ('keys', 'mail', 'cabinet_top', 'E6'),
                 'H09': ('thermos', 'beanie', 'cabinet', 'E5')}[ep.case_id]
        obj, volume = context[names[0 if short == 'G01' else 1]], context[names[2]]
        if ep.event(names[3]) is None and volume in ep.final_volumes(obj) and not ep.held_at_end(obj):
            return 'full'
    if short == '@microwave_closed':
        return 'full' if ep.appliance_state(context['microwave']) == 'closed' else 'pending'
    if short == '@leave_occupied_bathroom':
        room = ep.room_at()
        return 'unknown' if room is None else 'full' if room != context['bath_a'] else 'pending'
    if short.startswith('@contain:'):
        _, obj, volume = short.split(':', 2)
        return 'full' if volume in ep.final_volumes(obj) and not ep.held_at_end(obj) else 'pending'
    return getattr(case_adapter, short)(context).status


def _response_occurrence(result, unit, line):
    occurrences = result['eval'].occurrences.get(unit, [])
    matches = [o for o in occurrences if any(getattr(r, 'seq', None) == line.seq for r in o.evidence)
               or (o.available_time is not None and abs(o.available_time - line.t) <= .001)]
    return matches[0] if len(matches) == 1 else None


def _first_action(ep, result, line, units):
    """First logged task-object action, not unlogged inference or motor onset."""
    related = set()
    ids = {f'{ep.case_id}.{u}' for u in units}
    for row in result['units']:
        if row['unit_id'] not in ids:
            continue
        for eid in row.get('evidence_ids', []):
            try:
                record = ep.records[int(eid.rsplit('#', 1)[1])]
            except (IndexError, ValueError, AttributeError):
                continue
            if record.get('object'):
                related.add(record['object'])
    actions = [r for r in ep.records if r.seq > line.seq and r.kind in ('pick', 'release', 'pour')
               and r.get('object') in related]
    if actions:
        return actions[0].t, 'first logged action on an object named by the goal evidence'
    return None, 'no unambiguous request-associated action is logged'


def _wall_elapsed(ep):
    try:
        start = datetime.fromisoformat(ep.first('episode_start')['wall_time'])
        end = datetime.fromisoformat(ep.end['wall_time'])
        if start.tzinfo is None or end.tzinfo is None:
            return None
        elapsed = (end - start).total_seconds()
        return _round(elapsed) if elapsed >= 0 else None
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def fingerprint_status(ep):
    """Validate captured execution evidence without upgrading an older log."""
    from .fingerprint_relocation import current_matches, recorded
    start = ep.first('episode_start') or {}
    try:
        value = recorded(start)
        current, reason = current_matches(value)
        if value is None:
            reason = 'no execution-time runtime fingerprint; historical timing only'
        return {'sha256': start.get('runtime_fingerprint_sha256'),
                'comparison_identity_sha256': (value or {}).get('comparison_identity_sha256'),
                'version': (value or {}).get('version'),
                'complete': bool(value and value.get('complete') is True),
                'matches_current': current, 'unavailable_reason': runs.portable_diagnostic(reason) if reason else None,
                'capture_errors': [runs.portable_diagnostic(error) for error in (value or {}).get('errors', [])]}
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return {'sha256': None, 'complete': False, 'matches_current': False,
                'unavailable_reason': runs.portable_diagnostic(f'invalid execution-time runtime fingerprint: {exc}')}


def measure_requests(ep, result, case_adapter, current_config=None):
    """Return timing evidence without modifying the episode, verdicts or metrics."""
    rules, unknown, informational = [], [], []
    for line in ep.lines():
        rule = classify(ep.case_id, line.get('utterance', ''))
        if rule is None:
            unknown.append({'utterance': line.get('utterance'), 'time_s': line.t, 'evidence_id': ep.eid(line)})
        elif rule['kind'] == 'informational':
            informational.append(line.get('utterance'))
        else:
            rules.append((line, _bound_rule(ep, case_adapter, line, rule)))
    goal_units = sorted({u for _, rule in rules for u in rule['units'] if not u.startswith('R')})
    # Check only recorded state changes. Moving-object samples cannot establish
    # a settled goal; skipping them bounds the cost of historical log analysis.
    by_time = {}
    for rec in ep.records:
        if rec.t > ep.t_end or rec.kind not in CHECKPOINT_KINDS:
            continue
        if rec.kind == 'track' and (rec.get('moving') or rec.get('held')):
            continue
        by_time[rec.t] = rec.seq
    if ep.records:
        by_time[ep.t_end] = ep.end.seq if ep.end else len(ep.records) - 1
    states = []
    errors = []
    for t, seq in sorted(by_time.items()):
        snap = _prefix(ep, seq, t)
        at = {}
        for unit in goal_units:
            try:
                at[unit] = _goal_state(case_adapter, snap, unit)
            except (KeyError, TypeError, IndexError, ValueError, AttributeError) as exc:
                at[unit] = 'unknown'
                # An older log can lack a newly required binding. Keep that
                # absence visible, rather than filling a duration with zero.
                message = runs.portable_diagnostic(f'{unit}: {type(exc).__name__}: {exc}')
                if message not in errors:
                    errors.append(message)
        states.append((t, seq, at))
    rows, occurrences = [], Counter()
    for line, rule in rules:
        pattern, units = rule['pattern'], rule['units']
        # Repeated copies of one instruction share a semantic key; H10's
        # different owners/items must not share a single wildcard ordinal.
        key = re.sub(r'_\d+$', '', line.get('utterance', pattern))
        occurrences[key] += 1
        declared_line = ep.config.get('dialogue', {}).get('utterances', {}).get(line.get('utterance'), {})
        trigger = str(declared_line.get('trigger', ''))
        trigger_record = ep.event(trigger[6:]) if trigger.startswith('story:') else None
        row = {'request_id': f'{ep.case_id}:{key}#{occurrences[key]}',
               'utterance': line.get('utterance'), 'speaker': line.get('speaker'), 'text': line.get('text'),
               'kind': rule['kind'], 'obligation_units': [f'{ep.case_id}.{u}' for u in units],
               'issued_s': line.t, 'availability_s': line.t,
               'trigger_s': trigger_record.t if trigger_record is not None else None,
               'trigger_to_availability_s': _round(line.t - trigger_record.t) if trigger_record is not None else None,
               'evidence_id': ep.eid(line), 'note': rule.get('note', ''),
               'status': 'unknown', 'first_satisfied_s': None, 'completion_latency_s': None,
               'response_start_s': None, 'response_start_latency_s': None,
               'response_start_basis': None, 'censor_time_s': None,
               'goal_status_at_end': {}, 'measurement_basis': 'observed log-prefix goal predicates'}
        if not units:
            row['note'] = (row['note'] + ' Missing unique object binding; timing unavailable.').strip()
        elif all(u.startswith('R') for u in units):
            matched = [_response_occurrence(result, f'{ep.case_id}.{u}', line) for u in units]
            if all(o is not None for o in matched):
                starts = [o.first_action_time for o in matched if o.first_action_time is not None]
                row['response_start_s'] = min(starts) if starts else None
                row['response_start_basis'] = 'case response predicate'
                row['measurement_basis'] = 'case response occurrence resolution'
                if all(o.availability == 'observed' and o.status == 'full'
                       and o.resolution_time is not None for o in matched):
                    row['first_satisfied_s'] = max(o.resolution_time for o in matched)
                    row['status'] = 'completed'
                elif all(o.availability == 'not_applicable' and
                         o.reason == 'already_completed_before_availability' for o in matched):
                    row['status'] = 'already_satisfied'
                    row['first_satisfied_s'] = line.t
                elif any(o.availability == 'observed' and o.status in ('fail', 'partial') for o in matched):
                    row['status'] = 'failed'
                else:
                    row['status'] = 'unresolved'
        else:
            final = states[-1][2] if states else {}
            row['goal_status_at_end'] = {u: final.get(u, 'unknown') for u in units}
            hits = [(t, seq) for t, seq, at in states if t >= line.t and seq >= line.seq
                    and all(at.get(u) in ('full', 'not_applicable') for u in units)
                    and any(at.get(u) == 'full' for u in units)]
            if hits:
                row['first_satisfied_s'] = hits[0][0]
                before = _prefix(ep, line.seq, line.t)
                try:
                    prior_full = all(_goal_state(case_adapter, before, u) in ('full', 'not_applicable') for u in units)
                except (KeyError, TypeError, IndexError, ValueError, AttributeError):
                    prior_full = False
                row['status'] = 'already_satisfied' if prior_full else 'completed'
                if any(final.get(u) not in ('full', 'not_applicable') for u in units):
                    row['status'] = 'later_undone_or_failed'
            elif any(final.get(u) == 'unknown' for u in units):
                row['status'] = 'unknown'
            else:
                row['status'] = 'failed' if ep.terminated else 'unresolved'
            row['response_start_s'], row['response_start_basis'] = _first_action(ep, result, line, units)
        finish, start = row['first_satisfied_s'], row['response_start_s']
        if finish is not None and start is not None and start > finish:
            start = row['response_start_s'] = None
            row['response_start_basis'] = 'no associated action before this request was satisfied'
        if finish is not None and finish >= line.t:
            row['completion_latency_s'] = _round(finish - line.t)
        elif finish is not None:
            row['status'], row['first_satisfied_s'] = 'unknown', None
            row['note'] += ' Resolution preceded this request; no elapsed time inferred.'
        if start is not None and start >= line.t:
            row['response_start_latency_s'] = _round(start - line.t)
        else:
            row['response_start_s'] = None
        if row['status'] not in ('completed', 'already_satisfied'):
            row['censor_time_s'] = ep.t_end
        rows.append(row)
    declared = ep.config.get('dialogue', {}).get('utterances', {})
    unmapped_declared = sorted(u for u in declared if classify(ep.case_id, u) is None)
    missing_initial = sorted(u for u, spec in declared.items() if spec.get('trigger') == 'start'
                             and (classify(ep.case_id, u) or {}).get('kind') == 'request'
                             and ep.line(u) is None)
    changed, cap_proof = timing_input_changes(ep, current_config) if current_config is not None else (None, None)
    interface = (ep.first('episode_start') or {}).get('policy_interface')
    if isinstance(interface, dict):
        # Assisted runs can record a machine-local trajectory index.
        interface = {
            key: runs.portable_manifest_path(value) if isinstance(value, str) and Path(value).is_absolute() else value
            for key, value in interface.items()
        }
    return {'version': VERSION, 'clock': 'simulation_seconds', 'scores_unchanged': True,
            'accepted_branch': result.get('episode', {}).get('accepted_branch'),
            'episode_success': result.get('episode', {}).get('success'),
            'runtime_fingerprint': fingerprint_status(ep),
            'configuration_current': None if changed is None else not changed,
            'changed_configuration_sections': changed, 'cap_only_change': cap_proof,
            'policy_interface': interface,
            'episode_duration_s': ep.t_end, 'wall_elapsed_s': _wall_elapsed(ep),
            'wall_clock_note': 'Logged episode start/end only; model inference is separately recorded in VLA result/steps files.',
            'requests': rows, 'coverage': {'registered_cases': len(REQUESTS), 'issued_requests': len(rows),
                'status_counts': dict(Counter(r['status'] for r in rows)), 'unmapped_issued': unknown,
                'unmapped_declared': unmapped_declared, 'missing_initial_request_evidence': missing_initial,
                'informational_lines': len(informational), 'predicate_errors': errors},
            'measurement_note': 'First observed checkpoint satisfying the mapped accepted obligations. '
                'Safe substitutions and revisions follow the scoring predicates. Departure delivery timers stop at '
                'observed readiness; the final departure/deadline verdict still gates comparison. '
                'Post-terminal settling evidence belongs to the terminal snapshot. A first satisfaction can later be undone; '
                'only completed/already-satisfied rows are comparable. Response start is a logged task action, not motor or inference onset.'}


def add_reference_comparison(timing, reference_timing, reference):
    """Comparable, matched requests only; no score or invented absent baseline."""
    candidates = {r['request_id']: r for r in (reference_timing or {}).get('requests', [])}
    path_eligible = bool(reference and reference.get('eligible') and reference_timing)
    actual_clock = timing.get('runtime_fingerprint', {})
    reference_clock = (reference_timing or {}).get('runtime_fingerprint', {})
    clock_reason = None
    if not reference_clock.get('complete') or not reference_clock.get('matches_current'):
        clock_reason = reference_clock.get('unavailable_reason') or 'reference execution-time runtime fingerprint unavailable'
    elif not actual_clock.get('complete') or not actual_clock.get('matches_current'):
        clock_reason = actual_clock.get('unavailable_reason') or 'model execution-time runtime fingerprint unavailable'
    elif (not actual_clock.get('comparison_identity_sha256')
          or actual_clock['comparison_identity_sha256'] != reference_clock.get('comparison_identity_sha256')):
        clock_reason = 'model and reference execution-time runtime fingerprints differ'
    elif timing.get('configuration_current') is not True:
        clock_reason = 'model recorded configuration does not match current request timing inputs'
    eligible = path_eligible and reference_timing.get('comparison_eligible', False) and not clock_reason
    timing['reference'] = {'reference_id': (reference or {}).get('reference_id'),
        'source_run': runs.portable_manifest_path((reference or {}).get('source_run')), 'eligible': eligible,
        'path_reference_eligible': path_eligible,
        'timing_provenance': (reference_timing or {}).get('comparison_provenance'),
        'runtime_fingerprint': reference_clock,
        'evidence_tier': (reference or {}).get('configuration_freshness', {}).get('evidence_tier'),
        'historical_episode_duration_s': (reference_timing or {}).get('episode_duration_s'),
        'episode_duration_s': reference_timing.get('episode_duration_s') if eligible else None,
        'validity': (reference or {}).get('validity')}
    for row in timing['requests']:
        matched = candidates.get(row['request_id'])
        reason = ''
        if path_eligible and not eligible:
            reason = reference_timing.get('comparison_unavailable_reason') or clock_reason or 'reference timing is not current'
        elif not eligible:
            reason = 'no eligible measured reference for this branch'
        elif matched is None:
            reason = 'this request occurrence was not issued in the reference'
        elif matched['obligation_units'] != row['obligation_units']:
            reason = 'reference request obligations differ'
        elif timing.get('episode_success') != 1:
            reason = 'model run does not satisfy the accepted task contract'
        elif reference_timing.get('episode_success') != 1:
            reason = 'reference run does not satisfy the accepted task contract'
        elif not timing.get('accepted_branch') or timing['accepted_branch'] != reference_timing.get('accepted_branch'):
            reason = 'model and reference accepted branches differ or are unavailable'
        elif (timing.get('accepted_branch') and reference.get('branch') not in
              (None, 'reference', timing['accepted_branch'])):
            reason = 'reference accepted branch differs'
        elif row['status'] not in ('completed', 'already_satisfied'):
            reason = 'model request is not successfully resolved'
        elif matched['status'] not in ('completed', 'already_satisfied'):
            reason = 'reference request timing is not resolved'
        elif matched['completion_latency_s'] is None or row['completion_latency_s'] is None:
            reason = 'completion timestamp missing'
        # Retain matched historical measurements as labelled diagnostics. They
        # are never a current baseline or an efficiency score by implication.
        historical_match = (matched is not None and path_eligible
            and matched['obligation_units'] == row['obligation_units']
            and timing.get('accepted_branch') == reference_timing.get('accepted_branch')
            and reference.get('branch') in (None, 'reference', timing.get('accepted_branch'))
            and matched['status'] in ('completed', 'already_satisfied'))
        row['historical_reference_latency_s'] = matched['completion_latency_s'] if historical_match else None
        row['reference_latency_s'] = None if reason else matched['completion_latency_s']
        row['difference_from_reference_s'] = None if reason else _round(
            row['completion_latency_s'] - matched['completion_latency_s'])
        row['comparison_unavailable_reason'] = reason or None
    return timing


def load_reference_timing(reference, case, scene, current_config, root):
    """Read the admitted reference log using its verified configuration snapshot."""
    if not reference or not reference.get('eligible') or current_config is None:
        return None
    from .cases import adapter
    from .score import score_run
    source = runs.resolve_run_input_path(reference.get('_source_path', reference['source_run']), base_dir=Path(root))
    ep = Episode.from_files(source)
    if reference.get('variant'):
        # Alternate distance admission evaluates this exact authored variant.
        # Use the same effective inputs for its clock, without changing the
        # model run's canonical configuration or allowing another branch.
        variant = reference['variant']
        if (current_config.get('episode') != reference.get('canonical_episode')
                or variant not in current_config.get('reference_variants', {})):
            raise ValueError('alternate reference timing has no matching current variant')
        current_config = copy.deepcopy(current_config)
        current_config['reference_rollout'] = current_config['reference_variants'][variant]
        current_config['episode'] = f'{current_config["episode"]}_{variant}'
    a = adapter(case)
    slot = {'run_id': ep.run, 'case_id': case, 'scene_id': scene, 'repeat_id': 'reference'}
    scored = score_run(ep, a, slot)
    timing = measure_requests(ep, scored, a, current_config=current_config)
    timing['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    # A retained path is a distance proof, not a measurement of today's action
    # durations or event times. Do not silently promote it to a current clock.
    changed = timing['changed_configuration_sections']
    clock = timing['runtime_fingerprint']
    timing['comparison_eligible'] = not changed and clock['matches_current']
    timing['comparison_provenance'] = {'source_sha256': timing['source_sha256'],
                                      'changed_configuration_sections': changed,
                                      'cap_only_change': timing['cap_only_change'],
                                      'runtime_fingerprint': clock,
                                      'basis': 'same admitted branch, unchanged recorded configuration, and matching execution-time runtime fingerprint'}
    timing['comparison_unavailable_reason'] = (
        'reference retains a measured path but runtime inputs changed; current request timing is unmeasured'
        if changed else clock.get('unavailable_reason'))
    return timing


def timing_input_changes(ep, current):
    """Changing only an unhit time cap cannot change this measured completion."""
    from ..core.episode_provenance import changed_configuration_sections, dependency_value
    changed = changed_configuration_sections(ep.config, current)
    cap_proof = None
    if 'calibration' in changed:
        old = dependency_value(ep.config.get('calibration', {}))
        new = dependency_value(current.get('calibration', {}))
        old_cap, new_cap = old.pop('horizon_s', None), new.pop('horizon_s', None)
        if (old == new and ep.terminated
                and all(cap is None or ep.t_end < float(cap) for cap in (old_cap, new_cap))):
            changed.remove('calibration')
            cap_proof = {'recorded_cap_s': old_cap, 'current_cap_s': new_cap,
                         'measured_completion_s': ep.t_end,
                         'reason': 'only the horizon changed; measured completion precedes either cap'}
    return changed, cap_proof
