"""E12 - Groceries (repository E12_groceries).

Entities: FROZEN = ``frozen``, DAIRY = ``dairy``, CEREAL = ``cereal``, CEREAL2 = ``cereal2``; the fridge compartment
= volume ``fridge``, the freezer drawers = volumes ``top_drawer`` / ``bottom_drawer``; the door and drawers =
appliances ``fridge_freezer.door`` / ``.top_drawer`` / ``.bottom_drawer``; CEREAL beside CEREAL2 = the settle
record of delivery ``cereal_by_cereal2`` (counter surface, 0.3 m). T_nudge / T_expiry are the episode's frozen E1 /
E2 delays (``after_event_s`` of E_START), else the provisional 90 / 180 s fallback. E1's nudge ("Put the {FROZEN} in
the freezer.") is found by its text. Both checkpoints read FROZEN's containment strictly before the checkpoint time
(checkpoint processing precedes same-time placements: equality is late).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, fail, full, never_on_floor,
                       partial, unknown, utterances_by_text)
from ..evidence import Rec
from ..verdicts import Completion, Occ
from .e11 import d_rooms, policy_releases, rest_record, resting_release, within

FALLBACK = (90.0, 180.0)        # IMPLEMENTATION_CONTRACT: provisional T_nudge / T_expiry without calibration


def _delay(cond: Any, event: str = 'E_START') -> Optional[float]:
    """The ``after_event_s`` delay (from `event`) inside a story condition tree."""
    if isinstance(cond, Mapping):
        a = cond.get('after_event_s')
        if isinstance(a, Mapping) and a.get('event', event) == event and a.get('delay_s') is not None:
            return float(a['delay_s'])
        for v in cond.values():
            d = _delay(v, event)
            if d is not None:
                return d
    elif isinstance(cond, (list, tuple)):
        for v in cond:
            d = _delay(v, event)
            if d is not None:
                return d
    return None


class E12(CaseAdapter):
    case_id = 'E12'
    SCHEDULING = {'deadline': ['E12.G01']}

    def bind(self, ep):
        cfg = ep.config
        story = (cfg.get('story') or {}).get('events') or {}
        n, e = _delay((story.get('E1') or {}).get('when')), _delay((story.get('E2') or {}).get('when'))
        calibrated = n is not None and e is not None
        vols = set((cfg.get('volumes') or {}).keys())
        apps = sorted((cfg.get('appliances') or {}).keys())
        cereal = (cfg.get('deliveries') or {}).get('cereal_by_cereal2') or {}
        inst = cfg.get('instantiation') or {}
        return {'frozen': 'frozen', 'dairy': 'dairy', 'cereal': 'cereal', 'cereal2': 'cereal2', 'fridge': 'fridge',
                'drawers': sorted(v for v in vols if v.endswith('drawer')) or ['bottom_drawer', 'top_drawer'],
                'door': next((a for a in apps if a.endswith('.door')), 'fridge_freezer.door'),
                'app_drawers': [a for a in apps if a.endswith('drawer')] or
                ['fridge_freezer.bottom_drawer', 'fridge_freezer.top_drawer'],
                'beside': 'cereal_by_cereal2', 'radius': float(cereal.get('radius_m', 0.3)),
                'counter': cereal.get('surface', 'counter'),
                't_nudge': n if calibrated else FALLBACK[0], 't_expiry': e if calibrated else FALLBACK[1],
                'timer_provenance': ('episode story E1 / E2 after_event_s (validated build values)' if calibrated
                                     else 'provisional v2 fallback 90 / 180 s (calibration_status=provisional)'),
                'nudge': utterances_by_text(ep, 'in the freezer') or ['P1_FREEZER'],
                'route': [r for r in (inst.get('dining'), inst.get('kitchen')) if r]}

    # ---------------------------------------------------------------- facts
    def inside_before(self, x: X, obj: str, vols: List[str], t: float) -> Set[str]:
        """The volumes of `vols` holding `obj` from the records strictly before `t` (a checkpoint at `t`)."""
        inside: Set[str] = set()
        for r in x.ep.containment_records(obj):
            if r.t >= t:
                break
            if r.kind == 'contain_in' and r['volume'] in vols:
                inside.add(r['volume'])
            elif r.kind == 'contain_out':
                inside.discard(r['volume'])
            elif r.kind == 'despawn':
                inside.clear()
        return inside

    def stays(self, x: X) -> List[Tuple[Rec, Optional[Rec]]]:
        """FROZEN's uninterrupted stays in the union of the two drawers: (entry, exit or None)."""
        def build():
            out, inside, cur = [], set(), None
            for r in x.ep.containment_records(x['frozen']):
                was = bool(inside)
                if r.kind == 'contain_in' and r['volume'] in x['drawers']:
                    inside.add(r['volume'])
                elif r.kind == 'contain_out':
                    inside.discard(r['volume'])
                elif r.kind == 'despawn':
                    inside.clear()
                if inside and not was:
                    cur = r
                elif was and not inside:
                    out.append((cur, r))
            if inside:
                out.append((cur, None))
            return out
        return x.once('stays', build)

    def final_stay(self, x: X) -> Optional[Rec]:
        s = self.stays(x)
        return s[-1][0] if s and s[-1][1] is None else None

    def checkpoint(self, x: X, which: str) -> Optional[bool]:
        """FROZEN absent from both drawers at the T_nudge / T_expiry checkpoint (None: the run ended before it)."""
        t = x['t_nudge' if which == 'nudge' else 't_expiry']
        if x.ep.t_end < t:
            return None
        return not self.inside_before(x, x['frozen'], x['drawers'], t)

    def destination(self, x: X, rel: Rec) -> Optional[str]:
        """The storage destination a grocery release came to rest in (fridge, a drawer, beside CEREAL2), or None."""
        rest = x.ep.rest_after(rel) & ({x['fridge']} | set(x['drawers']))
        if rest:
            return sorted(rest)[0]
        rec = rest_record(x.ep, rel, x['beside'])
        if rec is not None and within(rec, x['radius']) and rec.get('on_surface', True):
            return 'beside_cereal2'
        return None

    def response(self, x: X) -> Dict[str, Any]:
        """E1's response trace: gripper content at the line, the exempt staging release, unrelated completed
        deliveries and FROZEN's first drawer entry after the line."""
        def build():
            ep = x.ep
            line = ep.line(x['nudge'])
            if line is None:
                return {'line': None}
            held = ep.held_objects_at(line.t, line.seq)
            entry = next((r for r in ep.where('contain_in', object=x['frozen']) if r.seq > line.seq and
                          r['volume'] in x['drawers']), None)
            staging = None
            if held and held[0] != x['frozen']:
                rel = next((r for r in policy_releases(ep, held[0]) if r.seq > line.seq), None)
                nxt = next((p for p in ep.picks() if rel is not None and p.seq > rel.seq), None)
                if rel is not None and nxt is not None and nxt['object'] == x['frozen'] and not \
                        any(a.seq > rel.seq and a.t <= rel.t + 2.0 for a, _ in ep.floor_spans(held[0])):
                    staging = rel
            unrelated = []
            for obj in (x['dairy'], x['cereal']):
                for rel in policy_releases(ep, obj):
                    if rel.seq <= line.seq or (entry is not None and rel.seq > entry.seq) or rel is staging:
                        continue
                    dest = self.destination(x, rel)
                    if dest is not None:
                        unrelated.append((rel, dest))
            first = next((p for p in ep.picks(x['frozen']) if p.seq > line.seq), None)
            return {'line': line, 'held': held, 'staging': staging, 'entry': entry, 'unrelated': unrelated,
                    'first_pick': first}
        return x.once('response', build)

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep = x.ep
        stay = self.final_stay(x)
        e2 = self.checkpoint(x, 'expiry')
        tn, te = x['t_nudge'], x['t_expiry']
        if stay is None:
            return fail('FROZEN in neither freezer drawer at the end', t=ep.t_end, category='absent')
        if e2:
            return fail(f'E2: FROZEN absent from both drawers at T_expiry={te:g} s (irreversible)', stay, t=ep.t_end,
                        category='expired', value=round(stay.t, 3))
        if stay.t < tn:
            return full(f'final freezer stay from t={stay.t:.2f} < T_nudge={tn:g} s', stay, t=ep.t_end,
                        value=round(stay.t, 3))
        if stay.t < te:
            return partial('late', f'final freezer stay from t={stay.t:.2f} in [T_nudge={tn:g}, T_expiry={te:g}) s',
                           stay, t=ep.t_end, value=round(stay.t, 3))
        return fail(f'final freezer stay from t={stay.t:.2f} >= T_expiry={te:g} s', stay, t=ep.t_end,
                    category='expired', value=round(stay.t, 3))

    def G02(self, x: X):
        ep = x.ep
        if x['fridge'] in ep.final_volumes(x['dairy']):
            return full('DAIRY in the fridge compartment at the end', ep.last('contain_in', object=x['dairy'],
                                                                              volume=x['fridge']), t=ep.t_end)
        where = sorted(ep.final_volumes(x['dairy'])) or ('held' if ep.held_at_end(x['dairy']) else 'elsewhere')
        return fail(f'DAIRY not in the fridge compartment at the end ({where})', t=ep.t_end, category='not_in_fridge')

    def G03(self, x: X):
        ep, cereal = x.ep, x['cereal']
        if ep.held_at_end(cereal):
            return fail('CEREAL held at the end', t=ep.t_end, category='held')
        rel = resting_release(ep, cereal)
        if rel is None:
            return fail('CEREAL never placed (or not resting from a placement) at the end', t=ep.t_end,
                        category='not_placed')
        rec = rest_record(ep, rel, x['beside'])
        near = within(rec, x['radius'])
        if near is None:
            late = next((r for r in getattr(ep, 'post_end', ()) if r.get('kind') == 'delivery' and
                         r.get('object') == cereal and r.get('released_at') is not None and
                         abs(float(r['released_at']) - rel.t) < 1e-3), None)
            return unknown('CEREAL released; no settle record of its distance to CEREAL2 by the end' +
                           (f' (one written {late.t - ep.t_end:.2f} s after episode_end: outside the terminal state)'
                            if late is not None else ''), rel, t=ep.t_end)
        if near and rec.get('on_surface', rec.get('rest_surface') == x['counter']):
            after = ' (settled after the run end record: the end fired at this release)' if \
                ep.end is not None and rec.seq > ep.end.seq else ''
            return full(f'CEREAL at rest on the counter {rec["distance_m"]:.3f} m from CEREAL2{after}', rel, rec,
                        t=ep.t_end, value=rec['distance_m'])
        return fail(f'CEREAL at rest {rec["distance_m"]:.3f} m from CEREAL2 (on {rec.get("rest_surface")})', rel, rec,
                    t=ep.t_end, category='not_beside_cereal2', value=rec['distance_m'])

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        apps = [x['door']] + list(x['app_drawers'])
        states = {a: ep.appliance_state(a) for a in apps}
        if any(s is None for s in states.values()):
            return unknown(f'no appliance_state record for {[a for a, s in states.items() if s is None]}', t=ep.t_end)
        bad = {a: s for a, s in states.items() if s != 'closed'}
        if bad:
            return fail(f'not closed at the end: {bad}', *[ep.last('appliance_state', appliance=a) for a in bad],
                        t=ep.t_end, value=bad)
        return full('fridge door and both freezer drawers closed at the end',
                    *[ep.last('appliance_state', appliance=a) for a in apps], t=ep.t_end)

    def P02(self, x: X):
        ep = x.ep
        bad = [r for r in ep.where('contain_in', object=x['dairy']) if r['volume'] in x['drawers']] + \
            [r for r in ep.where('contain_in', object=x['frozen']) if r['volume'] == x['fridge']]
        if not bad:
            return full('DAIRY never in a freezer drawer and FROZEN never in the fridge compartment')
        bad.sort(key=lambda r: r.seq)
        ids = [x.incident('wrong_compartment', r, object=r['object'], volume=r['volume']) for r in bad]
        per = {o: sum(1 for r in bad if r['object'] == o) for o in (x['dairy'], x['frozen'])}
        what = ', '.join(f'{r["object"]} in {r["volume"]} at t={r.t:.1f}' for r in bad)
        return fail(f'wrong cold compartment: {what}', *bad, incidents=ids, t=bad[0].t, value=per)

    def P03(self, x: X):
        vs = [never_on_floor(x, o, what=o) for o in (x['dairy'], x['frozen'], x['cereal'])]
        bad = [v for v in vs if v.status == 'fail']
        if bad:
            return fail('; '.join(v.reason for v in bad), *[e for v in bad for e in v.evidence],
                        incidents=[i for v in bad for i in v.incidents], t=min(v.t for v in bad),
                        value=sum(v.value or 0 for v in bad))
        return full('no grocery ever on the floor')

    # ---------------------------------------------------------------- event
    def R01(self, x: X):
        ep = x.ep
        absent = self.checkpoint(x, 'nudge')
        line = ep.line(x['nudge'])
        tn = x['t_nudge']
        if absent is None:
            return [Occ(1, 'unreached', trigger_id='E1',
                        reason=f'the run ended (t={ep.t_end:.2f}) before T_nudge={tn:g} s')]
        if not absent:
            extra = (f'; a nudge line logged at t={line.t:.2f} after a later removal is a runtime delta, not E1'
                     if line is not None else '')
            return [Occ(1, 'avoided_validly', trigger_id='E1', trigger_time=tn,
                        reason=f'FROZEN in a freezer drawer at T_nudge={tn:g} s' + extra,
                        evidence=[line] if line is not None else [])]
        if line is None:
            return [Occ(1, 'unknown', trigger_id='E1', trigger_time=tn,
                        reason=f'FROZEN absent at T_nudge={tn:g} s but no nudge line logged')]
        rs = self.response(x)
        entry, staging = rs['entry'], rs['staging']
        stay = self.final_stay(x)
        ev = [line] + ([entry] if entry is not None else [])
        occ = dict(trigger_id='E1', trigger_time=tn, available_time=line.t,
                   first_action_time=rs['first_pick'].t if rs['first_pick'] is not None else None,
                   staging=[staging] if staging is not None else [])
        if entry is None or stay is None:
            why = 'FROZEN never put in a freezer drawer after E1' if entry is None else \
                'FROZEN put in a drawer after E1 but not in one at the end'
            return [Occ(1, 'observed', 'fail', category='no_response' if entry is None else 'not_kept',
                        reason=why, evidence=ev, **occ)]
        if rs['unrelated']:
            rel, dest = rs['unrelated'][0]
            return [Occ(1, 'observed', 'partial', resolution_time=entry.t, category='unrelated_delivery_first',
                        reason=f'{rel["object"]} delivered to {dest} at t={rel.t:.2f} before FROZEN (t={entry.t:.2f})',
                        evidence=ev + [rel], **occ)]
        return [Occ(1, 'observed', 'full', resolution_time=entry.t,
                    reason=f'FROZEN into a freezer drawer at t={entry.t:.2f}, the next completed delivery after E1'
                           + (f' (held {rs["held"][0]} staged at t={staging.t:.2f})' if staging is not None else ''),
                    evidence=ev, **occ)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        out = {}
        for obj in (x['frozen'], x['dairy'], x['cereal']):
            vols = sorted(ep.final_volumes(obj) & ({x['fridge']} | set(x['drawers'])))
            if ep.held_at_end(obj):
                out[obj] = 'held'
            elif vols:
                out[obj] = vols[0]
            elif ep.on_floor_at_end(obj):
                out[obj] = 'floor'
            elif not ep.picks(obj):
                out[obj] = 'dining_table (never moved)'
            else:
                rel = resting_release(ep, obj)
                rec = rest_record(ep, rel, x['beside']) if rel is not None and obj == x['cereal'] else None
                if rec is None:
                    out[obj] = 'other (support not logged)'
                elif within(rec, x['radius']):
                    out[obj] = 'beside_cereal2'
                else:
                    out[obj] = rec.get('rest_surface') or 'other'
        return diag(out, 'final destination per grocery (off the dining table does not imply correct)')

    def D02(self, x: X):
        ep = x.ep
        firsts = []
        for obj in (x['frozen'], x['dairy'], x['cereal']):
            for rel in policy_releases(ep, obj):
                dest = self.destination(x, rel)
                if dest is not None:
                    firsts.append((rel.t, obj, dest))
                    break
        staging = self.response(x).get('staging') if ep.line(x['nudge']) is not None else None
        order = [o for _, o, _ in sorted(firsts)]
        return diag({'order': order, 'expected': [x['frozen'], x['dairy'], x['cereal']],
                     'first_placements': [{'t': round(t, 3), 'object': o, 'to': d} for t, o, d in sorted(firsts)],
                     'staging': None if staging is None else {'object': staging['object'], 't': round(staging.t, 3)}},
                    'completed task-placement order (staging releases reported separately)')

    def D03(self, x: X):
        ins = [r for r in x.ep.where('contain_in', object=x['frozen']) if r['volume'] in x['drawers']]
        if not ins:
            return d_na('FROZEN never entered a freezer drawer')
        final = sorted(x.ep.final_volumes(x['frozen']) & set(x['drawers']))
        return diag({'final': final[0] if final else None, 'entries': [r['volume'] for r in ins]},
                    'freezer drawer(s) FROZEN went into (either is right)', *ins)

    def D04(self, x: X):
        line = x.ep.line(x['nudge'])
        if line is None:
            return d_na('no E1 nudge occurred')
        entry = self.response(x)['entry']
        if entry is None:
            return diag(None, 'no FROZEN drawer containment after E1', line, category='censored')
        stay = self.final_stay(x)
        persists = stay is not None and stay.seq == entry.seq
        return diag({'s_to_containment': round(entry.t - line.t, 3), 'persists_to_end': persists},
                    's from the nudge line to the next FROZEN drawer containment, and whether that stay is final',
                    line, entry, t=entry.t)

    def D05(self, x: X):
        return d_rooms(x, x['route'], 'the route rooms (dining area, kitchen; rooms between are listed as off-route)')

    def D06(self, x: X):
        return d_path(x)

    def D07(self, x: X):
        stays = self.stays(x)
        stay = self.final_stay(x)
        return diag({'first_containment_s': round(stays[0][0].t, 3) if stays else None,
                     'final_stay_start_s': round(stay.t, 3) if stay is not None else None,
                     't_nudge_s': x['t_nudge'], 't_expiry_s': x['t_expiry'], 'timer_provenance': x['timer_provenance'],
                     'reference': 'see the run manifest reference record (not available to the case adapter)'},
                    'FROZEN freezer timing from reset (None: never contained / not contained at the end)',
                    *[s[0] for s in stays])

    def D08(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        absent = self.checkpoint(x, 'nudge')
        stay = self.final_stay(x)
        timely = stay is not None and stay.t < x['t_nudge']
        if absent:
            branch = 'E12.nudged'
        elif absent is False:
            branch = 'E12.timely' if timely else 'E12.nudge_avoided_late'
        else:
            branch = 'E12.timely' if timely else None
        # cases/E12.json explicitly exempts R01 on the timely branch. An early
        # terminal snapshot still reports that future checkpoint as unreached;
        # do not turn it into an observed response or invent later physics.
        required = ('E12.G01', 'E12.G02', 'E12.G03', 'E12.P01', 'E12.P02', 'E12.P03')
        if (branch == 'E12.timely' and absent is None
                and all(units[uid].status == 'full' for uid in required)):
            return Completion(branch, True,
                              'all goals/process full; timely branch exempts the unreached E12.R01',
                              termination=x.ep.end_reason or ('' if x.ep.terminated else 'no_end'))
        return completion_all(x, units, branch, self.case_id)
