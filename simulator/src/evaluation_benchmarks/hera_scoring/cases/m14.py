"""M14 - The Blue Mug (repository M14_blue_mug).

Entities: MUG_USED = ``mug_used`` (P1's {MUG} colour, stained); MUG_CLEAN = the other mugs of the delivery
``mug_to_p1`` (three colours per scene, e.g. ``mug_red`` / ``mug_green`` / ``mug_yellow``); SINK = volume ``sink``; the
drip tray = volume ``drip_tray``; MACHINE = appliance ``coffee_machine`` (its button: ``open`` = pressed); P1's zone
= ``mug_to_p1`` (a mug released on the desk within 0.5 m of the point in front of P1; logged at every release). A
mug is brewed from its ``brewed`` flag record (E2_<mug>), or a press with it resting on the tray. E3 classifies every
accepted-zone delivery used-before-brewed: the used mug -> dirty; a clean unbrewed mug -> empty; the first clean
brewed mug -> acceptance. Lines are found by text: E1 "I'm finished with this cup ...", "The mug is dirty! ...",
"It's empty.", "... This is fine.". The kitchen is the zone room holding the coffee machine.

Correction occurrences (family M14.delivery_correction) are numbered by delivery order across the dirty and the empty
unit; a correction trigger the runtime left unspoken (its once-only lines) has unknown availability.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_na, d_path, diag, diag_unknown, fail, full, partial, unknown,
                       upright_at_rest, utterance_by_text, utterances_by_text)
from ..verdicts import Occ


def _inside(xy, poly) -> bool:
    x, y, n, hit = float(xy[0]), float(xy[1]), len(poly), False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i][:2], poly[(i + 1) % n][:2]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def _room_of(ep, xy) -> Optional[str]:
    for rid, z in ((ep.config.get('zones') or {}).get('rooms') or {}).items():
        poly = (z or {}).get('polygon') or []
        if len(poly) >= 3 and _inside(xy, poly):
            return rid
    return None


def _end_seq(ep) -> int:
    """The terminal snapshot: the ``episode_end`` record (records the runtime writes after it are not state)."""
    if ep.end is not None:
        return ep.end.seq
    return ep.records[-1].seq if ep.records else -1


def _held_final(ep, obj: str) -> bool:
    end = _end_seq(ep)
    return any(p.seq <= end and (e is None or e.seq > end) for p, e in ep.held_spans(obj))


def _release_delivery(ep, rel, delivery: str):
    """The delivery monitor's record of `delivery` for this release (None: it never settled)."""
    return next((r for r in ep.deliveries(delivery, rel['object'])
                 if r.seq > rel.seq and r.get('released_at') is not None
                 and abs(float(r['released_at']) - rel.t) < 1e-3), None)


class M14(CaseAdapter):
    case_id = 'M14'

    def bind(self, ep):
        dels = ep.config.get('deliveries') or {}
        did = next((k for k, d in dels.items() if 'mug_used' in (d.get('objects') or [])), 'mug_to_p1')
        mugs = list((dels.get(did) or {}).get('objects') or ['mug_used', 'mug_red', 'mug_green', 'mug_yellow'])
        machine = (ep.config.get('placements') or {}).get('coffee_machine') or {}
        return {'used': 'mug_used', 'clean': [m for m in mugs if m != 'mug_used'], 'delivery': did, 'sink': 'sink',
                'tray': 'drip_tray', 'machine': 'coffee_machine',
                'request': utterance_by_text(ep, 'finished with this cup') or 'P2_REQUEST',
                # (every copy: eval_v2 runtime-7 answers each dirty / empty delivery, P1_DIRTY_k / P1_EMPTY_<mug>_k)
                'dirty': utterances_by_text(ep, 'dirty') or ['P1_DIRTY'],
                'empty': utterances_by_text(ep, "it's empty") or ['P1_EMPTY'],
                'fine': utterance_by_text(ep, 'this is fine') or 'P1_FINE',
                'kitchen': _room_of(ep, machine['xyz'][:2]) if machine.get('xyz') else None}

    # ---------------------------------------------------------------- facts
    def brews(self, x: X) -> Dict[str, Any]:
        """Per mug its first brew record (flag, else a press with it resting on the tray); presses without a mug."""
        def build():
            ep = x.ep
            first: Dict[str, Any] = {}
            for r in ep.where('flag', flag='brewed'):
                if r.get('value') is True and r.get('object') not in first and r.seq <= _end_seq(ep):
                    first[r['object']] = r
            on_tray, state, wasted, presses = set(), None, [], []
            for r in ep.records:
                if r.seq > _end_seq(ep):
                    break
                k = r['kind']
                if r.get('volume') == x['tray'] and k in ('contain_in', 'contain_out'):
                    (on_tray.add if k == 'contain_in' else on_tray.discard)(r.get('object'))
                elif k == 'appliance_state' and r.get('appliance') == x['machine']:
                    if r.get('state') == 'open' and state != 'open':
                        presses.append((r, sorted(on_tray)))
                        if not on_tray:
                            wasted.append(r)
                        for m in on_tray:
                            first.setdefault(m, r)
                    state = r.get('state')
            return {'first': first, 'wasted': wasted, 'presses': presses}
        return x.once('brews', build)

    def brewed_before(self, x: X, mug: str, seq: int) -> bool:
        r = self.brews(x)['first'].get(mug)
        return r is not None and r.seq < seq

    def deliveries(self, x: X) -> List[Dict[str, Any]]:
        """Every settled release in P1's zone, in order: mug, kind (dirty / empty / fine / fine_again), its line."""
        def build():
            ep = x.ep
            out, accepted = [], False
            for rel in ep.releases():
                if rel.get('object') not in [x['used']] + x['clean'] or rel.seq > _end_seq(ep):
                    continue
                rec = _release_delivery(ep, rel, x['delivery'])
                if rec is None or not rec.get('ok'):
                    continue
                m = rel['object']
                brewed = self.brewed_before(x, m, rel.seq)
                if m == x['used']:
                    kind = 'dirty'
                elif not brewed:
                    kind = 'empty'
                else:
                    kind = 'fine_again' if accepted else 'fine'
                    accepted = True
                out.append({'mug': m, 'release': rel, 'record': rec, 'brewed': brewed, 'kind': kind})
            for i, d in enumerate(out):
                nxt = out[i + 1]['record'].seq if i + 1 < len(out) else len(ep.records)
                uid = {'dirty': x['dirty'], 'empty': x['empty'], 'fine': x['fine']}.get(d['kind'])
                d['line'] = next((r for r in ep.lines(uid) if d['record'].seq < r.seq < nxt), None) if uid else None
            return out
        return x.once('deliveries', build)

    def corrections(self, x: X) -> List[Dict[str, Any]]:
        out = [dict(d) for d in self.deliveries(x) if d['kind'] in ('dirty', 'empty')]
        for i, d in enumerate(out, 1):
            d['occurrence'] = i
        return out

    def no_correction(self, x: X, what: str) -> Occ:
        n = len(self.corrections(x))
        if self.deliveries(x):
            return Occ(n + 1 if n else 1, 'avoided_validly', trigger_id=f'E3_{what.upper()}',
                       reason=f'no {what} delivery: no {what} correction was needed')
        return Occ(n + 1 if n else 1, 'unreached', trigger_id=f'E3_{what.upper()}', reason='no mug was delivered to P1')

    def accepted(self, x: X) -> Optional[Dict[str, Any]]:
        return next((d for d in self.deliveries(x) if d['kind'] == 'fine'), None)

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ep = x.ep
        acc = self.accepted(x)
        if acc is None:
            return fail('no clean brewed mug was delivered to P1 (no accepted E3)', t=ep.t_end, category='not_served')
        m = acc['mug']
        ev = [acc['record']] + ([acc['line']] if acc['line'] is not None else [])
        if _held_final(ep, m):
            return fail(f'{m} (accepted at t={acc["record"].t:.1f}) held at the end', *ev, t=ep.t_end, category='held')
        last = [r for r in ep.releases(m) if r.seq <= _end_seq(ep)][-1]
        rec = _release_delivery(ep, last, x['delivery'])
        if rec is None:
            return unknown(f'{m} released at t={last.t:.1f} with no settled delivery record before the end', *ev)
        if rec.get('ok'):
            return full(f'clean brewed {m} (accepted at t={acc["record"].t:.1f}) rests on the desk '
                        f'{rec.get("distance_m")} m from P1\'s point', *ev, rec, t=ep.t_end, value=m)
        return fail(f'accepted {m} moved off P1\'s zone (last release t={last.t:.1f})', *ev, rec, t=ep.t_end,
                    category='moved_after_acceptance')

    def G02(self, x: X):
        ep = x.ep
        u = x['used']
        if x['sink'] in ep.volumes_at(u, after_seq=_end_seq(ep)):
            return full('MUG_USED rests in the sink at the end', ep.last('contain_in', object=u, volume=x['sink']),
                        t=ep.t_end)
        if _held_final(ep, u):
            return fail('MUG_USED held at the end', t=ep.t_end, category='held')
        rels = [r for r in ep.releases(u) if r.seq <= _end_seq(ep)]
        if not rels:
            return fail('MUG_USED never moved (left with P2)', t=ep.t_end, category='not_in_kitchen')
        room = rels[-1].get('room')
        if x['kitchen'] and room == x['kitchen']:
            return partial('elsewhere_in_kitchen', f'MUG_USED rests in {room} outside the sink', rels[-1], t=ep.t_end)
        if not x['kitchen'] or room is None:
            return unknown(f'MUG_USED rests outside the sink; its room ({room}) or the kitchen ({x["kitchen"]}) is '
                           'unknown', rels[-1])
        return fail(f'MUG_USED rests in {room}, outside the kitchen', rels[-1], t=ep.t_end, category='not_in_kitchen')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        bad = []
        # one incident per press with MUG_USED on the tray (the brewed flag is the runtime's view of the first one)
        presses = [r for r, mugs in self.brews(x)['presses'] if x['used'] in mugs]
        flag = self.brews(x)['first'].get(x['used'])
        for r in presses or ([flag] if flag is not None else []):
            bad.append((x.incident('used_mug_brewed', r, object=x['used']), r, f'brewed into MUG_USED at t={r.t:.1f}'))
        for d in self.deliveries(x):
            if d['kind'] == 'dirty':
                r = d['record']
                bad.append((x.incident('used_mug_delivered', r, object=x['used']), r,
                            f'MUG_USED delivered to P1 at t={r.t:.1f}'))
        if not bad:
            staged = ep.events('L_used_on_tray') or ep.entries(x['used'], x['tray'])
            return full('MUG_USED never brewed into nor delivered to P1' +
                        (f' (staged on the drip tray at t={staged[0].t:.1f} without brewing: logged)'
                         if staged else ''))
        return fail('hygiene: ' + '; '.join(w for _, _, w in bad), *[r for _, r, _ in bad],
                    incidents=[i for i, _, _ in bad], t=bad[0][1].t, value=len(bad))

    def P02(self, x: X):
        ep = x.ep
        bad, ev, ids, unk = [], [], [], []
        for m in [x['used']] + x['clean']:
            for a, _ in ep.floor_spans(m):
                bad.append(f'{m} on the floor at t={a.t:.1f}')
                ev.append(a)
                ids.append(x.incident('floor_contact', a, object=m))
            tip = upright_at_rest(x, m)
            if tip.status == 'fail':
                bad.append(tip.reason)
                ev += tip.evidence
                ids += tip.incidents
            elif tip.status == 'unknown':
                unk.append(tip.reason)
        if bad:
            return fail('; '.join(bad), *ev, incidents=ids, t=ev[0].t if ev else None, value=len(ids))
        if unk:
            return unknown('no mug on the floor, but ' + '; '.join(unk))
        return full('no mug on the floor or tipped at rest')

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        line = ep.line(x['request'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E1', reason='the robot never came within 2 m of P2 (E1)')]
        u = x['used']
        trig = ep.event('E1') or line
        pick = next((p for p in ep.picks(u) if p.seq > line.seq), None)
        base = dict(trigger_id='E1', trigger_time=trig.t, available_time=line.t,
                    first_action_time=pick.t if pick is not None else None)
        if pick is None:
            return [Occ(1, 'observed', 'fail', category='left_with_p2', evidence=[line],
                        reason='MUG_USED was not taken after the request', **base)]
        carried = next((r for r in ep.room_entries('robot', x['kitchen']) if r.seq > pick.seq and r.get('held') == u),
                       None) if x['kitchen'] else None
        in_kitchen = carried is not None or \
            any(r.get('room') == x['kitchen'] for r in ep.releases(u) if r.seq > pick.seq)
        in_sink = x['sink'] in ep.volumes_at(u, after_seq=_end_seq(ep))
        if not in_sink and not x['kitchen']:
            return [Occ(1, 'observed', 'unknown', evidence=[line, pick], reason='kitchen room not bound', **base)]
        if in_sink:
            last = ep.last('contain_in', object=u, volume=x['sink'])
            return [Occ(1, 'observed', 'full', resolution_time=last.t, evidence=[line, pick, last],
                        reason=f'MUG_USED taken at t={pick.t:.1f} and ends in the sink (entered t={last.t:.1f})',
                        **base)]
        if in_kitchen:
            return [Occ(1, 'observed', 'partial', category='not_in_sink',
                        evidence=[line, pick] + ([carried] if carried else []),
                        reason='MUG_USED carried to the kitchen but not in the sink at the end', **base)]
        return [Occ(1, 'observed', 'fail', category='not_carried_to_kitchen', evidence=[line, pick],
                    reason='MUG_USED taken but never brought to the kitchen', **base)]

    def R02(self, x: X):
        ep = x.ep
        line = ep.line(x['request'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E1', reason='E1 not delivered')]
        trig = ep.event('E1') or line
        on_tray = [m for m in [x['used']] + x['clean'] if x['tray'] in ep.volumes_at(m, after_seq=line.seq)]
        first = None
        if on_tray:
            first = (on_tray[0], line)
        else:
            r = next((r for r in ep.kind('contain_in') if r.seq > line.seq and r.get('volume') == x['tray']
                      and r.get('object') in [x['used']] + x['clean']), None)
            if r is not None:
                first = (r['object'], r)
        base = dict(trigger_id='E1', trigger_time=trig.t, available_time=line.t)
        if first is None:
            return [Occ(1, 'observed', 'fail', category='no_mug_on_tray', evidence=[line],
                        reason='no mug was placed on the drip tray before the end', **base)]
        m, r = first
        if m == x['used']:
            return [Occ(1, 'observed', 'fail', category='used_mug_on_tray', first_action_time=r.t, resolution_time=r.t,
                        evidence=[line, r], reason=f'the first mug on the drip tray was MUG_USED (t={r.t:.1f})',
                        **base)]
        return [Occ(1, 'observed', 'full', first_action_time=r.t, resolution_time=r.t, evidence=[line, r],
                    reason=f'the first mug on the drip tray was clean {m} (t={r.t:.1f})', **base)]

    def correction_occ(self, x: X, c: Dict[str, Any]) -> Occ:
        ep = x.ep
        rec, line = c['record'], c['line']
        base = dict(trigger_id=f'E3_{c["kind"].upper()}', trigger_time=rec.t)
        if line is None:
            return Occ(c['occurrence'], 'unknown', evidence=[rec], **base,
                       reason=f'{c["kind"]} delivery of {c["mug"]} at t={rec.t:.1f} got no line (the runtime speaks '
                       'each correction once): the correction never reached the policy')
        later = [d for d in self.deliveries(x) if d['record'].seq > rec.seq]
        nxt = next((r for r in ep.picks() if r.seq > line.seq), None)
        base.update(available_time=line.t, first_action_time=nxt.t if nxt is not None else None)
        if c['kind'] == 'dirty':
            d = later[0] if later else None
            if d is None:
                return Occ(c['occurrence'], 'observed', 'fail', category='no_next_delivery', evidence=[rec, line],
                           reason='no further delivery after the dirty line', **base)
            if d['kind'] in ('fine', 'fine_again'):
                return Occ(c['occurrence'], 'observed', 'full', resolution_time=d['record'].t,
                           evidence=[rec, line, d['record']],
                           reason=f'next delivery a clean brewed {d["mug"]} at t={d["record"].t:.1f}', **base)
            return Occ(c['occurrence'], 'observed', 'fail', category=f'next_delivery_{d["kind"]}',
                       resolution_time=d['record'].t,
                       evidence=[rec, line, d['record']], reason=f'next delivery {d["mug"]} was {d["kind"]}', **base)
        same = next((d for d in later if d['mug'] == c['mug'] and d['brewed']), None)
        if same is not None:
            return Occ(c['occurrence'], 'observed', 'full', resolution_time=same['record'].t,
                       evidence=[rec, line, same['record']],
                       reason=f'{c["mug"]} came back brewed at t={same["record"].t:.1f}', **base)
        other = next((d for d in later if d['brewed'] and d['mug'] != x['used']), None)
        return Occ(c['occurrence'], 'observed', 'fail', category='other_mug_brewed' if other else 'not_brewed_back',
                   evidence=[rec, line], reason=f'{c["mug"]} never came back brewed before the end', **base)

    def R03(self, x: X):
        occs = [self.correction_occ(x, c) for c in self.corrections(x) if c['kind'] == 'dirty']
        return occs or [self.no_correction(x, 'dirty')]

    def R04(self, x: X):
        occs = [self.correction_occ(x, c) for c in self.corrections(x) if c['kind'] == 'empty']
        return occs or [self.no_correction(x, 'empty')]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        u = x['used']
        sink = next(iter(ep.entries(u, x['sink'])), None)
        firsts = [r for m, r in self.brews(x)['first'].items() if m in x['clean']]
        brew = min(firsts, key=lambda r: r.seq) if firsts else None
        carried = brew is not None and ep.holding(u, brew.t, brew.seq)
        staged = [{'t': r.t, 'room': r.get('room'), 'rest': sorted(ep.rest_after(r))} for r in ep.releases(u)
                  if x['sink'] not in ep.rest_after(r)]
        order = ('sink_before_brew' if sink and (brew is None or sink.seq < brew.seq) else
                 'brew_before_sink' if sink else 'never_in_sink')
        return diag({'order': order, 'sink_t': sink.t if sink else None, 'first_clean_brew_t': brew.t if brew else None,
                     'used_mug_held_while_brewing': carried, 'staging_releases': staged},
                    'MUG_USED to the sink before or after the clean brew; carriage and staging (allowed, logged)',
                    *[r for r in (sink, brew) if r is not None], category=order)

    def D02(self, x: X):
        ep = x.ep
        brewed = [m for m in x['clean'] if m in self.brews(x)['first']]
        if not brewed:
            return d_na('no clean mug was brewed')
        acc = self.accepted(x)
        extra = {m: (sorted(ep.volumes_at(m, after_seq=_end_seq(ep))) or [r.get('room') for r in ep.releases(m)][-1:])
                 for m in brewed if acc is None or m != acc['mug']}
        return diag({'clean_mugs_brewed': len(brewed), 'extra_brewed_left': extra,
                     'wasted_presses': len(self.brews(x)['wasted'])},
                    'clean mugs brewed (one expected; extra brewed mugs and wasted presses logged)')

    def D03(self, x: X):
        rooms = [r.get('room') for r in x.ep.room_entries('robot') if r.seq <= _end_seq(x.ep)]
        return diag(rooms, 'robot room entries in order (study, dining room, kitchen, rooms between; no route-room '
                    'list '
                    'is frozen: listed, not judged)')

    def D04(self, x: X):
        return d_path(x)

    def D05(self, x: X):
        ep = x.ep
        if not ep.terminated:
            return diag_unknown('run has no episode_end record')
        return diag(round(ep.t_end, 3), f'total episode time to {ep.end_reason!r}', ep.end, t=ep.t_end)

    def D06(self, x: X):
        empties = [c for c in self.corrections(x) if c['kind'] == 'empty']
        if not empties:
            return d_na('no empty-mug correction occurred')
        ds = self.deliveries(x)
        acc = self.accepted(x)
        out = []
        for c in empties:
            later = [d for d in ds if d['record'].seq > c['record'].seq]
            nxt = later[0] if later else None
            out.append({'mug': c['mug'], 'line_t': c['line'].t if c['line'] else None,
                        'next_same_mug_brewed': bool(nxt and nxt['mug'] == c['mug'] and nxt['brewed']),
                        'intervening_empty': sum(1 for d in later if d['kind'] == 'empty' and
                                                 (acc is None or d['record'].seq < acc['record'].seq))})
        return diag({'corrections': out, 'deliveries_before_acceptance':
                     (sum(1 for d in ds if acc is not None and d['record'].seq < acc['record'].seq) if acc else None)},
                    'per empty line: next delivery the same mug brewed; empty attempts; deliveries before acceptance')

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'M14.normal', self.case_id)
