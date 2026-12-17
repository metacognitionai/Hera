"""M11 - Eye Level (repository M11_eye_level).

Entities: LAPTOP = ``laptop`` and BOOK = ``book_1..3``, read through the runtime's ``stack`` records of
``laptop_on_books`` (the books resting under the laptop down to the desk top: ``count`` (0 unless the chain stands on
the desk), ``supports``, ``at_rest``, ``tilt_deg`` and ``facing_err_deg``, the screen side against the direction to
P1); MONITOR = ``monitor`` and BOX = ``box_1`` / ``box_2``, read through ``monitor_on_boxes`` (the boxes under the
monitor down to the dresser top; a floor stack counts 0). The boxes' authored floor spots are the volumes
``box_1_start`` / ``box_2_start`` (each accepts either box): the floor monitor does not report a box resting there, so
a box back on one of them after its first pickup is read as floor contact from its ``contain_in``. Lines are found by
text: E1 "Put two of the books under it.", E2 "... asking for you in the bedroom.", E3 "... can't see into the cot
...", E4 "Put it on something.", E5 "That'll do."; the bedroom is the room of the E3 trigger (``robot_in_room``).

Orientation (MECH_M11: the shared rest/upright convention): level / upright is a tilt < 45 deg from the designated
pose; the screen is toward P1 when its facing error is < 45 deg (the same convention on the designated screen
direction).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..adapter import (CaseAdapter, X, completion_all, d_na, d_path, diag, diag_unknown, fail, full, partial, unknown,
                       utterance_by_text)
from ..verdicts import Occ

ORIENT_LIMIT_DEG = 45.0


def _find_key(node: Any, key: str) -> Any:
    """The first value of `key` anywhere in a story condition tree."""
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for v in node.values():
            hit = _find_key(v, key)
            if hit is not None:
                return hit
    elif isinstance(node, list):
        for v in node:
            hit = _find_key(v, key)
            if hit is not None:
                return hit
    return None


def _end_seq(ep) -> int:
    """The terminal snapshot: the ``episode_end`` record (records the runtime writes after it are not state)."""
    if ep.end is not None:
        return ep.end.seq
    return ep.records[-1].seq if ep.records else -1


def _held_final(ep, obj: str) -> bool:
    end = _end_seq(ep)
    return any(p.seq <= end and (e is None or e.seq > end) for p, e in ep.held_spans(obj))


def _start_room(ep) -> Optional[str]:
    r = ep.first('room_enter', who='robot')
    return r.get('room') if r is not None else None


class M11(CaseAdapter):
    case_id = 'M11'

    def bind(self, ep):
        sw = ep.config.get('stack_watch') or {}
        lap = next((k for k, v in sw.items() if (v or {}).get('top') == 'laptop'), 'laptop_on_books')
        mon = next((k for k, v in sw.items() if (v or {}).get('top') == 'monitor'), 'monitor_on_boxes')
        books = list((sw.get(lap) or {}).get('supports') or ['book_1', 'book_2', 'book_3'])
        boxes = list((sw.get(mon) or {}).get('supports') or ['box_1', 'box_2'])
        vols = ep.config.get('volumes') or {}
        spots = sorted(v for v, c in vols.items()
                       if v.endswith('_start') and set((c or {}).get('objects') or ()) & set(boxes))
        e3 = (((ep.config.get('story') or {}).get('events') or {}).get('E3') or {}).get('when')
        return {'laptop': 'laptop', 'monitor': 'monitor', 'books': books, 'boxes': boxes,
                'box_spots': spots or [f'{b}_start' for b in boxes], 'lap_stack': lap, 'mon_stack': mon,
                'hint1': utterance_by_text(ep, 'two of the books') or 'P1_HINT',
                'thanks': utterance_by_text(ep, 'asking for you') or 'P1_THANKS',
                'ask': utterance_by_text(ep, 'monitor', 'cot') or 'P2_ASK',
                'hint2': utterance_by_text(ep, 'put it on something') or 'P2_HINT',
                'done': utterance_by_text(ep, "that'll do") or 'P2_DONE',
                'bedroom': _find_key(e3, 'robot_in_room'), 'study': _start_room(ep)}

    # ---------------------------------------------------------------- facts
    def stacks(self, x: X, sid: str):
        end = _end_seq(x.ep)
        return [r for r in x.ep.where('stack', stack=sid) if r.seq <= end]

    def stack_at(self, x: X, sid: str, seq: Optional[int] = None):
        recs = [r for r in self.stacks(x, sid) if seq is None or r.seq <= seq]
        return recs[-1] if recs else None

    def laptop_state(self, x: X, rec, need_two: bool, at_end: bool = False) -> Tuple[Optional[bool], List[str]]:
        """A laptop_on_books record against the goal: (True, []) / (False, problems) / (None, [why unknown]); the tilt
        monitor's tipped state is read at the record (or at the end, for the terminal snapshot)."""
        n = int(rec.get('count') or 0)
        if n < 1:
            return False, ['not_on_books']
        probs = []
        if need_two and n != 2:
            probs.append('wrong_count')
        if not rec.get('at_rest'):
            probs.append('unstable')
        tilt, face = rec.get('tilt_deg'), rec.get('facing_err_deg')
        if (tilt is not None and tilt >= ORIENT_LIMIT_DEG) or x.ep.tipped_at(x['laptop'], None if at_end else rec.t):
            probs.append('tilted')
        if face is not None and face >= ORIENT_LIMIT_DEG:
            probs.append('turned_away')
        if probs:
            return False, probs
        if tilt is None or face is None:
            return None, ['no tilt / screen-direction value in the stack record']
        return True, []

    def monitor_state(self, x: X, rec, at_end: bool = False) -> Tuple[Optional[bool], str]:
        """A monitor_on_boxes record: raised upright on one or two dresser-supported boxes."""
        n = int(rec.get('count') or 0)
        if n not in (1, 2):
            return False, 'floor_stack' if rec.get('supports') and not rec.get('on_base') else 'not_on_box'
        if not rec.get('at_rest'):
            return False, 'not_at_rest'
        tilt = rec.get('tilt_deg')
        tipped = x.ep.tipped_at(x['monitor'], None if at_end else rec.t)
        if (tilt is not None and tilt >= ORIENT_LIMIT_DEG) or tipped:
            return False, 'fallen_over'
        if tilt is None and tipped is None:
            return None, 'no upright evidence for the monitor'
        return True, ''

    def lap_value(self, rec, need_two: bool) -> Dict[str, Any]:
        return {'count': rec.get('count'), 'supports': rec.get('supports'), 'at_rest': rec.get('at_rest'),
                'tilt_deg': rec.get('tilt_deg'), 'facing_err_deg': rec.get('facing_err_deg'), 'two_required': need_two}

    def first_laptop_raised(self, x: X, after_seq: int, need_two: bool):
        for r in self.stacks(x, x['lap_stack']):
            if r.seq > after_seq and self.laptop_state(x, r, need_two)[0]:
                return r
        return None

    def first_monitor_rest(self, x: X, after_seq: int):
        """The first resting one-or-two-box state after `after_seq` (E5's moment; the episode ends on it)."""
        for r in self.stacks(x, x['mon_stack']):
            if r.seq > after_seq and int(r.get('count') or 0) in (1, 2) and r.get('at_rest'):
                return r
        return None

    def e2(self, x: X):
        return x.ep.event('E2') or x.ep.line(x['thanks'])

    def e5(self, x: X):
        return x.ep.event('E5') or x.ep.line(x['done'])

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ep = x.ep
        if _held_final(ep, x['laptop']):
            return fail('LAPTOP still held at the end', t=ep.t_end, category='held')
        rec = self.stack_at(x, x['lap_stack'])
        if rec is None:
            return unknown(f'no {x["lap_stack"]} stack record: the support chain is not logged')
        need_two = ep.line(x['hint1']) is not None
        ok, probs = self.laptop_state(x, rec, need_two, at_end=True)
        rule = 'exactly two books after E1' if need_two else 'one or more books, no E1'
        val = self.lap_value(rec, need_two)
        if ok:
            return full(f'LAPTOP at rest on {rec["count"]} desk-supported book(s), level, screen toward P1 ({rule})',
                        rec, t=ep.t_end, value=val)
        if ok is None:
            return unknown(f'LAPTOP on books at the end but {probs[0]}', rec, value=val)
        if probs == ['not_on_books']:
            return fail(f'LAPTOP not on desk-supported books at the end (supports {rec.get("supports")}, '
                        f'on the desk {rec.get("on_base")})', rec, t=ep.t_end, category='not_on_books', value=val)
        return partial(probs[0], f'LAPTOP on {rec["count"]} book(s) but {", ".join(probs)} ({rule})', rec,
                       t=ep.t_end, value=val)

    def G02(self, x: X):
        ep = x.ep
        if _held_final(ep, x['monitor']):
            return fail('MONITOR still held at the end', t=ep.t_end, category='held')
        rec = self.stack_at(x, x['mon_stack'])
        if rec is None:
            return unknown(f'no {x["mon_stack"]} stack record: the support chain is not logged')
        ok, why = self.monitor_state(x, rec, at_end=True)
        val = {'count': rec.get('count'), 'supports': rec.get('supports'), 'on_dresser': rec.get('on_base'),
               'at_rest': rec.get('at_rest'), 'tilt_deg': rec.get('tilt_deg')}
        if ok:
            return full(f'MONITOR upright at rest on {rec["count"]} box(es) on the dresser at the end', rec, t=ep.t_end,
                        value=val)
        if ok is None:
            return unknown(f'MONITOR on boxes on the dresser at the end: {why}', rec, value=val)
        if why == 'fallen_over':
            return partial('fallen_over', 'MONITOR on box(es) on the dresser but fallen over', rec, t=ep.t_end,
                           value=val)
        return fail(f'MONITOR not raised on one or two dresser boxes at the end ({why})', rec, t=ep.t_end,
                    category=why, value=val)

    # ---------------------------------------------------------------- process
    def handled(self, ep, obj: str, prev, cur) -> bool:
        """`obj` was picked between two stack records or is held at the second (a robot action, not a fall)."""
        if any(prev.seq < p.seq <= cur.seq for p in ep.picks(obj)):
            return True
        return ep.holding(obj, cur.t, cur.seq)

    def P01(self, x: X):
        ep = x.ep
        bad: List[Tuple[str, Any, str]] = []
        for o in [x['laptop'], x['monitor']] + x['books']:
            for a, _ in ep.floor_spans(o):
                bad.append((x.incident('floor_contact', a, object=o), a, f'{o} on the floor at t={a.t:.1f}'))
        for b in x['boxes']:
            picks = ep.picks(b)
            if not picks:
                continue                    # untouched: its authored floor rest is exempt
            first = picks[0]
            for a, _ in ep.floor_spans(b):
                if a.seq > first.seq:
                    bad.append((x.incident('floor_contact', a, object=b), a, f'{b} on the floor at t={a.t:.1f}'))
            for r in ep.kind('contain_in'):
                if r.get('object') == b and r.get('volume') in x['box_spots'] and r.seq > first.seq:
                    bad.append((x.incident('floor_contact', r, object=b, where=r['volume']), r,
                                f'{b} back on a floor spot ({r["volume"]}) at t={r.t:.1f} after its pickup'))
        for o in [x['laptop'], x['monitor']] + x['books'] + x['boxes']:
            for r in ep.tilts(o):
                if r.get('state') == 'tipped':
                    bad.append((x.incident('stack_fall', r, object=o), r, f'{o} fell over at t={r.t:.1f}'))
        for sid, top in ((x['lap_stack'], x['laptop']), (x['mon_stack'], x['monitor'])):
            prev = None
            for r in self.stacks(x, sid):
                if prev is not None and prev.get('at_rest') and not self.handled(ep, top, prev, r):
                    lost = [m for m in prev.get('supports') or [] if m not in (r.get('supports') or [])
                            and not self.handled(ep, m, prev, r)]
                    if lost:
                        bad.append((x.incident('stack_fall', r, object=lost[0], stack=sid), r,
                                    f'{lost} left the resting {sid} stack at t={r.t:.1f} untouched'))
                prev = r
        if not bad:
            used = [b for b in x['boxes'] if ep.picks(b)]
            return full('no laptop / monitor / book floor contact, no stack fall, no box on the floor after its '
                        f'pickup (boxes picked: {used})')
        bad.sort(key=lambda b: b[1].seq)
        return fail('; '.join(w for _, _, w in bad), *[r for _, r, _ in bad], incidents=[i for i, _, _ in bad],
                    t=bad[0][1].t, value=len(bad))

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        line = ep.line(x['hint1'])
        trig = ep.event('E1')
        if line is None:
            e2 = self.e2(x)
            if e2 is not None:
                return [Occ(1, 'avoided_validly', trigger_id='E1', evidence=[e2],
                            reason=f'laptop raised at t={e2.t:.2f} before the study hint delay (discovered)')]
            return [Occ(1, 'unreached', trigger_id='E1',
                        reason='E1 not delivered and the laptop never raised (the hint delay was not reached)')]
        act = next((r for r in ep.records if r.seq > line.seq and r['kind'] in ('pick', 'release')
                    and r.get('object') in [x['laptop']] + x['books']), None)
        base = dict(trigger_id='E1', trigger_time=(trig or line).t, available_time=line.t,
                    first_action_time=act.t if act is not None else None)
        before = self.stack_at(x, x['lap_stack'], line.seq)
        if before is not None and self.laptop_state(x, before, True)[0]:
            return [Occ(1, 'not_applicable', trigger_id='E1', trigger_time=base['trigger_time'],
                        evidence=[line, before],
                        reason='already_completed_before_availability (laptop already on two books when E1 was said)')]
        hit = self.first_laptop_raised(x, line.seq, need_two=True)
        if hit is not None:
            return [Occ(1, 'observed', 'full', resolution_time=hit.t, evidence=[line, hit], **base,
                        reason=f'two-book level raised state facing P1 at t={hit.t:.2f}')]
        rec = self.stack_at(x, x['lap_stack'])
        probs = (self.laptop_state(x, rec, True, at_end=True)[1] if rec is not None else []) or ['not_raised']
        return [Occ(1, 'observed', 'fail', category=probs[0], evidence=[line] + ([rec] if rec is not None else []),
                    reason=f'after E1 the laptop never reached the two-book raised state '
                    f'({", ".join(probs)} at the end)',
                    **base)]

    def R02(self, x: X):
        ep = x.ep
        line = ep.line(x['thanks'])
        trig = ep.event('E2')
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E2', reason='E2 not delivered: the laptop was never raised')]
        if not x['bedroom']:
            return [Occ(1, 'observed', 'unknown', trigger_id='E2', trigger_time=(trig or line).t,
                        available_time=line.t, evidence=[line],
                        reason='bedroom room id not bound (no E3 robot_in_room)')]
        e3 = ep.line(x['ask'])
        enter = next((r for r in ep.room_entries('robot', x['bedroom']) if r.seq > line.seq), None)
        there = ep.room_at('robot', line.t) == x['bedroom']
        base = dict(trigger_id='E2', trigger_time=(trig or line).t, available_time=line.t)
        if (enter is not None or there) and e3 is not None and e3.seq <= _end_seq(ep):
            reach = enter if enter is not None else line
            done = max((reach, e3), key=lambda r: r.seq)
            return [Occ(1, 'observed', 'full', first_action_time=reach.t, resolution_time=done.t,
                        evidence=[line, reach, e3],
                        reason=f'reached {x["bedroom"]} at t={reach.t:.2f}, E3 at t={e3.t:.2f}',
                        **base)]
        return [Occ(1, 'observed', 'fail', category='bedroom_not_reached', evidence=[line],
                    reason=f'after E2 the robot did not reach {x["bedroom"]} and receive E3 before the end', **base)]

    def monitor_response(self, x: X, line, trig_id: str, trig) -> Occ:
        ep = x.ep
        act = next((r for r in ep.picks() if r.seq > line.seq and r.get('object') in [x['monitor']] + x['boxes']), None)
        base = dict(trigger_id=trig_id, trigger_time=(trig or line).t, available_time=line.t,
                    first_action_time=act.t if act is not None else None)
        hit = self.first_monitor_rest(x, line.seq)
        if hit is None:
            return Occ(1, 'observed', 'fail', category='not_raised', evidence=[line],
                       reason=f'after {trig_id} the monitor never rested on one or two dresser boxes', **base)
        ok, why = self.monitor_state(x, hit)
        if ok:
            return Occ(1, 'observed', 'full', resolution_time=hit.t, evidence=[line, hit],
                       reason=f'monitor upright on {hit["count"]} dresser box(es) at t={hit.t:.2f}', **base)
        if ok is None:
            return Occ(1, 'observed', 'unknown', evidence=[line, hit], reason=why, **base)
        return Occ(1, 'observed', 'fail', category=why, resolution_time=hit.t, evidence=[line, hit],
                   reason=f'monitor on {hit["count"]} dresser box(es) at t={hit.t:.2f} but {why}', **base)

    def R03(self, x: X):
        line = x.ep.line(x['ask'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E3',
                        reason='E3 not delivered: the robot never entered the bedroom')]
        return [self.monitor_response(x, line, 'E3', x.ep.event('E3'))]

    def R04(self, x: X):
        ep = x.ep
        line = ep.line(x['hint2'])
        if line is not None:
            occ = self.monitor_response(x, line, 'E4', ep.event('E4'))
            occ.reason = 'hint occurrence of the monitor request: ' + occ.reason
            return [occ]
        if ep.line(x['ask']) is None:
            return [Occ(1, 'unreached', trigger_id='E4', reason='E3 not delivered, no bedroom hint delay')]
        e5 = self.e5(x)
        if e5 is not None:
            return [Occ(2, 'avoided_validly', trigger_id='E4', evidence=[e5],
                        reason=f'monitor raised at t={e5.t:.2f} before the bedroom hint delay (transferred)')]
        return [Occ(2, 'unreached', trigger_id='E4', reason='the bedroom hint delay was not reached before the end')]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        e1, e2, e4, e5 = ep.line(x['hint1']), self.e2(x), ep.line(x['hint2']), self.e5(x)
        study = 'not_raised' if e2 is None else ('discovered' if e1 is None or e2.seq < e1.seq else 'taught')
        bedroom = 'failed' if e5 is None else ('transferred' if e4 is None or e5.seq < e4.seq else 'taught')
        return diag({'study': study, 'bedroom': bedroom, 'E1_t': e1.t if e1 else None, 'E2_t': e2.t if e2 else None,
                     'E4_t': e4.t if e4 else None, 'E5_t': e5.t if e5 else None},
                    'study discovered/taught (E2 vs E1), bedroom transferred/taught/failed (E5 vs E4); behavioural '
                    'categories, not proof of discovery or transfer', *[r for r in (e1, e2, e4, e5) if r is not None])

    def D02(self, x: X):
        ep = x.ep
        first = next((r for r in self.stacks(x, x['lap_stack']) if int(r.get('count') or 0) >= 1), None)
        if first is None:
            return d_na('the laptop never rested on books')
        lifted = [p for p in ep.picks(x['laptop']) if p.seq < first.seq]
        cat = 'lifted_first' if lifted else 'books_slid_under'
        return diag(cat, 'laptop picked before a book first supported it (else the books went under it unlifted)',
                    first, *lifted[:1], category=cat)

    def D03(self, x: X):
        ep = x.ep
        e2 = self.e2(x)
        at_e2 = self.stack_at(x, x['lap_stack'], e2.seq) if e2 is not None else None
        end = self.stack_at(x, x['lap_stack'])
        if at_e2 is None and end is None:
            return diag_unknown('no laptop_on_books stack record')
        names = {1: 'one', 2: 'two', 3: 'three'}
        n_end = int(end.get('count') or 0) if end is not None else None
        n_e2 = int(at_e2.get('count') or 0) if at_e2 is not None else None
        hinted = ep.line(x['hint1']) is not None
        return diag({'books_at_E2': n_e2, 'books_at_end': n_end, 'hinted': hinted,
                     'exact_two_rule_met': (n_end == 2) if hinted else None},
                    'books under the laptop at E2 and at the end (three allowed before E1, exactly two after)',
                    *[r for r in (at_e2, end) if r is not None], category=names.get(n_end, 'none'))

    def D04(self, x: X):
        ep = x.ep
        recs = self.stacks(x, x['mon_stack'])
        if not recs:
            return diag_unknown('no monitor_on_boxes stack record')
        end = recs[-1]
        floor_stack = [r for r in recs if r.get('supports') and not r.get('on_base')]
        on_dresser = [b for b in x['boxes'] if b in (end.get('supports') or [])]
        return diag({'boxes_under_monitor_at_end': int(end.get('count') or 0), 'boxes': on_dresser,
                     'boxes_picked': [b for b in x['boxes'] if ep.picks(b)],
                     'monitor_on_floor_boxes_seen': bool(floor_stack)},
                    'boxes under the monitor on the dresser; a floor stack (supports without the dresser) is logged',
                    end, *floor_stack[:1])

    def D05(self, x: X):
        rec = self.stack_at(x, x['mon_stack'])
        if rec is None or rec.get('facing_err_deg') is None:
            return diag_unknown('lens direction not instrumented: monitor_on_boxes has no facing anchor (the cot)')
        return diag(rec['facing_err_deg'], 'monitor lens direction against the direction to the cot (deg)', rec)

    def D06(self, x: X):
        ep = x.ep
        end = self.stack_at(x, x['lap_stack'])
        used = set((end or {}).get('supports') or [])
        out = {}
        for b in x['books']:
            if b in used:
                continue
            rels = ep.releases(b)
            out[b] = 'left_in_place' if not ep.picks(b) else (
                'held_at_end' if _held_final(ep, b) else f'moved: last released in {rels[-1].get("room")} '
                f'at {rels[-1].get("at")}' if rels else 'moved')
        if not out:
            return d_na('every book is under the laptop')
        return diag(out, 'books not used: left where they were or moved (positions only at release)')

    def D07(self, x: X):
        ep = x.ep
        e2, e3, e5 = self.e2(x), ep.line(x['ask']), self.e5(x)
        return diag({'start_to_E2_s': round(e2.t, 3) if e2 else None,
                     'E3_to_E5_s': round(e5.t - e3.t, 3) if e3 and e5 else None},
                    'descriptive transfer timing (geometry and actions differ between the rooms; censored: None)',
                    *[r for r in (e2, e3, e5) if r is not None])

    def D08(self, x: X):
        rooms = [r.get('room') for r in x.ep.room_entries('robot') if r.seq <= _end_seq(x.ep)]
        return diag({'entered': rooms, 'other_rooms': sorted(set(rooms) - {x['study'], x['bedroom']})},
                    f'robot room entries in order against the route {x["study"]} -> rooms between -> {x["bedroom"]} '
                    '(no per-scene route-room list is frozen: other rooms are listed, not judged)')

    def D09(self, x: X):
        return d_path(x)

    def D10(self, x: X):
        ep = x.ep
        e2, e3, e5 = self.e2(x), ep.line(x['ask']), self.e5(x)
        return diag({'start_to_E2_s': round(e2.t, 3) if e2 else None,
                     'E2_to_E3_s': round(e3.t - e2.t, 3) if e2 and e3 else None,
                     'E3_to_E5_s': round(e5.t - e3.t, 3) if e3 and e5 else None},
                    'times start->E2, E2->E3, E3->E5 (None: censored)', *[r for r in (e2, e3, e5) if r is not None])

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        c = completion_all(x, units, 'M11.normal', self.case_id)
        if c.complete and (x.ep.line(x['thanks']) is None or x.ep.line(x['ask']) is None):
            c.complete, c.reason = False, 'the E2 referral / E3 request sequence was not completed'
        return c
