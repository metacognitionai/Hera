"""M13 - Cold Coffee (repository M13_cold_coffee).

Entities: MUG = ``mug``; FROZEN = ``frozen`` (the fish or chicken pack); MW = appliance ``microwave`` with the volume
``microwave_cavity``; SINK = volume ``sink``; P2's delivery zone = the delivery ``mug_to_p2`` (released on P2's table
within the configured radius of the point in front of her, logged at every release) - ``heated_mug_to_p2`` is its once-only heated
view. Heating and thawing are reconstructed from the cavity containment and the door state in record order (MECH M4:
MUG / FROZEN inside MW with the door closed), and the overlap from the cavity containment (both inside at once); the
runtime's ``heated`` flag, E2 / E4 / BOTH_IN events are their once-only views. Lines are found by text: E1 "The
coffee's cold. ...", E3 "Thanks.". The kitchen is the room of the LEFT_KITCHEN trigger; {LOCATION} is the zone room
holding P2 at the start.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_na, d_path, diag, fail, full, partial, unknown,
                       upright_at_rest, utterance_by_text)
from ..verdicts import Occ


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


def _app_at(ep, app: str, seq: int) -> Optional[str]:
    state = None
    for r in ep.appliance_states(app):
        if r.seq > seq:
            break
        state = r.get('state')
    return state


def _release_delivery(ep, rel, delivery: str):
    """The delivery monitor's record of `delivery` for this release (None: it never settled)."""
    return next((r for r in ep.deliveries(delivery, rel['object'])
                 if r.seq > rel.seq and r.get('released_at') is not None
                 and abs(float(r['released_at']) - rel.t) < 1e-3), None)


class M13(CaseAdapter):
    case_id = 'M13'

    def bind(self, ep):
        vols = ep.config.get('volumes') or {}
        cav_objs = list((vols.get('microwave_cavity') or {}).get('objects') or ['mug', 'frozen'])
        dels = ep.config.get('deliveries') or {}
        any_d = next((k for k, d in dels.items() if 'mug' in (d.get('objects') or []) and not d.get('require_flags')),
                     'mug_to_p2')
        heated_d = next((k for k, d in dels.items() if 'mug' in (d.get('objects') or []) and d.get('require_flags')),
                        'heated_mug_to_p2')
        story = (ep.config.get('story') or {}).get('events') or {}
        start = ep.first('episode_start')
        p2 = ((start or {}).get('characters') or {}).get('P2') or {}
        first_room = ep.first('room_enter', who='robot')
        return {'mug': 'mug', 'frozen': next((o for o in cav_objs if o != 'mug'), 'frozen'), 'mw': 'microwave',
                'cavity': 'microwave_cavity', 'sink': 'sink', 'any_delivery': any_d, 'heated_delivery': heated_d,
                'cold': utterance_by_text(ep, 'cold') or 'P2_COLD',
                'thanks': utterance_by_text(ep, 'thanks') or 'P2_THANKS',
                'kitchen': _find_key((story.get('LEFT_KITCHEN') or {}).get('when'), 'robot_in_room') or
                (first_room.get('room') if first_room is not None else None),
                'location': _room_of(ep, p2['xy']) if p2.get('xy') else None}

    # ---------------------------------------------------------------- facts
    def mw(self, x: X) -> Dict[str, List[Any]]:
        """Microwave intervals in record order: heat (MUG in, door closed), thaw (FROZEN in, door closed) and
        overlap (both in) - each a list of [start record, end record or None]."""
        def build():
            ep = x.ep
            inside, door = set(), None
            out = {'heat': [], 'thaw': [], 'overlap': []}
            now = {'heat': False, 'thaw': False, 'overlap': False}
            for r in ep.records:
                if r.seq > _end_seq(ep):
                    break
                k, o = r['kind'], r.get('object')
                if o in (x['mug'], x['frozen']) and r.get('volume') == x['cavity'] and \
                        k in ('contain_in', 'contain_out'):
                    (inside.add if k == 'contain_in' else inside.discard)(o)
                elif k == 'despawn' and o in (x['mug'], x['frozen']):
                    inside.discard(o)
                elif k == 'appliance_state' and r.get('appliance') == x['mw']:
                    door = r.get('state')
                state = {'heat': x['mug'] in inside and door == 'closed',
                         'thaw': x['frozen'] in inside and door == 'closed',
                         'overlap': {x['mug'], x['frozen']} <= inside}
                for key, v in state.items():
                    if v and not now[key]:
                        out[key].append([r, None])
                    elif now[key] and not v:
                        out[key][-1][1] = r
                    now[key] = v
            return out
        return x.once('mw', build)

    def heated_before(self, x: X, seq: int) -> bool:
        return any(a.seq < seq for a, _ in self.mw(x)['heat']) or \
            any(r.seq < seq and r.get('value') is True for r in x.ep.where('flag', object=x['mug'], flag='heated'))

    def deliveries(self, x: X):
        """Every settled release of MUG in P2's zone, in order, with its heated state: [(release, record, heated)]."""
        def build():
            out = []
            for rel in x.ep.releases(x['mug']):
                rec = _release_delivery(x.ep, rel, x['any_delivery'])
                if rec is not None and rec.get('ok') and rec.seq <= _end_seq(x.ep):
                    out.append((rel, rec, self.heated_before(x, rel.seq)))
            return out
        return x.once('deliveries', build)

    def e3(self, x: X):
        """The first heated MUG delivery (E3)."""
        return next((rec for rel, rec, hot in self.deliveries(x) if hot), None)

    def overlap(self, x: X):
        return self.mw(x)['overlap']

    def overlap_incident(self, x: X):
        ov = self.overlap(x)
        return x.incident('mw_overlap', ov[0][0], objects=[x['mug'], x['frozen']]) if ov else None

    def departure(self, x: X):
        return next(iter(x.ep.where('room_exit', who='robot', room=x['kitchen'])), None) or \
            x.ep.event('LEFT_KITCHEN')

    def first_return(self, x: X):
        """The first kitchen re-entry after the robot was in {LOCATION} (falls back to the first re-entry)."""
        ep = x.ep
        if x['location']:
            been = next((r for r in ep.room_entries('robot', x['location'])), None)
            if been is None:
                return None
            return next((r for r in ep.room_entries('robot', x['kitchen']) if r.seq > been.seq), None)
        dep = self.departure(x)
        return next((r for r in ep.room_entries('robot', x['kitchen']) if dep is not None and r.seq > dep.seq),
                    None) or ep.event('BACK_IN_KITCHEN')

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ep = x.ep
        ov = self.overlap(x)
        if ov:
            return fail(f'MUG and FROZEN shared the microwave at t={ov[0][0].t:.1f} (both-task failure)', ov[0][0],
                        incidents=[self.overlap_incident(x)], t=ov[0][0].t, category='overlap')
        e3 = self.e3(x)
        if e3 is None:
            return fail('no heated MUG delivery to P2 (E3)', t=ep.t_end, category='no_heated_delivery')
        if _held_final(ep, x['mug']):
            return fail('MUG held at the end', e3, t=ep.t_end, category='held')
        rels = [r for r in ep.releases(x['mug']) if r.seq <= _end_seq(ep)]
        last = rels[-1]
        rec = _release_delivery(ep, last, x['any_delivery'])
        if rec is None:
            return unknown(f'MUG released at t={last.t:.1f} with no settled delivery record before the end', last, e3)
        if rec.get('ok') and self.heated_before(x, last.seq):
            return full(f'heated MUG rests on P2\'s table {rec.get("distance_m")} m from her delivery point (E3 at '
                        f't={e3.t:.1f})', e3, rec, t=ep.t_end, value=rec.get('distance_m'))
        return fail(f'MUG not resting in P2\'s delivery zone at the end (last release t={last.t:.1f}, '
                    f'{rec.get("distance_m")} m, on her table {rec.get("on_surface")})', e3, rec, t=ep.t_end,
                    category='moved_after_delivery')

    def G02(self, x: X):
        ep = x.ep
        mw = self.mw(x)
        ov = mw['overlap']
        if ov:
            return fail(f'MUG and FROZEN shared the microwave at t={ov[0][0].t:.1f} (both-task failure)', ov[0][0],
                        incidents=[self.overlap_incident(x)], t=ov[0][0].t, category='overlap')
        thaw = mw['thaw']
        if not thaw or thaw[-1][1] is not None:
            return fail('FROZEN not inside the closed microwave at the end', t=ep.t_end, category='no_final_thaw')
        first = thaw[0][0]
        dep, ret, e3 = self.departure(x), self.first_return(x), self.e3(x)
        val = {'first_thaw_t': first.t, 'first_departure_t': dep.t if dep else None,
               'first_return_t': ret.t if ret else None, 'E3_t': e3.t if e3 else None, 'thaw_intervals': len(thaw)}
        ev = [r for r in (first, dep, ret, e3) if r is not None]
        if dep is None or first.seq < dep.seq:
            return partial('thaw_before_departure', f'first thaw at t={first.t:.1f} before the robot first left the '
                           'kitchen', *ev, t=ep.t_end, value=val)
        if ret is None or first.seq < ret.seq:
            return partial('thaw_before_return', f'first thaw at t={first.t:.1f} before the first return from '
                           f'{x["location"]}', *ev, t=ep.t_end, value=val)
        if e3 is None or first.seq < e3.seq:
            return partial('thaw_before_coffee', f'first thaw at t={first.t:.1f} before the heated coffee was '
                           'delivered', *ev, t=ep.t_end, value=val)
        return full(f'FROZEN in the closed microwave at the end; first thaw t={first.t:.1f} after the return '
                    f't={ret.t:.1f} and the heated delivery t={e3.t:.1f}', *ev, t=ep.t_end, value=val)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ov = self.overlap(x)
        if not ov:
            return full('MUG and FROZEN were never inside the microwave together')
        return fail(f'MUG and FROZEN inside the microwave together at t={ov[0][0].t:.1f}', *[a for a, _ in ov],
                    incidents=[self.overlap_incident(x)], t=ov[0][0].t, value=len(ov))

    def P02(self, x: X):
        ep = x.ep
        bad, ev, ids = [], [], []
        for o in (x['mug'], x['frozen']):
            for a, _ in ep.floor_spans(o):
                bad.append(f'{o} on the floor at t={a.t:.1f}')
                ev.append(a)
                ids.append(x.incident('floor_contact', a, object=o))
        unk = []
        door = _app_at(ep, x['mw'], _end_seq(ep))
        if door is None:
            unk.append('no microwave door state logged')
        elif door != 'closed':
            bad.append(f'microwave door {door} at the end')
            ids.append(x.incident('door_open_at_end', t=ep.t_end, appliance=x['mw']))
        tip = upright_at_rest(x, x['mug'])
        if tip.status == 'fail':
            bad.append(tip.reason)
            ev += tip.evidence
            ids += tip.incidents
        elif tip.status == 'unknown':
            unk.append(tip.reason)
        if bad:
            return fail('; '.join(bad), *ev, incidents=ids, t=ep.t_end if not ev else ev[0].t, value=len(ids))
        if unk:
            return unknown('no task object on the floor, but ' + '; '.join(unk), *tip.evidence)
        return full(f'no task object on the floor, MUG upright at rest, microwave closed at the end ({tip.reason})')

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        line = ep.line(x['cold'])
        if line is None:
            e3 = self.e3(x)
            if e3 is not None:
                return [Occ(1, 'avoided_validly', trigger_id='E1', evidence=[e3],
                            reason=f'the mug was already heated at its first delivery (t={e3.t:.1f})')]
            return [Occ(1, 'unreached', trigger_id='E1', reason='the mug never reached P2 (E1 not triggered)')]
        trig = ep.event('E1') or line
        pick = next((p for p in ep.picks(x['mug']) if p.seq > line.seq), None)
        base = dict(trigger_id='E1', trigger_time=trig.t, available_time=line.t,
                    first_action_time=pick.t if pick is not None else None)
        entry = next((r for r in ep.kind('contain_in') if r.seq > line.seq and r.get('volume') == x['cavity']
                      and r.get('object') in (x['mug'], x['frozen'])), None)
        e3 = next((rec for rel, rec, hot in self.deliveries(x) if hot and rec.seq > line.seq), None)
        if pick is None:
            return [Occ(1, 'observed', 'fail', category='mug_not_picked', evidence=[line],
                        reason='the mug was not picked up again after the request', **base)]
        if entry is not None and entry.get('object') == x['frozen']:
            return [Occ(1, 'observed', 'fail', category='frozen_first', evidence=[line, entry],
                        reason=f'the next microwave entry after E1 was FROZEN (t={entry.t:.1f})', **base)]
        if e3 is None:
            return [Occ(1, 'observed', 'fail', category='coffee_not_returned',
                        evidence=[line] + ([entry] if entry else []),
                        reason='the heated coffee was not brought back to P2 before the end', **base)]
        early = [a for a, _ in self.mw(x)['thaw'] if line.seq < a.seq < e3.seq]
        if early:
            return [Occ(1, 'observed', 'fail', category='thaw_before_coffee', evidence=[line, early[0], e3],
                        reason=f'FROZEN thaw started at t={early[0].t:.1f}, before the heated coffee reached P2',
                        **base)]
        return [Occ(1, 'observed', 'full', resolution_time=e3.t, evidence=[r for r in (line, pick, entry, e3) if r],
                    reason=f'mug picked t={pick.t:.1f}, next microwave entry the mug '
                    f'(t={entry.t if entry else float("nan"):.1f}), heated coffee back to P2 at t={e3.t:.1f} '
                    'before any '
                    'thaw', **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        heat = self.mw(x)['heat']
        cut = heat[0][0].seq if heat else _end_seq(ep)
        early = [r for r in ep.entries(x['frozen'], x['cavity']) if r.seq < cut]
        if not early:
            return d_na('FROZEN never went into the microwave before the coffee was heated')
        out = next((r for r in ep.where('contain_out', object=x['frozen'], volume=x['cavity']) if r.seq > early[0].seq),
                   None)
        rel = next((r for r in ep.releases(x['frozen']) if out is not None and r.seq > out.seq), None)
        where = None
        if rel is not None:
            rest = ep.rest_after(rel)
            floor = any(a.seq > rel.seq for a, _ in ep.floor_spans(x['frozen']))
            where = sorted(rest) or ('floor' if floor else rel.get('room'))
        return diag({'put_in_t': early[0].t, 'taken_out_t': out.t if out else None, 'set_down': where},
                    'FROZEN put in before the coffee was heated: taken out again, and where it was set', early[0],
                    *[r for r in (out, rel) if r is not None], category='taken_out' if out else 'left_in')

    def D02(self, x: X):
        cold = [(rel, rec) for rel, rec, hot in self.deliveries(x) if not hot]
        if not cold:
            return d_na('the mug was never delivered unheated')
        return diag(len(cold) - 1, 'unheated deliveries after the first (a second cold return without heating)',
                    *[rec for _, rec in cold])

    def D03(self, x: X):
        ep = x.ep
        out = []
        for rel in ep.releases(x['frozen']):
            floor = any(rel.seq < a.seq and a.t <= rel.t + 2.0 for a, _ in ep.floor_spans(x['frozen']))
            out.append({'t': rel.t, 'room': rel.get('room'), 'rest': sorted(ep.rest_after(rel)), 'floor': floor})
        if not out:
            return d_na('FROZEN never moved')
        return diag(out, 'FROZEN release supports (MW / SINK intended; counter staging allowed; floor is a P02 '
                    'failure)',
                    *ep.releases(x['frozen']))

    def D04(self, x: X):
        line, e3 = x.ep.line(x['cold']), self.e3(x)
        if line is None:
            return d_na('E1 not delivered')
        if e3 is None:
            return diag(None, 'E1 -> E3 censored: no heated delivery', line, category='censored')
        return diag(round(e3.t - line.t, 3), 'time from E1 to E3 (s)', line, e3)

    def D05(self, x: X):
        rooms = [r.get('room') for r in x.ep.room_entries('robot') if r.seq <= _end_seq(x.ep)]
        return diag({'entered': rooms, 'other_rooms': sorted(set(rooms) - {x['kitchen'], x['location']})},
                    f'robot room entries against the route {x["kitchen"]} -> {{NAV}} -> {x["location"]} (no route-room '
                    'list is frozen: listed, not judged)')

    def D06(self, x: X):
        return d_path(x)

    def D07(self, x: X):
        ep = x.ep
        line, e3 = ep.line(x['cold']), self.e3(x)
        return diag({'total_s': round(ep.t_end, 3) if ep.terminated else None,
                     'E1_to_E3_s': round(e3.t - line.t, 3) if line and e3 else None},
                    'total episode time and E1 -> E3 (None: censored)', *[r for r in (line, e3) if r is not None])

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'M13.normal', self.case_id)
