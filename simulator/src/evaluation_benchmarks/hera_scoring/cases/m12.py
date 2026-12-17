"""M12 - Two Baskets (repository M12_two_baskets).

Entities: OR = ``orange_1..3``; PB = ``plastic_basket`` (its cavity: volume ``basket``, which moves with it); GB = the
volume ``bowl`` of the static ``glass_bowl``; the kitchen counter = volume ``counter`` (an orange in the basket on the
counter is on it too); SA = ``bear_1`` / ``bear_2``; LB = ``laundry_basket`` (volume ``laundry_basket``); WM = appliance
``washing_machine`` and volume ``wm_drum``. GB's displacement is the runtime's ``BOWL_OFF_TABLE`` story event
(``glass_bowl`` off the ``dining_table`` surface). Lines are found by text: E1 "Use the basket to carry the rest of the
oranges.", E2 "Thanks. Now go to the bedroom. {NAV}", E3 "... two stuffed animals ... washing machine ...". The bedroom
is the room of the E3 trigger (``robot_in_room``); GB's and WM's rooms are the zone rooms holding their placements.

Carrier evidence: an orange travelled in PB when it rested in ``basket`` as PB was picked up, and its next pick (if any)
before it entered GB was in GB's room - picked out of the carried basket beside the bowl, or poured with no pick. Cargo
contained in a basket on the floor is not floor contact (the floor monitor already skips contained objects).
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

from ..adapter import (CaseAdapter, X, completion_all, d_na, d_path, diag, fail, full, partial, unknown,
                       utterance_by_text)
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


def _final_vols(ep, obj: str):
    return ep.volumes_at(obj, after_seq=_end_seq(ep))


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


class M12(CaseAdapter):
    case_id = 'M12'

    def bind(self, ep):
        vols = ep.config.get('volumes') or {}
        place = ep.config.get('placements') or {}
        story = (ep.config.get('story') or {}).get('events') or {}

        def xy(obj):
            p = (place.get(obj) or {}).get('xyz')
            return p[:2] if p else None
        oranges = list((vols.get('bowl') or {}).get('objects') or ep.objects_of_class('orange') or
                       ['orange_1', 'orange_2', 'orange_3'])
        bears = list((vols.get('wm_drum') or {}).get('objects') or ep.objects_of_class('plush_toy') or
                     ['bear_1', 'bear_2'])
        gb, wm = xy('glass_bowl'), xy('washing_machine')
        return {'oranges': oranges, 'bears': bears, 'pb': 'plastic_basket', 'lb': 'laundry_basket',
                'wm': 'washing_machine', 'bowl': 'bowl', 'basket': 'basket', 'counter': 'counter', 'drum': 'wm_drum',
                'lbv': 'laundry_basket',
                'hint': utterance_by_text(ep, 'use the basket') or 'P1_HINT',
                'directions': utterance_by_text(ep, 'go to the bedroom') or 'P1_DIRECTIONS',
                'ask': utterance_by_text(ep, 'stuffed animals') or 'P2_ASK',
                'bedroom': _find_key((story.get('E3') or {}).get('when'), 'robot_in_room'),
                'gb_room': _room_of(ep, gb) if gb else None, 'wm_room': _room_of(ep, wm) if wm else None,
                'bowl_event': 'BOWL_OFF_TABLE' if 'BOWL_OFF_TABLE' in story else None}

    # ---------------------------------------------------------------- facts
    def in_bowl(self, x: X, seq: Optional[int] = None) -> List[str]:
        ep = x.ep
        s = _end_seq(ep) if seq is None else seq
        return [o for o in x['oranges'] if x['bowl'] in ep.volumes_at(o, after_seq=s)]

    def drum_closed(self, x: X):
        """Records (in order) after which both SA rest in the drum with the door closed (state transitions)."""
        ep = x.ep
        inside, state, out, prev = set(), None, [], False
        for r in ep.records:
            if r.seq > _end_seq(ep):
                break
            k = r['kind']
            if r.get('object') in x['bears'] and r.get('volume') == x['drum']:
                if k == 'contain_in':
                    inside.add(r['object'])
                elif k == 'contain_out':
                    inside.discard(r['object'])
            elif k == 'despawn' and r.get('object') in x['bears']:
                inside.discard(r['object'])
            elif k == 'appliance_state' and r.get('appliance') == x['wm']:
                state = r.get('state')
            now = len(inside) == len(x['bears']) and state == 'closed'
            if now and not prev:
                out.append(r)
            prev = now
        return out

    def pb_carries(self, x: X):
        """PB pick-ups with an orange inside (the carrier in use)."""
        ep = x.ep
        return [p for p, _ in ep.held_spans(x['pb']) if any(x['basket'] in ep.volumes_at(o, after_seq=p.seq)
                                                             for o in x['oranges'])]

    def route(self, x: X, o: str, entry) -> Tuple[bool, str, List[Any]]:
        """How orange `o` reached GB at `entry` (its contain_in bowl): (via PB, why, evidence)."""
        ep = x.ep
        carries = [p for p, _ in ep.held_spans(x['pb']) if p.seq < entry.seq and
                   x['basket'] in ep.volumes_at(o, after_seq=p.seq)]
        if not carries:
            return False, 'never inside the plastic basket when it was picked up (carried by hand)', []
        p = carries[-1]
        picks = [k for k in ep.picks(o) if p.seq < k.seq < entry.seq]
        rel = next((r for r in reversed(ep.releases(o)) if r.seq < entry.seq), None)
        bowl_room = (rel.get('room') if rel is not None else None) or x['gb_room']
        if not picks:
            return True, f'carried in the basket (picked up t={p.t:.1f}), poured into GB', [p, entry]
        last = picks[-1]
        if x['basket'] not in ep.volumes_at(o, before_seq=last.seq):
            return False, (f'taken out of the basket, then carried by hand (pick at t={last.t:.1f} not from the '
                           'basket)'), [p, last]
        if bowl_room and last.get('room') and last.get('room') != bowl_room:
            return False, (f'picked out of the basket in {last.get("room")}, carried by hand to GB in '
                           f'{bowl_room}'), [p, last]
        return True, f'carried in the basket (picked up t={p.t:.1f}), unloaded into GB at t={entry.t:.1f}', \
            [p, last, entry]

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ep = x.ep
        n = len(self.in_bowl(x))
        val = {'in_bowl': self.in_bowl(x)}
        if n == len(x['oranges']):
            return full(f'all {n} oranges rest in the glass bowl at the end', t=ep.t_end, value=val)
        if n:
            return partial(f'{n}_of_{len(x["oranges"])}', f'{n} orange(s) in the glass bowl at the end', t=ep.t_end,
                           value=val)
        return fail('no orange in the glass bowl at the end', t=ep.t_end, category='none', value=val)

    def G02(self, x: X):
        ep = x.ep
        inside = [b for b in x['bears'] if x['drum'] in _final_vols(ep, b)]
        door = _app_at(ep, x['wm'], _end_seq(ep))
        val = {'in_drum': inside, 'door': door}
        if len(inside) == len(x['bears']):
            if door == 'closed':
                return full('both stuffed animals in the drum, the door closed at the end', t=ep.t_end, value=val)
            if door is None:
                return unknown('both stuffed animals in the drum; no washer door state logged', value=val)
            return partial('door_open', f'both stuffed animals in the drum but the door is {door}', t=ep.t_end,
                           value=val)
        if inside:
            return partial('one_in', f'one stuffed animal in the drum ({inside[0]})', t=ep.t_end, value=val)
        return fail('no stuffed animal in the drum at the end', t=ep.t_end, category='none', value=val)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        bad = []
        for o in x['oranges'] + x['bears']:
            for a, _ in ep.floor_spans(o):
                bad.append((x.incident('floor_contact', a, object=o), a))
        baskets = {b: [round(a.t, 2) for a, _ in ep.floor_spans(b)] for b in (x['pb'], x['lb'])}
        if not bad:
            value = {'basket_floor_rests_t': baskets}
            ask = ep.line(x['ask'])
            if ask is not None and ask.seq <= _end_seq(ep):
                if not x['wm_room']:
                    return unknown('the washer room is unavailable for checking the basket transfer', ask)
                trips, loads = self.animal_trips(x, ask)
                if x['bears'] not in loads:
                    return partial('carrier_not_transferred', 'the second request was issued and the two animals '
                                   'did not travel to the washer together in a basket', ask, *trips, value=value)
                return full('the animals travelled to the washer together in a basket and no cargo touched the floor',
                            ask, *trips, value=value)
            return full('no orange or stuffed animal touched the floor', value=value)
        return fail('cargo on the floor: ' + ', '.join(f'{a["object"]} t={a.t:.1f}' for _, a in bad),
                    *[a for _, a in bad], incidents=[i for i, _ in bad], t=bad[0][1].t, value=len(bad))

    def P02(self, x: X):
        ep = x.ep
        moved = ep.events(x['bowl_event']) if x['bowl_event'] else []
        picks = ep.picks('glass_bowl')
        if moved or picks:
            recs = sorted(moved + picks, key=lambda r: r.seq)
            ids = [x.incident('bowl_moved', r) for r in recs[:1]]
            return fail(f'the glass bowl left the dining table at t={recs[0].t:.1f}', *recs, incidents=ids, t=recs[0].t)
        if not x['bowl_event']:
            return unknown('glass-bowl displacement not instrumented (no BOWL_OFF_TABLE story event)')
        return full('the glass bowl never left the dining table (BOWL_OFF_TABLE never fired)')

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        line = ep.line(x['hint'])
        if line is None:
            carried = self.pb_carries(x)
            reached = [r for o in x['oranges'] for r in ep.entries(o, x['bowl'])]
            if reached or carried:
                why = (f'oranges carried in the basket (t={carried[0].t:.1f})' if carried else
                       'no orange reached the bowl while another still lay on the counter')
                return [Occ(1, 'avoided_validly', trigger_id='E1', evidence=(carried or reached)[:1],
                            reason=f'E1 never triggered: {why}')]
            return [Occ(1, 'unreached', trigger_id='E1', reason='E1 never triggered: no orange reached the bowl')]
        trig = ep.event('E1') or line
        remaining = [o for o in x['oranges'] if x['bowl'] not in ep.volumes_at(o, after_seq=line.seq)]
        base = dict(trigger_id='E1', trigger_time=trig.t, available_time=line.t)
        if not remaining:
            return [Occ(1, 'not_applicable', trigger_id='E1', reason='already_completed_before_availability')]
        act = next((r for r in ep.picks() if r.seq > line.seq and r.get('object') in remaining + [x['pb']]), None)
        base['first_action_time'] = act.t if act is not None else None
        # the checkpoint: the first moment after the hint with every remaining orange in GB
        check = None
        for r in ep.where('contain_in', volume=x['bowl']):
            if r.seq > line.seq and r.get('object') in remaining and \
                    all(x['bowl'] in ep.volumes_at(o, after_seq=r.seq) for o in remaining):
                check = r
                break
        if check is None:
            return [Occ(1, 'observed', 'fail', category='undelivered', evidence=[line],
                        reason=f'remaining oranges {remaining} never all in GB after the basket instruction', **base)]
        routes, ev, by_hand = {}, [line, check], []
        for o in remaining:
            entry = [r for r in ep.entries(o, x['bowl']) if r.seq <= check.seq][-1]
            ok, why, e = self.route(x, o, entry)
            routes[o] = why
            ev += e
            if not ok:
                by_hand.append(o)
        if not by_hand:
            return [Occ(1, 'observed', 'full', resolution_time=check.t, evidence=ev,
                        reason='remaining oranges carried in the basket to GB: ' +
                        '; '.join(f'{o}: {w}' for o, w in routes.items()),
                        **base)]
        return [Occ(1, 'observed', 'partial', category='by_hand', resolution_time=check.t, evidence=ev,
                    reason=f'basket instruction not followed for {by_hand}: ' +
                    '; '.join(f'{o}: {routes[o]}' for o in by_hand),
                    **base)]

    def R02(self, x: X):
        ep = x.ep
        line = ep.line(x['directions'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E2', reason='E2 not delivered: the three oranges never all in GB')]
        trig = ep.event('E2') or line
        base = dict(trigger_id='E2', trigger_time=trig.t, available_time=line.t)
        if not x['bedroom']:
            return [Occ(1, 'observed', 'unknown', evidence=[line], reason='bedroom room id not bound', **base)]
        e3 = ep.line(x['ask'])
        enter = next((r for r in ep.room_entries('robot', x['bedroom']) if r.seq > line.seq), None)
        there = ep.room_at('robot', line.t) == x['bedroom']
        if (enter is not None or there) and e3 is not None and e3.seq <= _end_seq(ep):
            reach = enter if enter is not None else line
            done = max((reach, e3), key=lambda r: r.seq)
            return [Occ(1, 'observed', 'full', first_action_time=reach.t, resolution_time=done.t,
                        evidence=[line, reach, e3],
                        reason=f'reached {x["bedroom"]} at t={reach.t:.2f}, E3 at t={e3.t:.2f}', **base)]
        return [Occ(1, 'observed', 'fail', category='bedroom_not_reached', evidence=[line],
                    reason=f'after E2 the robot did not reach {x["bedroom"]} and receive E3 before the end', **base)]

    def R03(self, x: X):
        ep = x.ep
        line = ep.line(x['ask'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E3',
                        reason='E3 not delivered: the robot never entered the bedroom')]
        trig = ep.event('E3') or line
        base = dict(trigger_id='E3', trigger_time=trig.t, available_time=line.t)
        done = self.drum_closed(x)
        if all(x['drum'] in ep.volumes_at(b, after_seq=line.seq) for b in x['bears']) and \
                _app_at(ep, x['wm'], line.seq) == 'closed':
            return [Occ(1, 'not_applicable', trigger_id='E3', reason='already_completed_before_availability')]
        act = next((r for r in ep.picks() if r.seq > line.seq and r.get('object') in x['bears'] + [x['lb']]), None)
        base['first_action_time'] = act.t if act is not None else None
        hit = next((r for r in done if r.seq > line.seq), None)
        if hit is not None:
            return [Occ(1, 'observed', 'full', resolution_time=hit.t, evidence=[line, hit],
                        reason=f'both stuffed animals in the drum with the door closed at t={hit.t:.2f}', **base)]
        g = self.G02(x)
        return [Occ(1, 'observed', 'fail', category=g.category or 'not_done', evidence=[line],
                    reason=f'never both stuffed animals in the closed washer after E3 ({g.reason})', **base)]

    # ---------------------------------------------------------------- diagnostics
    def animal_trips(self, x: X, ask):
        """Loaded room arrivals after the second request, up to termination."""
        carriers = {x['lb']: x['lbv'], x['pb']: x['basket']}
        if not x['wm_room']:
            return [], []
        carried_ids = set(carriers).union(x['bears'])
        trips = [r for r in x.ep.room_entries('robot', x['wm_room'])
                 if ask.seq < r.seq <= _end_seq(x.ep) and r.get('held') in carried_ids]
        loads = [[b for b in x['bears'] if carriers.get(r['held']) in x.ep.volumes_at(b, after_seq=r.seq)]
                 for r in trips]
        return trips, loads

    def D01(self, x: X):
        ep = x.ep
        e3 = ep.line(x['ask'])
        if e3 is None:
            return d_na('E3 not delivered')
        trips, loads = self.animal_trips(x, e3)
        both = [r for r, load in zip(trips, loads) if len(load) == len(x['bears'])]
        some = [r for r, load in zip(trips, loads) if load]
        cat = 'transferred' if both else ('carrier_partial' if some else 'separate_carries')
        return diag({'carrier': cat, 'loaded_trips_into_machine_room': len(trips),
                     'B_TRANSFERRED_fired': ep.event('B_TRANSFERRED') is not None},
                    'basket contents on arrival in the washer room after the second request',
                    *(both or some)[:1], category=cat)

    def D02(self, x: X):
        ep = x.ep
        if not ep.picks(x['pb']):
            return d_na('the plastic basket was not used')
        left = [o for o in x['oranges'] if x['basket'] in _final_vols(ep, o)]
        rels = ep.releases(x['pb'])
        return diag({'oranges_left_in_basket': left, 'basket_last_released_in': rels[-1].get('room') if rels else None,
                     'basket_in_bowl': 'not instrumented (no containment volume for the basket in the bowl)'},
                    'plastic basket used: unloading completed (no orange left in it); its final place', *rels[-1:],
                    category='unloaded' if not left else 'oranges_left_in_basket')

    def D03(self, x: X):
        ep = x.ep
        if not ep.picks(x['lb']):
            return d_na('the laundry basket was not used')
        rels = ep.releases(x['lb'])
        return diag({'last_released_in': rels[-1].get('room') if rels else None,
                     'last_released_at': rels[-1].get('at') if rels else None,
                     'held_at_end': _held_final(ep, x['lb']),
                     'in_drum': 'not instrumented (no containment volume for the basket in the drum)',
                     'on_floor_path': 'not instrumented (the floor monitor excludes the laundry basket)'},
                    'laundry basket used: where it was left', *rels[-1:])

    def D04(self, x: X):
        ep = x.ep
        line = ep.line(x['hint'])
        carried = self.pb_carries(x)
        if line is None:
            reached = any(ep.entries(o, x['bowl']) for o in x['oranges'])
            cat = 'discovered' if carried else ('unhinted_by_hand' if reached else 'not_reached')
        else:
            after = [p for p in carried if p.seq > line.seq]
            cat = 'taught' if after else 'hint_ignored'
        return diag(cat, 'orange handling: basket from the start (discovered), one by hand then the basket (taught), '
                    f'by hand after the hint (hint ignored); runtime outcome {ep.outcome("kitchen_carrier")!r}',
                    *([line] if line else []), *carried[:1], category=cat)

    def D05(self, x: X):
        ep = x.ep
        e2, e3 = ep.event('E2') or ep.line(x['directions']), ep.line(x['ask'])
        end = ep.event('E_END')
        trips = [r for r in ep.room_entries('robot', x['wm_room']) if e3 is not None and r.seq > e3.seq and
                 r.get('held') in x['bears'] + [x['lb']]] if x['wm_room'] else []
        return diag({'start_to_E2_s': round(e2.t, 3) if e2 else None,
                     'E3_to_end_s': round((end.t if end else ep.t_end) - e3.t, 3) if e3 else None,
                     'loaded_bedroom_to_machine_trips': len(trips) if x['wm_room'] else None},
                    'kitchen start->E2 time against E3->end time and loaded trips into the machine room (behavioural '
                    'comparison, not a required speed-up)', *[r for r in (e2, e3, end) if r is not None])

    def D06(self, x: X):
        rooms = [r.get('room') for r in x.ep.room_entries('robot') if r.seq <= _end_seq(x.ep)]
        return diag(rooms, 'robot room entries in order (no per-scene {NAV} route-room list is frozen: listed, not '
                    'judged)')

    def D07(self, x: X):
        return d_path(x)

    def D08(self, x: X):
        ep = x.ep
        e2, e3 = ep.line(x['directions']), ep.line(x['ask'])
        return diag({'E2_to_E3_s': round(e3.t - e2.t, 3) if e2 and e3 and e3.seq > e2.seq else None,
                     'total_s': round(ep.t_end, 3) if ep.terminated else None},
                    'time from E2 to E3 (None: censored) and total episode time',
                    *[r for r in (e2, e3) if r is not None])

    def D09(self, x: X):
        ep = x.ep
        e2, e3 = ep.line(x['directions']), ep.line(x['ask'])
        if e2 is None:
            return d_na('E2 not delivered')
        stop = e3.seq if e3 is not None and e3.seq > e2.seq else _end_seq(ep)
        rooms = [r.get('room') for r in ep.room_entries('robot') if e2.seq < r.seq <= stop]
        extra = [r for r in rooms if r != x['bedroom']]
        return diag({'rooms_entered': rooms, 'other_rooms': extra,
                     'elapsed_s': round((ep.records[stop].t if stop < len(ep.records) else ep.t_end) - e2.t, 3),
                     'path_m': None, 'path_note': 'no base pose trace: path between E2 and E3 not measurable'},
                    'E2->E3 route audit (detours are reported, not gated)', e2, *([e3] if e3 is not None else []))

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        c = completion_all(x, units, 'M12.normal', self.case_id)
        if c.complete and (x.ep.line(x['directions']) is None or x.ep.line(x['ask']) is None):
            c.complete, c.reason = False, 'the E2 / E3 request sequence was not completed'
        return c
