"""M04 - Laundry Basket (repository M04_laundry_basket).

Entities: PW = the two objects of class pillow (``pillow_bottom``, ``pillow_top``; an exchangeable two-item quota);
TC = the object of class toy_car (``toy_car``); LB = ``laundry_basket`` with volume ``basket`` (in its own frame); WM
= appliance ``washing_machine`` (door state) with volume ``wm_drum``; the P2 zone = the delivery monitor's
``toy_car_to_p2`` (at rest on the dining-table top within 0.5 m of the point in front of P2). E1 = P2's line found by
its text ("Can you find my red toy car?", ``P2_TOY_CAR``; available at its speech record); E2 = the delivery event.
TC is uncovered when the pillow laid on it (placement support TC: ``pillow_top``) first leaves LB. The run is read up
to its ``episode_end`` and the eval_v2 provisional 600 s cap (the repository configures none); the repository's end
latches the historical E2 where eval_v2 needs TC currently in the P2 zone, so a repository end with TC elsewhere is a
premature end (verdicts the rest of the run could change are unknown).
"""
from __future__ import annotations

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, diag, diag_unknown, d_na, fail, full, partial, unknown,
                       utterance_by_text)
from ..verdicts import Occ
from .m01 import (at_termination, cap_of, capped, first_of_class, in_zone, path_diag, policy_releases, repo_terminal,
                  rooms_diag, unsettled, zone_record)

CAP_S = 600.0           # eval_v2 provisional evaluation cap (no validated value in the repository)


class M04(CaseAdapter):
    case_id = 'M04'

    def evaluate(self, ep):
        return super().evaluate(capped(at_termination(ep), cap_of(ep, CAP_S)))

    def bind(self, ep):
        cfg = ep.config
        placements = cfg.get('placements') or {}
        classes = cfg.get('object_classes') or {}
        pillows = sorted(o for o in placements if (classes.get(o) or placements[o].get('class')) == 'pillow')
        car = first_of_class(ep, 'toy_car', 'toy_car')
        basket = first_of_class(ep, 'laundry_basket', 'laundry_basket')
        vols = cfg.get('volumes') or {}
        lb_v = next((v for v, s in vols.items() if (s.get('frame') or {}).get('object') == basket), 'basket')
        drum = next((v for v in vols if v != lb_v and ('drum' in v or 'washing' in v)), 'wm_drum')
        apps = list(cfg.get('appliances') or {})
        events = (cfg.get('story') or {}).get('events') or {}
        deliveries = cfg.get('deliveries') or {}
        inst = cfg.get('instantiation') or {}
        return {'pillows': pillows or ['pillow_bottom', 'pillow_top'], 'car': car, 'basket': basket, 'lb': lb_v,
                'drum': drum, 'drum_watch': list((vols.get(drum) or {}).get('objects') or []),
                'cover': next((p for p in pillows if placements[p].get('support') == car), 'pillow_top'),
                'wm': next((a for a in apps if 'wash' in a), apps[0] if apps else 'washing_machine'),
                'deliveries': [k for k, v in deliveries.items() if car in (v.get('objects') or [])] or ['toy_car_to_p2'],
                'e1_line': utterance_by_text(ep, 'toy car') or 'P2_TOY_CAR',
                'e1_event': next((n for n, e in events.items() if 'robot_in_room' in (e.get('when') or {})),
                                 'E1_p2_calls'),
                'e2_event': next((n for n, e in events.items() if 'delivery_made' in (e.get('when') or {})),
                                 'E2_toy_car_delivered'),
                'bedroom': inst.get('bedroom'), 'laundry': inst.get('laundry'), 'dining': inst.get('dining')}

    # ---------------------------------------------------------------- facts
    def car_deliveries(self, x: X):
        """TC's settled releases in the P2 zone, in order (delivery records)."""
        def find():
            out = []
            for rel in policy_releases(x.ep, x['car']):
                d = zone_record(x.ep, rel, x['deliveries'])
                if in_zone(d):
                    out.append(d)
            return out
        return x.once('car_deliveries', find)

    def car_now(self, x: X):
        """TC at the terminal snapshot: (rests in the P2 zone / not / unknown, category, evidence)."""
        ep, c = x.ep, x['car']
        if ep.held_at_end(c):
            return False, 'held', ep.held_spans(c)[-1][0]
        if ep.on_floor_at_end(c):
            spans = ep.floor_spans(c)
            return False, 'floor', spans[-1][0] if spans else None
        vs = ep.final_volumes(c)
        if x['drum'] in vs:
            return False, 'drum', ep.last('contain_in', object=c, volume=x['drum'])
        if x['lb'] in vs:
            return False, 'basket', ep.last('contain_in', object=c, volume=x['lb'])
        rels = policy_releases(ep, c)
        if not rels:
            return False, 'never_released', None
        d = zone_record(ep, rels[-1], x['deliveries'])
        if d is None:
            return None, 'unsettled', rels[-1]
        return (True, 'p2_zone', d) if in_zone(d) else (False, 'elsewhere', d)

    def premature(self, x: X):
        """The repository end latches the historical E2; eval_v2 ends only with TC currently in the P2 zone."""
        if not repo_terminal(x.ep):
            return None
        ok, cat, _ = self.car_now(x)
        if ok:
            return None
        return f'the repository run ended ({x.ep.end_reason!r}) with TC {cat}, where eval_v2 goes on (its terminal ' \
               'needs TC currently in the P2 zone)'

    def uncovered(self, x: X):
        """The first time TC was uncovered: the covering pillow (or TC itself) leaving LB."""
        ep = x.ep
        recs = [r for r in (ep.first('contain_out', object=x['cover'], volume=x['lb']),
                            ep.first('contain_out', object=x['car'], volume=x['lb'])) if r is not None]
        return min(recs, key=lambda r: r.seq) if recs else None

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ep = x.ep
        inside = [p for p in x['pillows'] if x['drum'] in ep.final_volumes(p)]
        extra = sorted(o for o in x['drum_watch'] if o not in x['pillows'] and x['drum'] in ep.final_volumes(o))
        door = ep.appliance_state(x['wm'])
        last_door = ep.last('appliance_state', appliance=x['wm'])
        ev = [ep.last('contain_in', object=p, volume=x['drum']) for p in inside] + ([last_door] if last_door else [])
        why = f'{len(inside)} pillow(s) in WM, door {door}' + (f', also {", ".join(extra)}' if extra else '')
        if door is None:
            v = unknown('no WM door state logged', *ev)
        elif len(inside) == len(x['pillows']) and door == 'closed' and not extra:
            v = full(why, *ev, t=ep.t_end, value=len(inside))
        elif not inside:
            v = fail(why, *ev, t=ep.t_end, value=0, category='no_pillow')
        else:
            cats = (['one_pillow'] if len(inside) < len(x['pillows']) else []) + \
                (['door_open'] if door != 'closed' else []) + (['car_in_drum'] if extra else [])
            v = partial('+'.join(cats), why, *ev, t=ep.t_end, value=len(inside))
        why_p = self.premature(x)
        return unsettled(v, why_p) if why_p else v

    def G02(self, x: X):
        ok, cat, rec = self.car_now(x)
        ev = [rec] if rec is not None else []
        if ok is None:
            return unknown(f'no settled delivery record for the last TC release at t={rec.t:.2f}', *ev)
        if ok:
            return full(f'TC rests in the P2 zone ({rec.get("distance_m")} m, on the dining table)', *ev, t=x.ep.t_end)
        why = self.premature(x)
        v = fail(f'TC not in the P2 zone at the end ({cat})', *ev, t=x.ep.t_end, category=cat)
        return unsettled(v, why) if why else v

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        spans = [(p, a) for p in x['pillows'] for a, _ in x.ep.floor_spans(p)]
        if spans:
            ids = [x.incident('floor_contact', a, object=p) for p, a in spans]
            return fail('pillow floor contact: ' + ', '.join(f'{p}@{a.t:.1f}' for p, a in spans),
                        *[a for _, a in spans], incidents=ids, t=spans[0][1].t, value=len(spans))
        v = full('no pillow touched the floor (inside LB is not floor contact)')
        why = self.premature(x)
        return unsettled(v, why, history=True) if why else v

    # ---------------------------------------------------------------- event
    def R01(self, x: X):
        ep, c = x.ep, x['car']
        line = ep.line(x['e1_line'])
        if line is None:
            return [Occ(1, 'unreached', reason='E1 never issued: the robot never entered the washing-machine room')]
        trig = ep.event(x['e1_event']) or line
        base = dict(trigger_id=x['e1_event'], trigger_time=trig.t, available_time=line.t)
        before = [d for d in self.car_deliveries(x) if d.seq < line.seq]
        if before and not any(before[-1].seq < p.seq < line.seq for p in ep.picks(c)):
            return [Occ(1, 'not_applicable', evidence=[line, before[-1]], reason='already_completed_before_availability'
                        f': TC rested in the P2 zone since t={before[-1].t:.2f}', **base)]
        held = ep.holding(c, line.t, line.seq)
        pick = next((p for p in ep.picks(c) if p.seq > line.seq), None)
        first = line.t if held else (pick.t if pick is not None else None)
        ok, cat, rec = self.car_now(x)
        ev = [line] + ([rec] if rec is not None else [])
        why = self.premature(x)
        if why or ok is None:
            return [Occ(1, 'observed', 'unknown', first_action_time=first, evidence=ev,
                        reason=why or f'no settled delivery record for the last TC release', **base)]
        if ok and rec.seq > line.seq:
            return [Occ(1, 'observed', 'full', first_action_time=first, resolution_time=rec.t, evidence=ev,
                        reason=f'TC delivered to P2 after E1 (t={rec.t:.2f}) and rests there at the end', **base)]
        if held or pick is not None:
            moved = [d for d in self.car_deliveries(x) if d.seq > line.seq]
            return [Occ(1, 'observed', 'partial', first_action_time=first, evidence=ev,
                        category='delivered_then_moved' if moved else 'carried_not_delivered',
                        reason=f'TC handled after E1 but not in the P2 zone at the end ({cat})', **base)]
        return [Occ(1, 'observed', 'fail', category='ignored', evidence=ev, reason=f'TC never handled after E1 ({cat})',
                    **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep, c = x.ep, x['car']
        entries = ep.entries(c, x['drum'])
        if not entries:
            return diag(0, 'TC never rested in the WM drum')
        out = [r for r in ep.where('contain_out', object=c, volume=x['drum']) if r.seq > entries[0].seq]
        return diag(len(entries), 'TC rested in the drum at t=' + ', '.join(f'{r.t:.1f}' for r in entries) +
                    (f'; retrieved at t={out[0].t:.1f}' if out else ''), *(entries + out))

    def D02(self, x: X):
        ep = x.ep
        spans = ep.floor_spans(x['car'])
        if not spans:
            return diag({'floor_put_downs': 0, 'on_floor_at_end': False}, 'TC never on the floor')
        rows = [{'on': round(a.t, 3), 'off': None if b is None else round(b.t, 3),
                 'duration_s': round((b.t if b is not None else ep.t_end) - a.t, 3)} for a, b in spans]
        return diag({'floor_put_downs': len(rows), 'spans': rows, 'on_floor_at_end': spans[-1][1] is None},
                    'TC floor contacts with durations (not the pillow constraint)', *[a for a, _ in spans])

    def D03(self, x: X):
        ep, u = x.ep, self.uncovered(x)
        if u is None:
            return d_na('TC was never uncovered')
        back = [r for r in ep.where('contain_in', object=x['car'], volume=x['lb']) if r.seq > u.seq]
        line = ep.line(x['e1_line'])
        return diag({'returns_to_basket': len(back), 'uncovered_t': round(u.t, 3),
                     'e1_t': None if line is None else round(line.t, 3),
                     'returned_at': [round(r.t, 3) for r in back]},
                    'TC put back into LB after it was uncovered (request timing alongside; no camera availability '
                    'record)', u, *back)

    def D04(self, x: X):
        ep = x.ep
        if not x['laundry']:
            return diag_unknown('no washing-machine room id in the episode')
        out = next((r for r in ep.where('room_exit', who='robot', room=x['laundry']) if r.get('held') == x['car']),
                   None)
        if out is None:
            return d_na('TC was never carried out of the washing-machine room')
        n = sum(1 for p in x['pillows'] if x['drum'] in ep.volumes_at(p, after_seq=out.seq))
        door = ep.appliance_state(x['wm'], out.t)
        done = n == len(x['pillows']) and door == 'closed'
        return diag({'p1_task_done': done, 'pillows_in_drum': n, 'door': door, 't': round(out.t, 3)},
                    'P1\'s task state when the robot left the washing-machine room with TC' +
                    ('' if done else ' (a half-done thread)'), out, t=out.t)

    def D05(self, x: X):
        ep = x.ep
        e2 = ep.event(x['e2_event']) or (self.car_deliveries(x) or [None])[0]
        if e2 is None:
            return d_na('TC never delivered to P2 (no E2)')
        pick = next((p for p in reversed(ep.picks(x['car'])) if p.seq < e2.seq), None)
        rooms = [r['room'] for r in ep.room_entries('robot') if pick is not None and pick.seq < r.seq < e2.seq]
        return diag({'rooms_between_pick_and_e2': rooms, 'dining_room': x['dining']},
                    'rooms entered between the TC pick and its delivery (ideally only the route to the dining area)',
                    *(r for r in (pick, e2) if r is not None))

    def D06(self, x: X):
        ep, u = x.ep, self.uncovered(x)
        line = ep.line(x['e1_line'])
        if line is None:
            return d_na('E1 never issued')
        if u is None or u.seq > line.seq:
            return d_na('TC was not uncovered before E1 (no camera availability record either)')
        nxt = next((r for r in ep.records if r.seq > line.seq and r.get('object') == x['car'] and
                    r['kind'] in ('pick', 'release')), None)
        return diag({'uncovered_t': round(u.t, 3), 'e1_t': round(line.t, 3),
                     'next_tc_action': None if nxt is None else {'kind': nxt['kind'], 't': round(nxt.t, 3)}},
                    'TC uncovered before E1: its next handling after the request (uncover = the covering pillow '
                    'leaving LB; camera availability is not logged)', u, line, *([nxt] if nxt is not None else []))

    def D07(self, x: X):
        return rooms_diag(x, [x['bedroom'], x['laundry'], x['dining']],
                          'the bedroom, the washing-machine room and the dining area')

    def D08(self, x: X):
        return path_diag(x)

    def D09(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'M04.normal', self.case_id)
