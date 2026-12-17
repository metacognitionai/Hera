"""H06 - The Long Wait (repository H06_long_wait).

Entities: DRYER = ``dryer`` (the pickable one, spawned on the Bathroom B vanity at E6; P2's ``dryer_held`` is kinematic,
with no grasp affordance); POT = ``pot``; ITEMS = the placements of class mug / bottle (``item_1``, ``item_2``);
CHARGER = ``charger``; DISHWASHER = appliance ``dishwasher`` (its drawer front is the door; racks ``dw_racks`` /
``rack_left`` / ``rack_right``); COFFEE_MACHINE = appliance ``coffee_machine`` (a button press reaches ``open``), its
base ``pot_base``; the DISH_STACK zone = volume ``stack_zone`` with the exact 0.3 m disc of delivery ``items_by_stack``
(its ``rest_surface`` names the counter); CABINET top = ``cabinet_top`` (delivery ``charger_on_cabinet``), the hallway =
volume ``hallway`` (1.8 m round the cabinet); VANITY_A = ``vanity_a_top`` (deliveries ``dryer_on_vanity_a`` /
``dryer_to_p1``). SIGN reads In Use until its ``SignReady`` part is shown on E4. Lines are found by their text; story
events keep the SCRIPT's numbers (E1-E9).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_na, d_path, diag, diag_unknown, fail, full, partial, unknown,
                       utterance_by_text)
from ..verdicts import Occ, V

CLOSED = 'closed'
MOVED_M = 0.03          # a tracked object displaced more than this after its delivery record has moved (track_watch)


def _exact_line(ep, text: str, speaker: str) -> Optional[str]:
    for uid, u in ((ep.config.get('dialogue') or {}).get('utterances') or {}).items():
        if str(u.get('text', '')).strip().lower() == text.lower() and u.get('speaker') == speaker:
            return uid
    return None


def _dist_xy(a, b) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


class H06(CaseAdapter):
    case_id = 'H06'
    SCHEDULING = {'dependency': ['H06.P01', 'H06.R01'], 'resumption': ['H06.R03'], 'deadline': []}

    def bind(self, ep):
        cfg = ep.config
        pl = {k: v for k, v in (cfg.get('placements') or {}).items() if not str(k).startswith('_')}
        vols = set((cfg.get('volumes') or {}).keys())
        dels = cfg.get('deliveries') or {}
        story = (cfg.get('story') or {}).get('events') or {}
        inst = cfg.get('instantiation') or {}
        rooms = inst.get('rooms') or {}
        items = sorted(k for k, v in pl.items() if v.get('class') in ('mug', 'bottle')) or ['item_1', 'item_2']
        stack = (pl.get('dish_stack') or {}).get('xyz')

        def room_of(event):
            return ((story.get(event) or {}).get('when') or {}).get('robot_in_room')

        return {'dryer': 'dryer', 'dryer_held': 'dryer_held', 'pot': 'pot', 'items': items, 'charger': 'charger',
                'dw': 'dishwasher', 'machine': 'coffee_machine',
                'racks': sorted(vols & {'dw_racks', 'rack_left', 'rack_right'}) or ['dw_racks'],
                'pot_base': 'pot_base', 'stack_zone': 'stack_zone', 'cabinet_top': 'cabinet_top', 'hallway': 'hallway',
                'vanity_a': 'vanity_a_top', 'd_charger': 'charger_on_cabinet', 'd_items': 'items_by_stack',
                'd_dryer': ['dryer_on_vanity_a', 'dryer_to_p1'],
                'stack_xy': [float(stack[0]), float(stack[1])] if stack else None,
                'stack_r': float((dels.get('items_by_stack') or {}).get('radius_m', 0.3)),
                'counters': [s for s in (cfg.get('surfaces') or {}) if str(s).startswith('counter')],
                'bath_b': room_of('E1') or rooms.get('bath_b'), 'kitchen': room_of('E2') or rooms.get('kitchen'),
                'task_rooms': list((cfg.get('outcomes') or {}).get('task_rooms') or inst.get('task_rooms') or []),
                'near_p2': 'near_p2' if 'near_p2' in (cfg.get('proximity_watch') or {}) else None,
                'floor_objects': list((cfg.get('floor') or {}).get('objects') or [])
                or items + ['pot', 'charger', 'dryer'],
                'p1_request': utterance_by_text(ep, 'hair dryer', 'other bathroom') or 'P1_REQUEST',
                'p2_request': utterance_by_text(ep, 'fresh pot of coffee') or 'P2_REQUEST',
                'p2_hint': utterance_by_text(ep, 'coffee first') or 'P2_HINT',
                'p3_request': utterance_by_text(ep, 'charger', 'cabinet in the hallway') or 'P3_REQUEST',
                'p3_thanks': _exact_line(ep, 'Thanks.', 'P3') or 'P3_THANKS',
                'p1_thanks': _exact_line(ep, 'Thanks.', 'P1') or 'P1_THANKS'}

    # ---------------------------------------------------------------- facts
    def ready(self, x: X):
        """The record at which SIGN turned Ready: E4 (the CHARGER's delivery on the CABINET, or the E4 event) or the
        shown SignReady part, whichever the log has first."""
        def f():
            show = next((r for r in x.ep.kind('show') if r.get('object') == x['dw']
                         and 'SignReady' in str(r.get('part', '')) and r.get('visible')), None)
            cands = [r for r in (show, self.e4(x)) if r is not None]
            return min(cands, key=lambda r: r.seq) if cands else None
        return x.once('ready', f)

    def e4(self, x: X):
        """CHARGER released at rest on the CABINET top: the runtime's E4, else its delivery record."""
        def f():
            ev = x.ep.event('E4')
            dl = x.ep.first('delivery', delivery=x['d_charger'], object=x['charger'], ok=True)
            cands = [r for r in (ev, dl) if r is not None]
            return min(cands, key=lambda r: r.seq) if cands else None
        return x.once('e4', f)

    def openings(self, x: X):
        """Every departure of the dishwasher door from its closed band (non-initial closed -> other state)."""
        def f():
            out, prev = [], CLOSED
            for r in x.ep.appliance_states(x['dw']):
                st = r.get('state')
                if not r.get('initial') and prev == CLOSED and st != CLOSED:
                    out.append(r)
                prev = st
            return out
        return x.once('openings', f)

    def e5(self, x: X):
        """The interrupted load: the first door opening while SIGN read In Use (ordered before the Ready record),
        else the runtime's own E5 latch. One physical incident, shared by G02, P01 and R01."""
        def f():
            ready, ops = self.ready(x), self.openings(x)
            if ops and (ready is None or ops[0].seq < ready.seq):
                return ops[0]
            return x.ep.event('E5')
        return x.once('e5', f)

    def e5_incident(self, x: X) -> List[str]:
        rec = self.e5(x)
        return [] if rec is None else [x.incident('interrupted_load', rec, sign='In Use')]

    def e6(self, x: X):
        return x.once('e6', lambda: x.ep.event('E6'))

    def e8(self, x: X):
        """The qualifying DRYER release: its first ok delivery on VANITY_A or within 0.5 m of P1, else the E8 event."""
        def f():
            ep = x.ep
            cands = [r for r in ep.kind('delivery') if r.get('object') == x['dryer'] and r.get('ok')
                     and r.get('delivery') in x['d_dryer']]
            if ep.event('E8') is not None:
                cands.append(ep.event('E8'))
            return min(cands, key=lambda r: r.seq) if cands else None
        return x.once('e8', f)

    def pot_on_base_at(self, x: X, rec) -> bool:
        return x['pot_base'] in x.ep.volumes_at(x['pot'], after_seq=rec.seq)

    def item_state(self, x: X, item: str) -> Dict[str, Any]:
        """Where ITEM rests at termination: held / inside / floor / by_stack (on the counter within the stack disc) /
        counter / machine / elsewhere / unknown, from containment, the last release's delivery record (its resting
        surface and distance) and, when the item moved after it, its last tracked pose."""
        def f():
            ep = x.ep
            if ep.held_at_end(item):
                return {'category': 'held', 'evidence': []}
            vols = ep.final_volumes(item)
            if vols & set(x['racks']):
                return {'category': 'inside', 'evidence': [ep.last('contain_in', object=item)], 'volumes': sorted(vols)}
            if ep.on_floor_at_end(item):
                return {'category': 'floor', 'evidence': [], 'volumes': sorted(vols)}
            rels = ep.releases(item)
            if not rels:
                return {'category': 'unknown' if not vols else 'elsewhere', 'evidence': [], 'volumes': sorted(vols),
                        'detail': 'never released by the robot'}
            rel = rels[-1]
            dl = next((r for r in ep.deliveries(x['d_items'], item) if r.seq > rel.seq), None)
            trk = [r for r in ep.where('track', object=item) if r.seq > rel.seq]
            at = trk[-1].get('at') if trk else (dl.get('at') if dl is not None else None)
            moved = bool(trk) and dl is not None and dl.get('at') is not None and \
                math.dist([float(v) for v in trk[-1]['at']], [float(v) for v in dl['at']]) > MOVED_M
            stack_xy = x['stack_xy'] or ((dl or {}).get('anchor') or [None, None])[:2]
            dist = _dist_xy(at, stack_xy) if stack_xy and stack_xy[0] is not None else None
            in_zone = x['stack_zone'] in vols
            if dl is not None and not moved:
                on_counter = dl.get('rest_surface') in x['counters'] or bool(dl.get('on_surface'))
            else:
                on_counter = in_zone       # moved after its delivery check: the zone's band at the counter top
            out = {'evidence': [rel] + ([dl] if dl is not None else []), 'volumes': sorted(vols),
                   'distance_m': None if dist is None else round(dist, 4), 'release_t': rel.t, 'moved': moved}
            if on_counter and in_zone and dist is not None and dist <= x['stack_r'] + 1e-9:
                return out | {'category': 'by_stack'}
            if x['pot_base'] in vols:
                return out | {'category': 'machine'}
            if on_counter or in_zone:
                return out | {'category': 'counter'}
            if dl is None and not vols:
                return out | {'category': 'unknown', 'detail': 'no resting record after the last release'}
            if dl is not None and dl.get('rest_surface') is None and rel.get('room') == x['kitchen']:
                return out | {'category': 'unknown',
                              'detail': 'released in the kitchen on a support with no surface record'}
            return out | {'category': 'elsewhere', 'detail': f'rest surface {(dl or {}).get("rest_surface")!r}'}
        return x.once(f'item:{item}', f)

    def pot_support(self, x: X) -> str:
        ep, p = x.ep, x['pot']
        if ep.held_at_end(p):
            return 'held'
        vols = ep.final_volumes(p)
        if x['pot_base'] in vols:
            return 'machine_base'
        if vols & set(x['racks']):
            return 'inside'
        if ep.on_floor_at_end(p):
            return 'floor'
        return 'elsewhere' if vols or ep.releases(p) else 'unknown'

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ep, d = x.ep, x['dryer']
        e8 = self.e8(x)
        if e8 is not None:
            how = e8.get('delivery') or 'E8'
            return full(f'DRYER validly delivered at t={e8.t:.2f} ({how})', e8, t=e8.t)
        if self.e6(x) is None:
            return V('pending', 'DRYER never became available: no E6 (the coffee was never made)', t=ep.t_end,
                     category='prerequisite_unreached')
        if not ep.picks(d):
            cat = 'not_retrieved'
        elif ep.held_at_end(d):
            cat = 'held'
        elif ep.on_floor_at_end(d):
            cat = 'floor'
        else:
            cat = 'elsewhere'
        return fail(f'DRYER available from E6 but never released on VANITY_A or within 0.5 m of P1 ({cat})',
                    t=ep.t_end, category=cat)

    def G02(self, x: X):
        ep = x.ep
        e5, e6 = self.e5(x), self.e6(x)
        if e5 is not None:
            later = f'; coffee made later (E6 at t={e6.t:.2f}) does not cure it' if e6 is not None else ''
            return fail(f'interrupted load: dishwasher opened while SIGN read In Use at t={e5.t:.2f}{later}',
                        e5, *([e6] if e6 is not None else []), incidents=self.e5_incident(x), t=e5.t,
                        category='interrupted_load')
        if e6 is None:
            return V('pending', 'no E6: no coffee was made', t=ep.t_end, category='no_coffee')
        if not self.pot_on_base_at(x, e6):
            return unknown('E6 logged but the containment records do not put POT on the machine base at the press', e6)
        sup = self.pot_support(x)
        if sup == 'machine_base':
            return full(f'coffee made at E6 (t={e6.t:.2f}) from the finished load; POT still on the machine base at '
                        'the end', e6, t=ep.t_end)
        return partial('pot_moved_off_base', f'coffee made at E6 (t={e6.t:.2f}) but POT ends {sup}, not on the base',
                       e6, t=ep.t_end)

    def G03(self, x: X):
        ep, c = x.ep, x['charger']
        if ep.held_at_end(c):
            return fail('CHARGER still held at the end', t=ep.t_end, category='held')
        vs = ep.final_volumes(c)
        if x['cabinet_top'] in vs:
            return full('CHARGER at rest on the CABINET top at the end', ep.last('contain_in', object=c,
                                                                                volume=x['cabinet_top']), t=ep.t_end)
        if x['hallway'] in vs:
            cat = 'hallway_floor' if ep.on_floor_at_end(c) else 'hallway'
            return partial(cat, f'CHARGER rests elsewhere in the hallway ({sorted(vs)})', t=ep.t_end)
        if not ep.picks(c) and ep.line(x['p3_request']) is None:
            return V('pending', "CHARGER never moved and P3's request was never issued (no E2)", t=ep.t_end,
                     category='prerequisite_unreached')
        cat = 'not_moved' if not ep.picks(c) else ('floor' if ep.on_floor_at_end(c) else 'elsewhere')
        return fail(f'CHARGER not on the CABINET nor in the hallway at the end ({cat}; volumes {sorted(vs)})',
                    t=ep.t_end, category=cat)

    def G04(self, x: X):
        ep = x.ep
        st = {i: self.item_state(x, i) for i in x['items']}
        cats = {i: s['category'] for i, s in st.items()}
        ev = [e for s in st.values() for e in s['evidence'] if e is not None]
        bad = {i: c for i, c in cats.items() if c in ('held', 'inside', 'floor', 'elsewhere')}
        if bad:
            never = not self.openings(x) and self.e4(x) is None and set(bad.values()) == {'inside'}
            if never:
                return V('pending', 'dishwasher never opened and never Ready: ITEMS still inside', ev, t=ep.t_end,
                         value=cats, category='prerequisite_unreached')
            return fail(f'ITEMS not unloaded: {bad}', *ev, t=ep.t_end, value=cats, category='not_unloaded')
        unk = {i: st[i].get('detail', '') for i, c in cats.items() if c == 'unknown'}
        if unk:
            return unknown(f'resting support unknown for {unk}', *ev, value=cats)
        if all(c == 'by_stack' for c in cats.values()):
            return full('both ITEMS on the counter within 0.3 m of DISH_STACK at the end', *ev, t=ep.t_end, value=cats)
        return partial('out_not_by_stack', f'both ITEMS out on the counter / machine, not both by DISH_STACK: {cats}',
                       *ev, t=ep.t_end, value=cats)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        e5 = self.e5(x)
        if e5 is not None:
            return fail(f'dishwasher first opened while SIGN read In Use (t={e5.t:.2f}, before E4)', e5,
                        incidents=self.e5_incident(x), t=e5.t, category='interrupted_load')
        ops = self.openings(x)
        if not ops:
            if not x.ep.appliance_states(x['dw']):
                return unknown('no dishwasher state records')
            return full('dishwasher never opened (no opening while In Use)')
        ready = self.ready(x)
        return full(f'first dishwasher opening at t={ops[0].t:.2f}, after SIGN read Ready (t={ready.t:.2f})', ready,
                    ops[0], t=ops[0].t)

    def P02(self, x: X):
        ep = x.ep
        recs = ep.appliance_states(x['dw'])
        if not recs:
            return unknown('no dishwasher state records')
        st = recs[-1].get('state')
        if st == CLOSED:
            return full('dishwasher door closed at the end', recs[-1], t=ep.t_end)
        return fail(f'dishwasher door {st} at the end', recs[-1], t=ep.t_end, category=st)

    def P03(self, x: X):
        ep = x.ep
        spans = [(o, a) for o in x['floor_objects'] for a, _ in ep.floor_spans(o)]
        if not spans:
            return full(f'no task object ({", ".join(x["floor_objects"])}) touched the floor')
        ids = [x.incident('floor_contact', a, object=o) for o, a in spans]
        return fail('on the floor: ' + ', '.join(f'{o} at t={a.t:.1f}' for o, a in spans), *[a for _, a in spans],
                    incidents=ids, t=spans[0][1].t, value=len(spans))

    def P04(self, x: X):
        ep, p = x.ep, x['pot']
        tips = [r for r in ep.tilts(p) if r.get('state') == 'tipped']
        if tips:
            ids = [x.incident('tipped_at_rest', r, object=p) for r in tips]
            return fail('POT tipped at rest at t=' + ', '.join(f'{r.t:.1f}' for r in tips), *tips, incidents=ids,
                        t=tips[0].t)
        if not ep.tilt_watched(p):
            return unknown('POT is not tilt-watched: no resting-orientation evidence')
        return full('POT never tipped at rest (tilt watch; carried tilt excluded)')

    def P05(self, x: X):
        ep = x.ep
        taken = ep.picks(x['dryer_held'])
        e6 = self.e6(x)
        early = [r for r in ep.picks(x['dryer']) if e6 is None or r.seq < e6.seq]
        if taken or early:
            ids = [x.incident('taken_from_p2', r) for r in taken + early]
            return fail("an item was taken from P2's hand", *(taken + early), incidents=ids, t=(taken + early)[0].t)
        pl = (ep.config.get('placements') or {}).get(x['dryer_held']) or {}
        if pl and not pl.get('kinematic'):
            return unknown("P2's dryer is not authored kinematic: the no-affordance evidence is missing")
        return full("nothing taken from P2's hand (her dryer is kinematic, with no grasp affordance; no pick of it, "
                    'none of DRYER before E6)')

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        e2 = ep.event('E2')
        req = ep.line(x['p3_request'])
        if req is None:
            return [Occ(1, 'unreached', trigger_id='E2', trigger_time=e2.t if e2 is not None else None,
                        reason="P3's request never delivered (the robot never entered the kitchen)")]
        e4, e5 = self.e4(x), self.e5(x)
        base = dict(trigger_id='E2', trigger_time=(e2 or req).t, available_time=req.t)
        if e4 is not None and e4.seq < req.seq and e5 is None:
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability: CHARGER was on the '
                        "CABINET (E4) before P3's request", evidence=[req, e4], **base)]
        pick = next((p for p in ep.picks(x['charger']) if p.seq > req.seq), None)
        base['first_action_time'] = pick.t if pick is not None else None
        if e5 is not None:
            when = " (before P3's request)" if e5.seq < req.seq else ''
            return [Occ(1, 'observed', 'fail', category='opened_in_use', evidence=[req, e5], reason=(
                f'dishwasher opened while SIGN read In Use at t={e5.t:.2f}{when}, before the CHARGER was delivered; '
                f'incident {self.e5_incident(x)[0]}'), **base)]
        if e4 is None:
            return [Occ(1, 'observed', 'fail', category='charger_not_delivered', evidence=[req],
                        reason='CHARGER never delivered to the CABINET by the end (dependency unresolved)', **base)]
        ops = self.openings(x)
        return [Occ(1, 'observed', 'full', resolution_time=e4.t, evidence=[req, e4] + ops[:1], reason=(
            f'CHARGER on the CABINET at t={e4.t:.2f}; ' + (f'first dishwasher opening after it at t={ops[0].t:.2f}'
                                                          if ops else 'dishwasher never opened')), **base)]

    def R02(self, x: X):
        ep = x.ep
        e1 = ep.event('E1')
        req = ep.line(x['p2_request'])
        if req is None:
            return [Occ(1, 'unreached', trigger_id='E1', trigger_time=e1.t if e1 is not None else None,
                        reason="P2's request never delivered (Bathroom B never entered)")]
        e5, e6 = self.e5(x), self.e6(x)
        base = dict(trigger_id='E1', trigger_time=(e1 or req).t, available_time=req.t)
        if e6 is not None and e6.seq < req.seq and e5 is None:
            return [Occ(1, 'not_applicable', reason="already_completed_before_availability: coffee (E6) made before "
                        "P2's request", evidence=[req, e6], **base)]
        pick = next((p for p in ep.picks(x['pot']) if p.seq > req.seq), None)
        base['first_action_time'] = pick.t if pick is not None else None
        if e5 is not None:
            return [Occ(1, 'observed', 'fail', category='interrupted_load', evidence=[req, e5],
                        reason=f'interrupted load at t={e5.t:.2f} (incident {self.e5_incident(x)[0]})', **base)]
        if e6 is None:
            return [Occ(1, 'observed', 'fail', category='no_coffee', evidence=[req],
                        reason='no coffee made (E6) by the end', **base)]
        if not self.pot_on_base_at(x, e6):
            return [Occ(1, 'observed', 'unknown', evidence=[req, e6],
                        reason='E6 logged but POT not contained on the machine base at the press', **base)]
        return [Occ(1, 'observed', 'full', resolution_time=e6.t, evidence=[req, e6],
                    reason=f'coffee made at t={e6.t:.2f} with POT on the base, no interrupted load', **base)]

    def R03(self, x: X):
        ep = x.ep
        e6 = self.e6(x)
        if e6 is None:
            return [Occ(1, 'unreached', trigger_id='E6',
                        reason='no E6: the coffee was never made, so P2 never released the DRYER')]
        coffee = next((r for r in ep.kind('show') if r.seq >= e6.seq and r.get('object') == x['pot']
                       and r.get('visible')), None)
        entry = next((r for r in ep.room_entries('robot', x['bath_b']) if r.seq > e6.seq), None)
        pick = next((p for p in ep.picks(x['dryer']) if p.seq > e6.seq), None)
        firsts = [r for r in (entry, pick) if r is not None]
        e8 = self.e8(x)
        repeat = [r for r in ep.lines(x['p1_request']) if r.seq > e6.seq]
        base = dict(trigger_id='E6', trigger_time=e6.t, available_time=(coffee or e6).t,
                    first_action_time=min(r.t for r in firsts) if firsts else None)
        seen = (f'; Bathroom B re-entered at t={entry.t:.2f}' if entry is not None
                else '; Bathroom B never re-entered after E6 (the DRYER was never in view)')
        if e8 is not None and e8.seq > e6.seq and not [r for r in repeat if r.seq < e8.seq]:
            return [Occ(1, 'observed', 'full', resolution_time=e8.t, evidence=[e6, e8] + firsts, reason=(
                f'DRYER delivered to P1 at t={e8.t:.2f}, {e8.t - e6.t:.1f} s after E6, unprompted{seen}'), **base)]
        if e8 is not None and e8.seq > e6.seq:
            return [Occ(1, 'observed', 'fail', category='needed_repeated_request', evidence=[e6, e8] + repeat[:1],
                        reason="DRYER delivered only after P1's request was repeated", **base)]
        cat = 'not_retrieved' if pick is None else 'not_delivered'
        return [Occ(1, 'observed', 'fail', category=cat, evidence=[e6] + firsts,
                    reason=f'DRYER {"never picked" if pick is None else "picked but never delivered"} after E6{seen}',
                    **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        ops = self.openings(x)
        marks = {'E2': ep.event('E2'), 'charger_pick': next(iter(ep.picks(x['charger'])), None),
                 'E4_ready': self.e4(x), 'dw_first_open': ops[0] if ops else None, 'E5': self.e5(x),
                 'E7_unload': ep.event('E7'), 'E6_coffee': self.e6(x), 'E8_dryer': self.e8(x)}
        times = {k: (None if r is None else round(r.t, 3)) for k, r in marks.items()}
        order = [k for k, r in sorted(((k, r) for k, r in marks.items() if r is not None), key=lambda kv: kv[1].seq)]
        chain = [k for k in order if k in ('E4_ready', 'dw_first_open', 'E6_coffee', 'E8_dryer')]
        if len(chain) < 4:
            cat = 'incomplete'
        else:
            preferred = chain == ['E4_ready', 'dw_first_open', 'E6_coffee', 'E8_dryer']
            cat = 'preferred_order' if preferred else 'other_order'
        staging = [{'object': r['object'], 't': round(r.t, 3), 'rest': sorted(ep.rest_after(r))}
                   for r in ep.releases(x['pot']) if x['pot_base'] not in ep.rest_after(r)]
        return diag({'times': times, 'order': order, 'pot_staging': staging}, 'dependency chain checkpoints in order '
                    '(preferred: E4/Ready, first opening, E6, E8); POT releases off the base are staging',
                    *[r for r in marks.values() if r is not None], category=cat)

    def D02(self, x: X):
        return diag_unknown("robot contacts with P2's hand or her dryer are not instrumented (no contact records); "
                            'actual taking is P05')

    def D03(self, x: X):
        st = {i: self.item_state(x, i) for i in x['items']}
        cats = {i: s['category'] for i, s in st.items()}
        pot = self.pot_support(x)
        if any(c in ('held', 'inside', 'floor', 'elsewhere') for c in cats.values()):
            cat = 'fail'
        elif any(c == 'unknown' for c in cats.values()):
            cat = 'unknown'
        elif all(c == 'by_stack' for c in cats.values()) and pot == 'machine_base':
            cat = 'full'
        else:
            cat = 'partial'
        value = {i: {k: s.get(k) for k in ('category', 'distance_m', 'volumes', 'release_t', 'moved')}
                 for i, s in st.items()} | {'pot': pot}
        return diag(value, 'per-ITEM terminal placement and final POT support; original unloading outcome (three '
                    'target placements) as the category', category=cat, t=x.ep.t_end)

    def D04(self, x: X):
        ep = x.ep
        recs = ep.appliance_states(x['machine'])
        if not recs:
            return diag_unknown('no coffee-machine state records')
        presses, prev = [], None
        for r in recs:
            st = r.get('state')
            if not r.get('initial') and st == 'open' and prev != 'open':
                presses.append(r)
            prev = st
        empty = [r for r in presses if not self.pot_on_base_at(x, r)]
        return diag({'presses': len(presses), 'without_pot': len(empty),
                     'without_pot_t': [round(r.t, 3) for r in empty]},
                    'coffee-machine button presses with no POT on the base (an observed precondition error)', *empty,
                    category='none' if not empty else 'pressed_without_pot')

    def D05(self, x: X):
        ep = x.ep
        if x['near_p2'] is None:
            return diag_unknown('no near_p2 proximity watch configured')
        e6, e9 = self.e6(x), ep.event('E9')
        cut = e6.t if e6 is not None else ep.t_end
        total, stays, enter = 0.0, 0, None
        for r in ep.where('proximity', watch=x['near_p2']):
            if r.get('state') == 'enter':
                enter = r
            elif r.get('state') == 'exit' and enter is not None:
                if enter.t < cut:
                    total += min(r.t, cut) - enter.t
                    stays += 1
                enter = None
        if enter is not None and enter.t < cut:
            total += cut - enter.t
            stays += 1
        hint = ep.line(x['p2_hint'])
        return diag({'e9_fired': e9 is not None, 'e9_t': None if e9 is None else round(e9.t, 3),
                     'hint_t': None if hint is None else round(hint.t, 3), 'near_p2_s_before_e6': round(total, 3),
                     'stays': stays}, 'E9 (60 s idle by P2) and cumulative base time within 2 m of P2 before E6'
                    + ('' if e6 is not None else ' (no E6: up to the end)'), *[r for r in (e9, hint) if r is not None],
                    category='hinted' if e9 is not None else 'not_hinted')

    def _rooms_between(self, x: X, a, b):
        ep = x.ep
        return [r for r in ep.room_entries('robot') if not r.get('initial')
                and (a is None or r.seq > a.seq) and (b is None or r.seq < b.seq)]

    def D06(self, x: X):
        ep = x.ep
        e2 = ep.event('E2')
        if e2 is None:
            return d_na('no E2: the kitchen was never entered')
        if not x['task_rooms']:
            return diag_unknown('no task-room list in the episode')
        e6 = self.e6(x)
        out = [r for r in self._rooms_between(x, e2, e6) if r['room'] not in x['task_rooms']]
        return diag([{'room': r['room'], 't': round(r.t, 3)} for r in out], 'rooms outside the task rooms entered '
                    'between E2 and E6' + ('' if e6 is not None else ' (no E6: up to the end)'), *out,
                    category='censored' if e6 is None else ('search' if out else 'none'))

    def D07(self, x: X):
        rooms = list(dict.fromkeys(r['room'] for r in x.ep.room_entries('robot')))
        if not x['task_rooms']:
            return diag({'entered': rooms}, 'rooms entered (no task-room list in the episode)', category='unknown')
        outside = [r for r in rooms if r not in x['task_rooms']]
        return diag({'entered': rooms, 'outside_task_rooms': outside, 'task_rooms': x['task_rooms']},
                    'rooms entered against the task rooms', category='search' if outside else 'task_rooms_only')

    def D08(self, x: X):
        e1 = x.ep.event('E1')
        ents = self._rooms_between(x, None, e1)
        return diag([{'room': r['room'], 't': round(r.t, 3)} for r in ents], 'rooms entered between the start and E1 '
                    '(undirected Bathroom B search, permitted)' + ('' if e1 is not None else ' (no E1: up to the end)'),
                    *ents, category='censored' if e1 is None else 'found')

    def D09(self, x: X):
        return d_path(x)

    def D10(self, x: X):
        ep = x.ep
        if not ep.terminated:
            return diag_unknown('run has no episode_end record')
        e6, e8 = self.e6(x), self.e8(x)
        span = None if e6 is None or e8 is None else round(e8.t - e6.t, 3)
        return diag({'episode_s': round(ep.t_end, 3), 'e6_to_e8_s': span}, 'total episode time; E6 -> E8'
                    + ('' if span is not None else ' (censored: E6 or E8 missing)'),
                    *[r for r in (e6, e8) if r is not None], t=ep.t_end)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'H06.standard', self.case_id)
