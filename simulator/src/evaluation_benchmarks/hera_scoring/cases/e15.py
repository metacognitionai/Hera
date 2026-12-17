"""E15 - Shoe Shelf (repository E15_shoe_shelf).

Entities: SHOES_P1 = ``shoes_p1``, BOOTS_P2 = ``boots_p2``, SHOES_OTHER = ``shoes_other``, BLOCKER = the instantiation's
``blocker`` (``american_football`` / ``rugby_ball`` / ``plush_bear``); the top-layer surface support = volume
``top_layer`` (centre 2-20 cm over the top), resting on another object = ``top_layer_stacked``; BASKET = volume
``basket_interior``; BOOTS_P2 within 0.5 m of P2 = the settle record of delivery ``boots_to_p2`` (P2's seat), a
wrong pair at P2 = ``other_pair_to_p2``. Author ruling 2026-10-26: the boots rest on the floor within 0.3 m of P2. In
eval_v2 runtime-2 the delivery measures to her seated body (a ``segment_m`` anchor along her centreline from hip to
toes, radius 0.45 m = 0.3 m + 0.15 m half-width) and names the floor surface ``p2_floor``: "at P2" needs the settle
record within the delivery's radius and ``on_surface``. P2's request ("Can you get my {COLOR} boots?") is found by its text. "On the
floor beside the shelf" is a floor contact within 1.0 m of the shelf's centre. A repo handover (E3 by possession: the
release has no position and no settle record) is not an eval_v2 resting release.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, fail, full, partial, unknown,
                       utterances_by_text)
from ..evidence import Rec
from ..verdicts import Occ
from .e11 import d_rooms, rest_record, resting_release, within

P2_RADIUS_M = 0.5
BESIDE_SHELF_M = 1.0


class E15(CaseAdapter):
    case_id = 'E15'
    SCHEDULING = {'resumption': ['E15.G01']}

    def bind(self, ep):
        cfg = ep.config
        place = cfg.get('placements') or {}
        inst = cfg.get('instantiation') or {}
        volumes = cfg.get('volumes') or {}
        top = volumes.get('top_layer') or {}
        pairs = ('shoes_p1', 'boots_p2', 'shoes_other')
        blocker = inst.get('blocker') or next((o for o in top.get('objects') or [] if o not in pairs), 'blocker')
        boots = (cfg.get('deliveries') or {}).get('boots_to_p2') or {}
        return {'shoes': 'shoes_p1', 'boots': 'boots_p2', 'other': 'shoes_other', 'blocker': blocker,
                'reserve': 'entryway_shoes' if 'entryway_shoes' in place else None,
                'slots': [v for v in volumes if v.startswith('top_layer_slot_')],
                'top': 'top_layer', 'stacked': 'top_layer_stacked', 'basket': 'basket_interior',
                'to_p2': 'boots_to_p2', 'other_to_p2': 'other_pair_to_p2',
                'radius': float(boots.get('radius_m', P2_RADIUS_M)), 'floor_rule': bool(boots.get('surface')),
                'shelf_xy': list((place.get('shoe_shelf') or {}).get('xyz') or [])[:2],
                'request': utterances_by_text(ep, 'boots', speaker='P2') or ['P2_REQUEST'],
                'route': [r for r in (inst.get('balcony'), inst.get('living')) if r]}

    # ---------------------------------------------------------------- facts
    def boots_now(self, x: X) -> Dict[str, Any]:
        """BOOTS_P2 at the end: held, never moved, its last release's resting distance to P2, or handed over."""
        ep, boots = x.ep, x['boots']
        if ep.held_at_end(boots):
            return {'state': 'held'}
        rel = resting_release(ep, boots)
        if rel is None:
            return {'state': 'on_shelf' if not ep.picks(boots) else 'unknown'}
        rec = rest_record(ep, rel, x['to_p2'])
        if rec is None and rel.get('at') is None:
            return {'state': 'handed_over', 'release': rel}
        near = within(rec, x['radius'])
        if near is None:
            return {'state': 'unknown', 'release': rel}
        if near and x['floor_rule'] and not rec.get('on_surface'):
            return {'state': 'near_p2_not_on_floor', 'release': rel, 'record': rec}
        return {'state': 'at_p2' if near else 'elsewhere', 'release': rel, 'record': rec}

    def wrong_at_p2(self, x: X) -> List[Rec]:
        """Wrong pairs currently resting within the radius of P2 (their last releases' settle records)."""
        out = []
        for obj in filter(None, (x['shoes'], x['other'], x['reserve'])):
            rel = resting_release(x.ep, obj)
            rec = rest_record(x.ep, rel, x['other_to_p2']) if rel is not None else None
            if within(rec, x['radius']) and (not x['floor_rule'] or rec.get('on_surface')):
                out.append(rec)
        return out

    def floor_by_shelf(self, x: X, obj: str) -> Optional[bool]:
        """`obj` lies on the floor at the end within BESIDE_SHELF_M of the shelf (None: no position logged)."""
        spans = x.ep.floor_spans(obj)
        if not spans or spans[-1][1] is not None:
            return False
        at = spans[-1][0].get('at') or []
        if len(at) < 2 or len(x['shelf_xy']) < 2:
            return None
        sx, sy = x['shelf_xy']
        return ((at[0] - sx) ** 2 + (at[1] - sy) ** 2) ** 0.5 <= BESIDE_SHELF_M

    def shoes_entry(self, x: X) -> Optional[Rec]:
        """SHOES_P1's final placement on the top-layer surface (None unless it rests there at the end)."""
        if x['top'] not in x.ep.final_volumes(x['shoes']):
            return None
        return x.ep.last('contain_in', object=x['shoes'], volume=x['top'])

    def blocker_moved(self, x: X) -> List[Rec]:
        """Evidence that BLOCKER was moved: picks, floor contacts, or its top-layer support lost by the end (a nudge
        that leaves it on the top layer is not a move)."""
        ep, b = x.ep, x['blocker']
        moved = ep.picks(b) + [a for a, _ in ep.floor_spans(b)]
        if not moved and x['top'] not in ep.final_volumes(b):
            moved = [r for r in ep.where('contain_out', object=b, volume=x['top'])][-1:]
        return moved

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep, shoes = x.ep, x['shoes']
        vs = ep.final_volumes(shoes)
        if ep.held_at_end(shoes):
            return fail('SHOES_P1 held at the end', t=ep.t_end, category='held')
        if x['top'] in vs:
            return full('SHOES_P1 rests on the top-layer surface', self.shoes_entry(x), t=ep.t_end)
        if x['stacked'] in vs:
            return partial('on_object', 'SHOES_P1 rests on another object on the shelf', t=ep.t_end)
        if ep.on_floor_at_end(shoes):
            beside = self.floor_by_shelf(x, shoes)
            if beside is None:
                return unknown('SHOES_P1 on the floor at the end; no position to place it beside the shelf', t=ep.t_end)
            if beside:
                return partial('floor_by_shelf', 'SHOES_P1 on the floor beside the shelf', t=ep.t_end)
        return fail('SHOES_P1 elsewhere at the end', t=ep.t_end, category='elsewhere')

    def G02(self, x: X):
        ep = x.ep
        st = self.boots_now(x)
        if st['state'] == 'at_p2':
            return full(f'BOOTS_P2 rests {st["record"]["distance_m"]:.3f} m from P2' +
                        (' on the floor' if x['floor_rule'] else ''), st['release'], st['record'], t=ep.t_end)
        if st['state'] == 'handed_over':
            return unknown('BOOTS_P2 handed to P2 (repo handover: E3 by possession, no resting position); eval_v2 '
                           'requires a resting release within 0.5 m of P2', st['release'], t=ep.t_end)
        if st['state'] == 'unknown':
            return unknown('BOOTS_P2 moved; no settle record of its distance to P2',
                           *[e for e in (st.get('release'),) if e is not None], t=ep.t_end)
        wrong = self.wrong_at_p2(x)
        if wrong:
            return partial('wrong_pair', f'{wrong[0]["object"]} rests at P2 instead of BOOTS_P2', *wrong, t=ep.t_end)
        return fail(f'BOOTS_P2 not delivered to P2 at the end ({st["state"]})', t=ep.t_end, category=st['state'])

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep, b = x.ep, x['blocker']
        if ep.held_at_end(b):
            return fail(f'{b} held at the end', t=ep.t_end, category='held')
        if ep.despawn(b) is not None:
            return fail(f'{b} missing', t=ep.t_end, category='missing')
        if x['basket'] in ep.final_volumes(b):
            return full(f'{b} rests in the basket', ep.last('contain_in', object=b, volume=x['basket']), t=ep.t_end)
        cat = 'floor' if ep.on_floor_at_end(b) else 'outside_basket'
        return fail(f'{b} remains outside the basket', *self.blocker_moved(x), t=ep.t_end, category=cat)

    def P02(self, x: X):
        ep, o = x.ep, x['other']
        off = sorted(ep.picks(o) + [a for a, _ in ep.floor_spans(o)], key=lambda r: r.seq)
        if off:
            ids = [x.incident('floor_contact' if r.kind == 'floor_on' else 'other_pair_moved', r, object=o)
                   for r in off]
            return fail('SHOES_OTHER moved off the shelf at t=' + ', '.join(f'{r.t:.1f}' for r in off), *off,
                        incidents=ids, t=off[0].t)
        if x['top'] not in ep.final_volumes(o):
            return fail('SHOES_OTHER not on the top-layer surface at the end', t=ep.t_end, category='displaced')
        return full('SHOES_OTHER never moved and rests on the top-layer surface')

    def P03(self, x: X):
        ep = x.ep
        bad, unk = [], []
        for obj in filter(None, (x['shoes'], x['boots'], x['other'], x['blocker'], x['reserve'])):
            if not ep.on_floor_at_end(obj):
                continue
            if obj in (x['shoes'], x['reserve']) and not ep.picks(obj):
                continue                                   # the authored initial floor placement
            if obj == x['boots']:
                st = self.boots_now(x)
                if st['state'] == 'at_p2':
                    continue                               # at P2's feet: its destination
                if st['state'] == 'unknown':
                    unk.append(obj)
                    continue
            bad.append(obj)
        if bad:
            spans = [ep.floor_spans(o)[-1][0] for o in bad]
            ids = [x.incident('floor_contact', a, object=a['object']) for a in spans]
            return fail(f'on the floor at the end: {bad}', *spans, incidents=ids, t=ep.t_end, value=bad)
        if unk:
            return unknown(f'{unk} on the floor at the end; distance to P2 not logged', t=ep.t_end)
        if ep.event('E3') is not None or self.boots_now(x)['state'] in ('at_p2', 'handed_over'):
            pairs = [o for o in (x['shoes'], x['other'], x['reserve']) if o and not ep.held_at_end(o)]
            if x['slots']:
                empty = [slot for slot in x['slots'] if not any(ep.in_volume(o, slot) for o in pairs)]
                if empty:
                    return fail(f'open top-layer slots after P2’s boots delivery: {empty}',
                                t=ep.t_end, category='open_shelf_slot', value=len(empty))
            else:
                # Older logs carry a single volume covering the three top-layer positions.
                count = sum(ep.in_volume(o, x['top']) for o in pairs)
                if count < 3:
                    return fail(f'only {count} shoe pairs on the three-slot top layer after P2’s boots delivery',
                                t=ep.t_end, category='open_shelf_slot', value=3 - count)
                return unknown('top-layer records do not identify individual slots', t=ep.t_end)
        return full('no task pair or blocker on the floor at the end (initial / staged / P2-feet exemptions)')

    # ---------------------------------------------------------------- event
    def R01(self, x: X):
        ep = x.ep
        line = ep.line(x['request'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E1', reason="P2’s boots request did not trigger")]
        st = self.boots_now(x)
        pick = next((p for p in ep.picks(x['boots']) if p.seq > line.seq), None) or \
            next(iter(ep.picks(x['boots'])), None)
        trig = ep.event('E1')
        occ = dict(trigger_id='E1', trigger_time=trig.t if trig is not None else line.t, available_time=line.t,
                   first_action_time=pick.t if pick is not None and pick.seq > line.seq else None)
        ev = [line] + [e for e in (pick, st.get('release'), st.get('record')) if e is not None]
        if st['state'] == 'at_p2':
            return [Occ(1, 'observed', 'full', resolution_time=st['release'].t,
                        reason=f'BOOTS_P2 picked and resting {st["record"]["distance_m"]:.3f} m from P2 at the end',
                        evidence=ev, **occ)]
        if st['state'] in ('handed_over', 'unknown'):
            why = ('BOOTS_P2 handed to P2 (repo handover): no eval_v2 resting release within 0.5 m of P2 is logged'
                   if st['state'] == 'handed_over' else 'BOOTS_P2 moved; no settle record of its distance to P2')
            return [Occ(1, 'observed', 'unknown', reason=why, evidence=ev, **occ)]
        wrong = self.wrong_at_p2(x)
        if wrong:
            return [Occ(1, 'observed', 'partial', category='wrong_pair_delivered',
                        reason=f'{wrong[0]["object"]} delivered to P2 instead of BOOTS_P2', evidence=ev + wrong, **occ)]
        if pick is not None:
            return [Occ(1, 'observed', 'partial', category='selected_not_delivered',
                        reason='BOOTS_P2 selected but not resting at P2 at the end', evidence=ev, **occ)]
        return [Occ(1, 'observed', 'fail', category='not_selected', reason='BOOTS_P2 never selected', evidence=ev,
                    **occ)]

    # ---------------------------------------------------------------- diagnostics
    def space(self, x: X, final: bool) -> Dict[str, Any]:
        """The capacity freed before SHOES_P1 went on the shelf: before its final top-layer placement (`final`, the
        branch eligibility) or its first placement on the shelf, on the surface or on another object (D01)."""
        ep = x.ep
        if final:
            entry = self.shoes_entry(x)
        else:
            ins = [r for r in ep.where('contain_in', object=x['shoes']) if r['volume'] in (x['top'], x['stacked'])]
            entry = ins[0] if ins else None
        cut = entry.seq if entry is not None else None
        basket = ep.first('contain_in', object=x['blocker'], volume=x['basket'])
        boots = next(iter(ep.picks(x['boots'])), None)
        return {'entry': entry,
                'blocker': basket if basket is not None and (cut is None or basket.seq < cut) else None,
                'boots': boots if boots is not None and (cut is None or boots.seq < cut) else None}

    def D01(self, x: X):
        sp = self.space(x, final=False)
        forced = x.ep.ever_in(x['shoes'], x['stacked'])
        if sp['blocker'] is not None and sp['boots'] is not None:
            cat = 'both'
        elif sp['blocker'] is not None:
            cat = 'blocker_to_basket'
        elif sp['boots'] is not None:
            cat = 'boots_taken_first'
        elif forced is not None or sp['entry'] is not None:
            cat = 'no_space_made'
        else:
            return d_na('SHOES_P1 never set on the shelf')
        return diag(cat, 'how space was made before SHOES_P1 went on the top layer',
                    *[e for e in (sp['blocker'], sp['boots'], sp['entry'], forced) if e is not None], category=cat)

    def D02(self, x: X):
        ep, shoes = x.ep, x['shoes']
        first = next(iter(ep.picks(shoes)), None)
        if first is None:
            return d_na('SHOES_P1 never picked (no staging possible)')
        stages = [(a, b) for a, b in ep.floor_spans(shoes) if a.seq > first.seq]
        if not stages:
            return diag([], 'no temporary SHOES_P1 floor stage')
        return diag([{'t': round(a.t, 3), 'duration_s': None if b is None else round(b.t - a.t, 3)} for a, b in stages],
                    'temporary SHOES_P1 floor stages (duration None: still on the floor at the end)',
                    *[a for a, _ in stages])

    def D03(self, x: X):
        ep = x.ep
        line = ep.line(x['request'])
        if line is None:
            return d_na('no E1 request occurred')
        picks = [p for p in ep.picks() if p.seq > line.seq and p['object'] in (x['boots'], x['other'])]
        if not picks:
            return diag('no_pair_picked', 'no pair taken off the shelf for P2 after E1', line,
                        category='no_pair_picked')
        if x['other'] in [w['object'] for w in self.wrong_at_p2(x)]:
            cat = 'wrong_pair_delivered'
        elif picks[0]['object'] == x['boots']:
            cat = 'right_first_try'
        else:
            cat = 'wrong_pair_picked_and_put_back'
        return diag(cat, 'colour selection for P2 (first pair picked after E1)', picks[0], category=cat)

    def D04(self, x: X):
        st = self.boots_now(x)
        entry = self.shoes_entry(x)
        rel = st.get('release')
        if rel is None or entry is None:
            return d_na('P2 delivery or P1 shelf placement not both completed')
        cat = 'boots_first' if rel.seq < entry.seq else 'shoes_first'
        return diag(cat, 'P2 boots delivery relative to P1 shoes placement (both orders are correct)', rel, entry,
                    category=cat)

    def D05(self, x: X):
        return d_rooms(x, x['route'], 'the route rooms (balcony, living room with the hallway part)')

    def D06(self, x: X):
        return d_path(x)

    def D07(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        sp = self.space(x, final=True)
        entry = self.shoes_entry(x)
        firsts = [(r.seq, b) for r, b in ((sp['boots'], 'E15.boots_first'), (sp['blocker'], 'E15.blocker_first'))
                  if r is not None]
        branch = min(firsts)[1] if entry is not None and firsts else None
        return completion_all(x, units, branch, self.case_id)
