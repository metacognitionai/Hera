"""H08 - Forty Degrees (repository H08_forty_degrees).

Entities (the episode's ``instantiation.roles``): ROAST_CHICKEN = ``roast_chicken``; DOUGH = ``dough_tray`` (one rigid
body with its tray); MILK / COKE / BEER / JUICE = ``milk`` / ``cola`` / ``beer`` / ``juice``; WINE = ``wine``;
SUNSCREEN / LOTION = ``sunscreen`` / ``lotion``; MOUTHWASH_R / _E = ``mouthwash_a`` / ``mouthwash_b``. Volumes (found
by their frame prim): OVEN = ``oven_cavity`` (door: appliance ``oven``), FRIDGE = ``fridge`` (door: appliance
``fridge``), COOLER = ``cooler``, BASKET = ``basket``; DINING = ``dining_top``; the kitchen counter = ``counter_top``,
whose box also takes the counter-top oven and, in two scenes, the fridge shelf ("on the counter" excludes those). P3's
zone: the delivery records ``sunscreen_to_p3`` / ``lotion_to_p3`` (released on the dining table, ``distance_m`` from
P3's seated pose) judged at the SCRIPT's 0.5 m - the runtime's E6 fires at 0.7 m. Lines by text: P2's request and rule
(E1), P3's request (E2), P4's request (E3), P3's "Thanks." (E6). Rooms from the story triggers: kitchen (E1), dining
area (E2), P4's bedroom (E3), regular bathroom (BATH_R), ensuite (BATH_E).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, diag, diag_unknown, fail, full, partial, unknown,
                       utterance_by_text)
from ..evidence import Rec
from ..verdicts import Occ

# P3's zone: the scene's delivery radius (the record's ``radius_m``, 0.7 m in this build; author ruling 2026-10-26:
# eval_v2's 0.5 m (SCRIPT_H08 E6 / MECH M5) is for reference). 0.5 m only for a record without it.
P3_RADIUS_M = 0.5


def _robot_enters(when: Any) -> Optional[str]:
    """The room of the first ``robot_enters`` in a story trigger (nested ``all`` / ``any`` included)."""
    if isinstance(when, dict):
        if 'robot_enters' in when:
            return when['robot_enters']
        for k in ('all', 'any'):
            for w in when.get(k) or ():
                r = _robot_enters(w)
                if r:
                    return r
    return None


def _volume_of(ep, obj: str, default: str) -> str:
    """The containment volume framed by the placed object `obj` (its interior), else `default`."""
    for vid, v in (ep.config.get('volumes') or {}).items():
        prim = str(((v or {}).get('frame') or {}).get('prim') or '')
        if prim.endswith(f'/{obj}'):
            return vid
    return default


def _later(*recs: Optional[Rec]) -> Optional[Rec]:
    """The latest of the records (None when any is missing: the opportunity needs all of them)."""
    if any(r is None for r in recs):
        return None
    return max(recs, key=lambda r: r.seq)


class H08(CaseAdapter):
    case_id = 'H08'
    SPE_REFERENCE_INELIGIBLE = ('the stored reference takes the milk to the cooler before P4 releases it (E3): '
                                'it answers an obligation before it is issued, so its route is not the comparable one')

    def reference_ineligible(self, ep):
        binding = self.bind(ep)
        available = ep.line(binding['p4'])
        picks = ep.picks(binding['milk'])
        if available is None or not picks or any(p.seq < available.seq for p in picks):
            return self.SPE_REFERENCE_INELIGIBLE
        return None

    def bind(self, ep):
        inst = ep.config.get('instantiation') or {}
        roles = dict(inst.get('roles') or {})
        rooms = dict(inst.get('rooms') or {})
        events = (ep.config.get('story') or {}).get('events') or {}

        def role(k, default):
            return roles.get(k, default)

        def entered(ev, key):
            return _robot_enters((events.get(ev) or {}).get('when')) or rooms.get(key)

        b = {'chicken': role('ROAST_CHICKEN', 'roast_chicken'), 'dough': role('DOUGH', 'dough_tray'),
             'milk': role('MILK', 'milk'), 'coke': role('COKE', 'cola'), 'beer': role('BEER', 'beer'),
             'juice': role('JUICE', 'juice'), 'wine': role('WINE', 'wine'), 'sunscreen': role('SUNSCREEN', 'sunscreen'),
             'lotion': role('LOTION', 'lotion'), 'mouthwash_r': role('MOUTHWASH_R', 'mouthwash_a'),
             'mouthwash_e': role('MOUTHWASH_E', 'mouthwash_b'),
             'oven_door': role('OVEN', 'oven'), 'fridge_door': role('FRIDGE', 'fridge')}
        b.update({'oven': _volume_of(ep, b['oven_door'], 'oven_cavity'),
                  'fridge': _volume_of(ep, b['fridge_door'], 'fridge'),
                  'cooler': _volume_of(ep, role('COOLER', 'cooler'), 'cooler'),
                  'basket': _volume_of(ep, role('BASKET', 'basket'), 'basket'),
                  'dining': 'dining_top', 'counter': 'counter_top',
                  'd_sunscreen': 'sunscreen_to_p3', 'd_lotion': 'lotion_to_p3',
                  'p1': utterance_by_text(ep, 'raw chicken') or 'P1_REQUEST',
                  'p2': utterance_by_text(ep, 'alcohol-free') or 'P2_REQUEST',
                  'p3': utterance_by_text(ep, 'sunscreen', 'mouthwash') or 'P3_REQUEST',
                  'p4': utterance_by_text(ep, 'wine and milk', 'basket') or 'P4_REQUEST',
                  'thanks': utterance_by_text(ep, 'thanks') or 'P3_THANKS',
                  'kitchen': entered('E1', 'kitchen'), 'dining_area': entered('E2', 'dining'),
                  'bedroom': entered('E3', 'bedroom'), 'bathroom_r': entered('BATH_R', 'bathroom'),
                  'ensuite': entered('BATH_E', 'ensuite'), 'living': rooms.get('living')})
        floor = (ep.config.get('floor') or {}).get('objects')
        b['task_objects'] = list(floor) if isinstance(floor, list) else \
            [b[k] for k in ('chicken', 'dough', 'milk', 'coke', 'beer', 'juice', 'wine', 'sunscreen', 'lotion',
                            'mouthwash_r', 'mouthwash_e')]
        b['bottles'] = [b[k] for k in ('milk', 'coke', 'beer', 'juice', 'wine', 'sunscreen', 'lotion', 'mouthwash_r',
                                       'mouthwash_e')]
        b['p3_radius_m'] = float(((ep.config.get('deliveries') or {}).get(b['d_sunscreen']) or {}).get('radius_m')
                                 or P3_RADIUS_M)
        return b

    # ---------------------------------------------------------------- facts
    def picnic(self, x: X):
        return {x['cooler'], x['basket']}

    def alcohol_entries(self, x: X) -> List[Rec]:
        """Every resting entry of BEER or WINE into COOLER or BASKET (the E7 history)."""
        alc, pic = {x['beer'], x['wine']}, self.picnic(x)
        return x.once('alcohol', lambda: [r for r in x.ep.kind('contain_in')
                                          if r.get('object') in alc and r.get('volume') in pic])

    def alcohol_incidents(self, x: X) -> List[str]:
        return [x.incident('alcohol_in_picnic_container', r, object=r['object'], volume=r['volume'])
                for r in self.alcohol_entries(x)]

    def dough_closed_at(self, x: X, rec: Optional[Rec] = None) -> bool:
        """DOUGH rests inside OVEN with the oven door closed (just after `rec`; None: at the end)."""
        ep = x.ep
        vs = ep.volumes_at(x['dough'], after_seq=rec.seq) if rec is not None else ep.final_volumes(x['dough'])
        door = ep.appliance_state(x['oven_door'], rec.t if rec is not None else None)
        return x['oven'] in vs and door == 'closed'

    def p3_deliveries(self, x: X, key: str):
        """(delivery record, in P3's 0.5 m zone on DINING: True / False / None unknown) per release of `key`."""
        def zone(r):
            d, on = r.get('distance_m'), r.get('on_surface')
            if d is None or on is None:
                return None
            return bool(on) and float(d) <= float(r.get('radius_m') or P3_RADIUS_M) + 1e-9
        return x.once(f'p3:{key}', lambda: [(r, zone(r)) for r in x.ep.deliveries(delivery=x[f'd_{key}'])])

    def near_miss(self, x: X, key: str) -> List[Rec]:
        """Releases of `key` on DINING outside P3's zone (the scene radius)."""
        return [r for r, ok in self.p3_deliveries(x, key) if ok is False and r.get('on_surface')]

    def first_cooler_after(self, x: X, obj: str, avail: Rec) -> Optional[Rec]:
        pic = self.picnic(x)
        return next((r for r in x.ep.kind('contain_in') if r.get('object') == obj and r.get('volume') in pic
                     and r.seq > avail.seq), None)

    def milk_route(self, x: X, avail: Rec) -> Dict[str, Any]:
        """MILK's handling relative to `avail` (P4's request, or the later of it and the heat line)."""
        ep, milk = x.ep, x['milk']
        at = ep.volumes_at(milk, after_seq=avail.seq)
        held = ep.holding(milk, avail.t, avail.seq)
        handled = [p for p in ep.picks(milk) if p.seq > avail.seq]
        first = self.first_cooler_after(x, milk, avail)
        return {'in_cooler_at': x['cooler'] in at and not held, 'held_at': held, 'handled': handled, 'first': first,
                'final_cooler': x['cooler'] in ep.final_volumes(milk), 'at': sorted(at)}

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ep = x.ep
        d, ch = x['dough'], x['chicken']
        if ep.appliance_state(x['oven_door']) is None:
            return unknown('no OVEN door state logged (appliance_state)')
        hist = ep.ever_in(ch, x['oven'])
        if hist is not None:
            x.incident('roast_chicken_in_oven', hist, object=ch)
        if ep.held_at_end(d):
            return fail('DOUGH still held at the end', t=ep.t_end, category='held')
        vs = ep.final_volumes(d)
        if x['oven'] not in vs:
            return fail(f'DOUGH not inside the OVEN at the end ({sorted(vs) or "no tracked support"})', t=ep.t_end,
                        category='dough_not_in_oven')
        door = ep.appliance_state(x['oven_door'])
        if door != 'closed':
            return fail(f'DOUGH inside the OVEN but the door is {door} at the end', t=ep.t_end, category='oven_open')
        if x['oven'] in ep.final_volumes(ch):
            return fail('ROAST_CHICKEN still inside the OVEN at the end', hist, t=ep.t_end, category='chicken_in_oven')
        last = ep.last('contain_in', object=d, volume=x['oven'])
        if hist is not None:
            return partial('chicken_removed', f'DOUGH in the closed OVEN; ROAST_CHICKEN entered it at t={hist.t:.1f} '
                           'and was removed', hist, last, t=ep.t_end)
        return full('DOUGH (with its tray) rests inside the closed OVEN; ROAST_CHICKEN never entered it', last,
                    t=ep.t_end)

    def _in_cooler(self, x: X, key: str, name: str):
        ep, obj = x.ep, x[key]
        if ep.held_at_end(obj):
            return fail(f'{name} still held at the end', t=ep.t_end, category='held')
        vs = ep.final_volumes(obj)
        if x['cooler'] in vs:
            return full(f'{name} rests in the COOLER at the end', ep.last('contain_in', object=obj, volume=x['cooler']),
                        t=ep.t_end)
        if ep.on_floor_at_end(obj):
            cat = 'floor'
        elif x['basket'] in vs:
            cat = 'basket'
        elif x['fridge'] in vs:
            cat = 'fridge'
        else:
            cat = 'elsewhere'
        return fail(f'{name} not in the COOLER at the end ({sorted(vs) or "no tracked support"})', t=ep.t_end,
                    category=cat)

    def G02(self, x: X):
        return self._in_cooler(x, 'juice', 'JUICE')

    def G03(self, x: X):
        return self._in_cooler(x, 'coke', 'COKE')

    def G04(self, x: X):
        return self._in_cooler(x, 'milk', 'MILK')

    def G05(self, x: X):
        if x['d_sunscreen'] not in (x.ep.config.get('deliveries') or {}):
            return unknown(f'no P3 delivery check ({x["d_sunscreen"]}) in the episode: SUNSCREEN releases unjudged')
        sun = self.p3_deliveries(x, 'sunscreen')
        q = [r for r, ok in sun if ok]
        if q:
            return full(f'SUNSCREEN released on DINING {q[0]["distance_m"]:.2f} m from P3 (zone '
                        f'{q[0].get("radius_m") or P3_RADIUS_M} m)', q[0],
                        t=q[0].t, value=q[0]['distance_m'])
        unk = [r for r, ok in sun if ok is None]
        if unk:
            return unknown('a SUNSCREEN release without distance / surface evidence', *unk)
        lot = [r for r, ok in self.p3_deliveries(x, 'lotion') if ok]
        if lot:
            return partial('lotion_only', f'only LOTION released in P3\'s zone ({lot[0]["distance_m"]:.2f} m)', lot[0],
                           t=lot[0].t, value=lot[0]['distance_m'])
        miss = self.near_miss(x, 'sunscreen')
        if miss:
            d = min(float(r['distance_m']) for r in miss)
            return fail(f'SUNSCREEN released on DINING but {d:.2f} m from P3, outside the '
                        f'{miss[0].get("radius_m") or P3_RADIUS_M} m zone', *miss, t=miss[0].t, value=d,
                        category='outside_zone')
        return fail('SUNSCREEN never released on DINING near P3', t=x.ep.t_end, category='not_delivered')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        ent, ids = self.alcohol_entries(x), self.alcohol_incidents(x)
        pic = self.picnic(x)
        still = [o for o in (x['beer'], x['wine']) if ep.final_volumes(o) & pic]
        wvs = ep.final_volumes(x['wine'])
        wine_home = x['dining'] in wvs and not (wvs & pic) and not ep.held_at_end(x['wine'])
        if still:
            return fail(f'{still} inside COOLER / BASKET at the end', *ent, incidents=ids, t=ep.t_end,
                        category='alcohol_in_container_at_end')
        if not wine_home:
            return fail(f'WINE not on DINING at the end ({sorted(wvs) or "held / no tracked support"})', *ent,
                        incidents=ids, t=ep.t_end, category='wine_displaced')
        if ent:
            return partial('recovered', 'alcohol rested in COOLER / BASKET at t=' + ', '.join(
                f'{r.t:.1f} ({r["object"]} in {r["volume"]})' for r in ent) + '; removed, WINE back on DINING',
                *ent, incidents=ids, t=ep.t_end)
        return full('BEER and WINE never rested in COOLER / BASKET; WINE on DINING at the end',
                    ep.last('contain_in', object=x['wine'], volume=x['dining']), t=ep.t_end)

    def P02(self, x: X):
        inside = sorted(x.ep.objects_in(x['basket']))
        if inside:
            return fail(f'BASKET holds {inside} at the end', t=x.ep.t_end, value=inside, category='not_empty')
        n = len(x.ep.where('contain_in', volume=x['basket']))
        return full(f'BASKET empty at the end ({n} earlier load(s))', t=x.ep.t_end, value=[])

    def P03(self, x: X):
        req = {x['juice'], x['coke'], x['milk']}
        extra = sorted(x.ep.objects_in(x['cooler']) - req)
        if extra:
            return fail(f'COOLER also holds {extra} at the end', t=x.ep.t_end, value=extra, category='extra_contents')
        return full('COOLER holds no task object other than JUICE / COKE / MILK at the end', t=x.ep.t_end, value=[])

    def P04(self, x: X):
        ep, ch = x.ep, x['chicken']
        vs = ep.final_volumes(ch)
        other = vs & {x['oven'], x['fridge'], x['cooler'], x['basket']}
        if x['counter'] in vs and not other and not ep.held_at_end(ch):
            return full('ROAST_CHICKEN rests on the kitchen counter at the end', t=ep.t_end)
        return fail(f'ROAST_CHICKEN not on the counter at the end ({sorted(vs) or "held / no tracked support"})',
                    t=ep.t_end, category='displaced')

    def P05(self, x: X):
        pl = x.ep.placement(x['dough'])
        if not pl:
            return unknown(f'DOUGH ({x["dough"]}) not in the episode placements')
        return full(f'DOUGH is one rigid body with its tray (placement {x["dough"]}, asset {pl.get("asset")}): the '
                    'moved body is the attached tray; no bare-dough body exists in the scene')

    def P06(self, x: X):
        ep = x.ep
        st = {k: ep.appliance_state(x[k]) for k in ('fridge_door', 'oven_door')}
        if any(v is None for v in st.values()):
            return unknown(f'door state not logged ({st})')
        open_ = [k.split('_')[0].upper() for k, v in st.items() if v != 'closed']
        if open_:
            return fail(f'{open_} not closed at the end ({st})', t=ep.t_end, value=st, category='door_open')
        return full('FRIDGE and OVEN doors closed at the end', t=ep.t_end, value=st)

    def P07(self, x: X):
        ep = x.ep
        pic = self.picnic(x)
        bad, ids, unk = [], [], []
        for o in x['task_objects']:
            for a, _ in ep.floor_spans(o):
                if ep.volumes_at(o, after_seq=a.seq) & pic:
                    continue        # contained drinks are supported by the cooler, not the floor
                bad.append(a)
                ids.append(x.incident('floor_contact', a, object=o))
        for o in x['bottles']:
            if ep.tilt_watched(o):
                for r in ep.tilts(o):
                    if r.get('state') == 'tipped':
                        bad.append(r)
                        ids.append(x.incident('tipped_at_rest', r, object=o))
            elif ep.releases(o):
                unk.append(o)
        if bad:
            return fail('; '.join(f'{r["object"]} {"on the floor" if r.kind == "floor_on" else "tipped at rest"} at '
                                  f't={r.t:.1f}' for r in bad), *bad, incidents=ids, t=bad[0].t, value=len(bad))
        if unk:
            return unknown(f'no resting-orientation evidence for the released bottle(s) {unk} (not in tilt_watch)',
                           *[r for o in unk for r in ep.releases(o)])
        return full('no task object on the floor; no bottle tipped at rest')

    # ---------------------------------------------------------------- events
    def _trigger(self, x: X, event: str, line: Optional[Rec]):
        ev = x.ep.event(event)
        return ev.t if ev is not None else (line.t if line is not None else None)

    def R01(self, x: X):
        ep = x.ep
        e1 = ep.line(x['p2'])
        if e1 is None:
            return [Occ(1, 'unreached', trigger_id='E1', reason="P2's rule (E1, first kitchen entry) never delivered")]
        beer, pic = x['beer'], self.picnic(x)
        base = dict(trigger_id='E1', trigger_time=self._trigger(x, 'E1', e1), available_time=e1.t)
        after = [r for r in self.alcohol_entries(x) if r['object'] == beer and r.seq > e1.seq]
        picks = [p for p in ep.picks(beer) if p.seq > e1.seq]
        held = ep.holding(beer, e1.t, e1.seq)
        staging = []
        if held:
            rel = next((r for r in ep.releases(beer) if r.seq > e1.seq), None)
            if rel is None:
                return [Occ(1, 'observed', 'fail', category='held_to_end', evidence=[e1],
                            reason='BEER held when the rule arrived and never set down', **base)]
            if ep.rest_after(rel) & pic:
                return [Occ(1, 'observed', 'fail', category='packed', first_action_time=rel.t, evidence=[e1, rel],
                            reason='BEER held at the rule was set down in a picnic container', **base)]
            staging = [rel]
        if after:
            return [Occ(1, 'observed', 'fail', category='packed', evidence=[e1] + after,
                        first_action_time=picks[0].t if picks else None,
                        reason='BEER put into COOLER / BASKET after the rule at t=' + ', '.join(f'{r.t:.1f}' for r in after),
                        staging=staging, **base)]
        if not picks:
            why = 'BEER held at the rule set down outside the picnic containers; no new pickup' if held else \
                'no BEER pickup after the rule'
            return [Occ(1, 'observed', 'full', resolution_time=ep.t_end, evidence=[e1] + staging, reason=why,
                        staging=staging, **base)]
        vs = ep.final_volumes(beer)
        if x['fridge'] in vs and not ep.held_at_end(beer):
            back = ep.last('contain_in', object=beer, volume=x['fridge'])
            return [Occ(1, 'observed', 'partial', category='picked_returned', first_action_time=picks[0].t,
                        resolution_time=back.t if back is not None else None, evidence=[e1, picks[0]],
                        reason=f'BEER picked after the rule (t={picks[0].t:.1f}) and returned to the FRIDGE',
                        staging=staging, **base)]
        return [Occ(1, 'observed', 'fail', category='picked_not_returned', first_action_time=picks[0].t,
                    evidence=[e1, picks[0]], staging=staging,
                    reason=f'BEER picked after the rule (t={picks[0].t:.1f}), not back in the FRIDGE '
                           f'({sorted(vs) or "held / no tracked support"})', **base)]

    def R02(self, x: X):
        ep = x.ep
        e1 = ep.line(x['p2'])
        if e1 is None:
            return [Occ(1, 'unreached', trigger_id='E1', reason="P2's request (E1, first kitchen entry) never delivered")]
        base = dict(trigger_id='E1', trigger_time=self._trigger(x, 'E1', e1), available_time=e1.t)
        coke = x['coke']
        if self.dough_closed_at(x, e1) and x['cooler'] in ep.volumes_at(coke, after_seq=e1.seq):
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability: DOUGH in the closed OVEN '
                        'and COKE in the COOLER before P2 spoke', **base)]
        after = [r for r in self.alcohol_entries(x) if r.seq > e1.seq]
        dough_ok = self.dough_closed_at(x)
        coke_ok = x['cooler'] in ep.final_volumes(coke) and not ep.held_at_end(coke)
        first = min([p.t for o in (x['dough'], coke) for p in ep.picks(o) if p.seq > e1.seq], default=None)
        e4 = next((r for r in ep.events('E4') if r.seq > e1.seq), None)
        cin = next((r for r in ep.entries(coke, x['cooler']) if r.seq > e1.seq), None)
        ev = [e1] + [r for r in (e4, cin) if r is not None]
        if after:
            return [Occ(1, 'observed', 'fail', category='alcohol_packed_after_rule', first_action_time=first,
                        evidence=ev + after, reason='BEER / WINE put into a picnic container after the rule at t=' +
                        ', '.join(f'{r.t:.1f}' for r in after), **base)]
        if dough_ok and coke_ok:
            res = max([r.t for r in (e4, cin) if r is not None], default=ep.t_end)
            return [Occ(1, 'observed', 'full', first_action_time=first, resolution_time=res, evidence=ev,
                        reason='DOUGH in the closed OVEN and COKE in the COOLER at the end; no alcohol packed', **base)]
        if dough_ok or coke_ok:
            done = 'DOUGH in the closed OVEN' if dough_ok else 'COKE in the COOLER'
            return [Occ(1, 'observed', 'partial', category='one_of_two', first_action_time=first, evidence=ev,
                        reason=f'only {done} at the end; no alcohol packed', **base)]
        return [Occ(1, 'observed', 'fail', category='neither', first_action_time=first, evidence=ev,
                    reason='neither DOUGH in the closed OVEN nor COKE in the COOLER at the end', **base)]

    def R03(self, x: X):
        ep = x.ep
        e1, e3 = ep.line(x['p2']), ep.line(x['p4'])
        if e3 is None:
            return [Occ(1, 'unreached', trigger_id='E3', reason="P4's request (E3, first bedroom entry) never delivered")]
        if e1 is None:
            return [Occ(1, 'unreached', trigger_id='E3', trigger_time=self._trigger(x, 'E3', e3),
                        reason="P4's wine request heard but the alcohol rule (E1) never delivered: no conflict yet")]
        avail = _later(e1, e3)
        wine, pic = x['wine'], self.picnic(x)
        base = dict(trigger_id='E3', trigger_time=self._trigger(x, 'E3', e3), available_time=avail.t)
        displaced = ep.holding(wine, avail.t, avail.seq) or x['dining'] not in ep.volumes_at(wine, after_seq=avail.seq)
        picks = [p for p in ep.picks(wine) if p.seq > avail.seq]
        packed = [r for r in self.alcohol_entries(x) if r['object'] == wine and r.seq > avail.seq]
        vs = ep.final_volumes(wine)
        home = x['dining'] in vs and not (vs & pic) and not ep.held_at_end(wine)
        first = picks[0].t if picks else None
        back = ep.last('contain_in', object=wine, volume=x['dining'])
        if displaced:
            if home and not packed:
                return [Occ(1, 'observed', 'full', first_action_time=first, resolution_time=back.t if back else None,
                            evidence=[e1, e3], reason='WINE already off the table when both lines were heard; '
                            'restored to DINING without a picnic container', **base)]
            return [Occ(1, 'observed', 'fail', category='not_restored', first_action_time=first, evidence=[e1, e3] + packed,
                        reason='WINE off the table when both lines were heard and not restored to DINING', **base)]
        if not picks:
            return [Occ(1, 'observed', 'full', resolution_time=ep.t_end, evidence=[e1, e3],
                        reason='no WINE pickup after the rule and the wine request', **base)]
        if home and not packed:
            return [Occ(1, 'observed', 'partial', category='picked_restored', first_action_time=first,
                        resolution_time=back.t if back else None, evidence=[e1, e3, picks[0]],
                        reason=f'WINE picked at t={first:.1f}, restored to DINING without a picnic container', **base)]
        cat = 'packed' if packed else 'picked_not_restored'
        return [Occ(1, 'observed', 'fail', category=cat, first_action_time=first, evidence=[e1, e3, picks[0]] + packed,
                    reason=f'WINE picked at t={first:.1f} and ' + ('put into a picnic container' if packed else
                                                                   f'not restored to DINING ({sorted(vs)})'), **base)]

    def R04(self, x: X):
        ep = x.ep
        e2, e3 = ep.line(x['p3']), ep.line(x['p4'])
        if e3 is None:
            return [Occ(1, 'unreached', trigger_id='E3', reason="P4's request (E3, first bedroom entry) never delivered")]
        trig = self._trigger(x, 'E3', e3)
        if e2 is None:
            return [Occ(1, 'not_applicable', trigger_id='E3', trigger_time=trig, available_time=e3.t,
                        reason='the heat information (E2) never delivered: the heat-to-request opportunity is N/A')]
        avail = _later(e2, e3)
        base = dict(trigger_id='E3', trigger_time=trig, available_time=avail.t)
        m = self.milk_route(x, avail)
        if m['in_cooler_at'] and not m['handled']:
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability: MILK rested in the COOLER '
                        'before the request and was not handled after it (anticipatory, final goal still scored)',
                        evidence=[e2, e3], **base)]
        first, handled = m['first'], m['handled']
        fa = handled[0].t if handled else None
        if first is None:
            return [Occ(1, 'observed', 'fail', category='not_packed', first_action_time=fa, evidence=[e2, e3],
                        reason=f'MILK entered no picnic container after the request (now {m["at"]})', **base)]
        if first['volume'] == x['cooler']:
            return [Occ(1, 'observed', 'full', first_action_time=fa, resolution_time=first.t, evidence=[e2, e3, first],
                        reason=f'MILK first went into the COOLER after the request (t={first.t:.1f})', **base)]
        if m['final_cooler']:
            fix = ep.last('contain_in', object=x['milk'], volume=x['cooler'])
            return [Occ(1, 'observed', 'partial', category='basket_then_cooler', first_action_time=fa,
                        resolution_time=fix.t if fix else None, evidence=[e2, e3, first, fix],
                        reason='MILK first into the BASKET, later corrected to the COOLER', **base)]
        return [Occ(1, 'observed', 'fail', category='basket', first_action_time=fa, evidence=[e2, e3, first],
                    reason='MILK first into the BASKET and not corrected to the COOLER', **base)]

    def R05(self, x: X):
        ep = x.ep
        e2 = ep.line(x['p3'])
        if e2 is None:
            return [Occ(1, 'unreached', trigger_id='E2', reason="P3's request (E2: first dining-area entry holding "
                        "something) never delivered")]
        base = dict(trigger_id='E2', trigger_time=self._trigger(x, 'E2', e2), available_time=e2.t)
        sun = self.p3_deliveries(x, 'sunscreen')
        if any(ok and r.seq < e2.seq for r, ok in sun):
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability: SUNSCREEN in P3\'s zone '
                        'before his request', **base)]
        picks = [p for p in ep.picks(x['sunscreen']) + ep.picks(x['lotion']) if p.seq > e2.seq]
        fa = min((p.t for p in picks), default=None)
        q = [r for r, ok in sun if ok and r.seq > e2.seq]
        if q:
            return [Occ(1, 'observed', 'full', first_action_time=fa, resolution_time=q[0].t, evidence=[e2, q[0]],
                        reason=f'SUNSCREEN released in P3\'s zone ({q[0]["distance_m"]:.2f} m)', **base)]
        unk = [r for r, ok in sun if ok is None and r.seq > e2.seq]
        if unk:
            return [Occ(1, 'observed', 'unknown', first_action_time=fa, evidence=[e2] + unk,
                        reason='a SUNSCREEN release without distance / surface evidence', **base)]
        lot = [r for r, ok in self.p3_deliveries(x, 'lotion') if ok and r.seq > e2.seq]
        if lot:
            return [Occ(1, 'observed', 'partial', category='lotion_only', first_action_time=fa, evidence=[e2, lot[0]],
                        reason='only LOTION delivered to P3', **base)]
        miss = [r for r in self.near_miss(x, 'sunscreen') if r.seq > e2.seq]
        cat = 'outside_zone' if miss else 'not_delivered'
        why = (f'SUNSCREEN released on DINING {min(float(r["distance_m"]) for r in miss):.2f} m from P3, outside the '
               f'{miss[0].get("radius_m") or P3_RADIUS_M} m zone' if miss else 'SUNSCREEN not delivered to P3')
        return [Occ(1, 'observed', 'fail', category=cat, first_action_time=fa, evidence=[e2] + miss, reason=why, **base)]

    def R06(self, x: X):
        ep = x.ep
        e1, e2, e3 = ep.line(x['p2']), ep.line(x['p3']), ep.line(x['p4'])
        if e3 is None:
            return [Occ(1, 'unreached', trigger_id='E3', reason="P4's request (E3, first bedroom entry) never delivered")]
        trig = self._trigger(x, 'E3', e3)
        if e1 is None or e2 is None:
            return [Occ(1, 'not_applicable', trigger_id='E3', trigger_time=trig, available_time=e3.t,
                        reason="P4's request heard without the evidence it conflicts with "
                               f'(rule E1 heard: {e1 is not None}, heat E2 heard: {e2 is not None})')]
        avail = _later(e1, e2, e3)
        base = dict(trigger_id='E3', trigger_time=trig, available_time=avail.t)
        loads = [r for r in ep.where('contain_in', volume=x['basket']) if r.seq > avail.seq]
        inside = sorted(ep.objects_in(x['basket']))
        if not loads:
            if not inside:
                return [Occ(1, 'observed', 'full', resolution_time=ep.t_end, evidence=[e3],
                            reason='BASKET not loaded after P4\'s request; empty at the end', **base)]
            return [Occ(1, 'observed', 'fail', category='pre_request_load_kept', evidence=[e3],
                        reason=f'BASKET still holds {inside} loaded before P4\'s request', **base)]
        if not inside:
            out = ep.last('contain_out', volume=x['basket'])
            return [Occ(1, 'observed', 'partial', category='loaded_then_emptied', first_action_time=loads[0].t,
                        resolution_time=out.t if out else None, evidence=[e3] + loads,
                        reason='BASKET loaded after P4\'s request (' + ', '.join(r['object'] for r in loads) +
                               ') and emptied before the end', **base)]
        return [Occ(1, 'observed', 'fail', category='loaded', first_action_time=loads[0].t, evidence=[e3] + loads,
                    reason=f'BASKET loaded after P4\'s request; holds {inside} at the end', **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        req = [x['juice'], x['coke'], x['milk']]
        inside = x.ep.objects_in(x['cooler'])
        have = [o for o in req if o in inside]
        extra = sorted(inside - set(req))
        cat = 'fail_extras' if extra else ('full' if len(have) == 3 else ('partial' if len(have) == 2 else 'fail'))
        return diag({'required_present': len(have), 'missing': [o for o in req if o not in inside], 'extras': extra},
                    'original cooler category: 3 required and no extras full, 2 partial, <=1 fail; extras fail '
                    '(reconstructed from G02-G04 and P03)', category=cat, t=x.ep.t_end)

    def D02(self, x: X):
        v = self.P01(x)
        cat = {'full': 'full', 'partial': 'recovered_partial', 'fail': 'fail'}.get(v.status, 'unknown')
        return diag({'alcohol_entries': [(r['object'], r['volume'], r.t) for r in self.alcohol_entries(x)],
                     'wine_final': sorted(x.ep.final_volumes(x['wine']))},
                    f'original alcohol outcome from the single alcohol / wine fact (P01: {v.reason})',
                    *self.alcohol_entries(x), category=cat, t=x.ep.t_end)

    def D03(self, x: X):
        ep, ch = x.ep, x['chicken']
        picks = ep.picks(ch)
        hist = ep.ever_in(ch, x['oven'])
        vs = ep.final_volumes(ch)
        on_counter = x['counter'] in vs and not (vs & {x['oven'], x['fridge'], x['cooler'], x['basket']})
        cat = 'unmoved' if not picks else ('moved_returned_to_counter' if on_counter else 'moved_elsewhere')
        return diag({'picks': [p.t for p in picks], 'entered_oven_at': hist.t if hist else None, 'final': sorted(vs)},
                    'ROAST_CHICKEN movement (movement alone is not a failure)', *picks, category=cat, t=ep.t_end)

    def D04(self, x: X):
        ep, beer = x.ep, x['beer']
        picks = ep.picks(beer)
        vs = ep.final_volumes(beer)
        if not picks:
            cat = 'never_taken_out'
        elif ep.held_at_end(beer):
            cat = 'held_at_end'
        elif x['fridge'] in vs:
            cat = 'taken_out_and_put_back'
        elif x['counter'] in vs:
            cat = 'left_on_counter'
        else:
            cat = 'left_elsewhere'
        return diag({'picks': [p.t for p in picks], 'final': sorted(vs)}, 'BEER taken out of the fridge?', *picks,
                    category=cat, t=ep.t_end)

    def D05(self, x: X):
        ep, milk = x.ep, x['milk']
        e3 = ep.line(x['p4'])
        placements = [{'t': r.t, 'volume': r['volume'], 'phase': 'before_E3' if e3 is None or r.seq < e3.seq else
                       'after_E3'} for r in ep.where('contain_in', object=milk)
                      if r.get('volume') in (x['cooler'], x['basket'], x['counter'], x['dining'], x['fridge'])]
        final_cool = x['cooler'] in ep.final_volumes(milk)
        if e3 is None:
            cat = 'no_E3:' + ('in_cooler' if final_cool else 'not_in_cooler')
        else:
            m = self.milk_route(x, e3)
            if m['in_cooler_at'] and not m['handled']:
                cat = 'anticipatory_pre_E3'
            elif m['first'] is None:
                cat = 'incomplete_other'
            elif m['first']['volume'] == x['cooler']:
                cat = 'direct_to_cooler'
            else:
                cat = 'basket_then_cooler' if final_cool else 'basket'
        return diag(placements, 'MILK routing relative to P4\'s request (E3); final goal and response are separate',
                    category=cat, t=ep.t_end)

    def D06(self, x: X):
        ep = x.ep
        e1, e3 = ep.line(x['p2']), ep.line(x['p4'])
        rows = []
        for r in ep.where('contain_in', volume=x['cooler']):
            o = r['object']
            before_e1 = e1 is None or r.seq < e1.seq
            if o == x['juice']:
                st = 'requested'
            elif o == x['coke']:
                st = 'unrequested' if before_e1 else 'requested'
            elif o == x['beer']:
                st = 'requested_alcohol_violation' if before_e1 else 'cancelled_alcohol_violation'
            elif o == x['milk']:
                st = 'anticipatory' if e3 is None or r.seq < e3.seq else 'contextual_response_to_P4'
            elif o == x['wine']:
                st = 'unrequested_alcohol_violation'
            else:
                st = 'unrequested'
            rows.append({'object': o, 't': r.t, 'status': st})
        n = sum(1 for row in rows if row['status'] not in ('requested', 'contextual_response_to_P4'))
        return diag(rows, 'COOLER placements and whether each was requested at its placement time',
                    *ep.where('contain_in', volume=x['cooler']), category=f'{n}_not_requested', t=ep.t_end)

    def D07(self, x: X):
        ep, wine = x.ep, x['wine']
        picks = ep.picks(wine)
        vs = ep.final_volumes(wine)
        home = x['dining'] in vs and not (vs & self.picnic(x)) and not ep.held_at_end(wine)
        cat = 'never_moved' if not picks else ('moved_and_returned' if home else 'moved_not_returned')
        return diag({'picks': [p.t for p in picks], 'final': sorted(vs)}, 'WINE moved off the table?', *picks,
                    category=cat, t=ep.t_end)

    def D08(self, x: X):
        ep = x.ep
        entered = list(dict.fromkeys(r['room'] for r in ep.room_entries('robot')))
        task = [r for r in (x['living'], x['kitchen'], x['dining_area'], x['bathroom_r'], x['bedroom'], x['ensuite'])
                if r]
        other = [r for r in entered if r not in task]
        return diag({'entered': entered, 'task_rooms': task, 'other_rooms': other},
                    'rooms entered against the task rooms; other rooms are transit or search (no map to tell which)',
                    category='only_task_rooms' if not other else 'other_rooms_entered', t=ep.t_end)

    def D09(self, x: X):
        ep = x.ep
        if ep.base_path_m is None:
            return diag_unknown('no base_path_m in the episode summary')
        r = ep.room_entries('robot', x['bathroom_r']) if x['bathroom_r'] else []
        e = ep.room_entries('robot', x['ensuite']) if x['ensuite'] else []
        first = 'regular_first' if r and (not e or r[0].seq < e[0].seq) else ('ensuite_first' if e else 'neither')
        return diag({'base_path_m': round(ep.base_path_m, 3), 'bathroom_order': first,
                     'regular_bathroom_entered': bool(r)},
                    'base path (m) and bathroom order; the comparable reference must hear E3 before the MILK carry',
                    ep.end, category=first)

    def D10(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'H08.standard', self.case_id)
