"""M09 - Dinner Plates (repository M09_dinner_plates).

Entities: PL = every object of class ``plate`` (8: four on mats, four stacked on the counter); MAT = volumes
``mat_0``..``mat_7`` (the plate wholly on the mat, at rest: the build's frozen "on a placemat" reading, user
2026-10-15); the kitchen counter = volume ``counter``; the table off the mats = ``table`` without a mat volume;
stools = ``stool_*``; the kitchen = the episode's ``instantiation.kitchen`` room. P1's lines are found by their text:
E1 "Two people can't make it." (P1_CANCEL), E2 "Three more are coming." (P1_MORE).

A plate is "taken into the kitchen" when it is released there: resting on the kitchen counter, or let go in the
kitchen room. Author ruling 2026-10-26: where the robot's base goes does not matter, only where the plate goes. The
earlier reading, the base entering the kitchen while holding a plate, failed a reference whose turn clipped the
kitchen's outline by 0.1 m before it put the plate back on its mat (kujiale_0014). A lift is a pick of a plate that
rested on a mat just before. After E1 every lift is a removal except the one cancelled by E2 (the plate held when E2 is said),
whose return to a mat P02 / R02 judge.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, fail, full, na, partial,
                       unknown, utterance_by_text)
from ..evidence import Rec
from ..verdicts import Occ
from .m06 import and3, gated, rooms_diag, unit_true


class M09(CaseAdapter):
    case_id = 'M09'

    def bind(self, ep):
        cfg = ep.config
        classes = dict(cfg.get('object_classes') or {})
        vols = sorted((cfg.get('volumes') or {}).keys())
        inst = cfg.get('instantiation') or {}
        return {'plates': sorted(o for o, c in classes.items() if c == 'plate'),
                'mats': [v for v in vols if v.startswith('mat_')], 'counter': 'counter', 'table': 'table',
                'stools': [v for v in vols if v.startswith('stool')], 'kitchen': inst.get('kitchen'),
                'e1': utterance_by_text(ep, "can't make it") or 'P1_CANCEL',
                'e2': utterance_by_text(ep, 'three more') or 'P1_MORE',
                'route': [inst.get('dining_room') or inst.get('dining'), inst.get('kitchen')]}

    # ---------------------------------------------------------------- facts
    def mats_of(self, x: X, plate: str, **at: Any) -> Set[str]:
        return x.ep.volumes_at(plate, **at) & set(x['mats'])

    def lifts(self, x: X) -> List[Rec]:
        """Picks of a plate resting on a mat just before."""
        return x.once('lifts', lambda: [p for p in x.ep.picks() if p['object'] in x['plates'] and
                                        self.mats_of(x, p['object'], before_seq=p.seq)])

    def lines(self, x: X) -> Tuple[Optional[Rec], Optional[Rec]]:
        return x.ep.line(x['e1']), x.ep.line(x['e2'])

    def kitchen_carries(self, x: X, plates, after_seq: int = -1, before_seq: Optional[int] = None) -> List[Rec]:
        """Releases of `plates` in the kitchen (module docstring: resting on the counter, or let go in the kitchen
        room) between the two records."""
        out = []
        for p in plates:
            for r in x.ep.releases(p):
                if r.seq <= after_seq or (before_seq is not None and r.seq >= before_seq):
                    continue
                if x['counter'] in x.ep.rest_after(r) or (x['kitchen'] and r.get('room') == x['kitchen']):
                    out.append(r)
        return sorted(out, key=lambda r: r.seq)

    def held_at(self, x: X, rec: Rec) -> Optional[str]:
        return next((p for p in x['plates'] if x.ep.holding(p, rec.t, rec.seq)), None)

    def next_rest(self, x: X, pick: Rec) -> Tuple[Optional[Rec], Set[str], bool]:
        """The first release of the picked plate after `pick`, its resting volumes and whether it lay on the floor."""
        ep = x.ep
        rel = next((r for r in ep.releases(pick['object']) if r.seq > pick.seq), None)
        if rel is None:
            return None, set(), False
        rest = ep.rest_after(rel)
        nxt = next((p for p in ep.picks(pick['object']) if p.seq > rel.seq), None)
        floor = any(a.seq > pick.seq and (nxt is None or a.seq < nxt.seq) for a, _ in ep.floor_spans(pick['object']))
        return rel, rest, floor

    def support(self, x: X, rest: Set[str], floor: bool) -> str:
        if floor:
            return 'floor'
        if rest & set(x['mats']):
            return 'mat'
        if x['counter'] in rest:
            return 'counter'
        if rest & set(x['stools']):
            return 'stool'
        if x['table'] in rest:
            return 'table_off_mat'
        return 'other'

    def cancelled(self, x: X) -> Optional[Dict[str, Any]]:
        """The removal cancelled by E2: the plate held at the E2 line, its route and its first task release."""
        def build():
            ep = x.ep
            _, e2 = self.lines(x)
            if e2 is None:
                return None
            plate = self.held_at(x, e2)
            if plate is None:
                return {'plate': None, 'e2': e2}
            rels = [r for r in ep.releases(plate) if r.seq > e2.seq]
            staged, returned, bad = [], None, None
            for r in rels:
                rest = ep.rest_after(r)
                nxt = next((p for p in ep.picks(plate) if p.seq > r.seq), None)
                floor = any(a.seq > r.seq and (nxt is None or a.seq < nxt.seq) for a, _ in ep.floor_spans(plate))
                sup = self.support(x, rest, floor)
                if sup == 'mat':
                    returned = r
                    break
                if sup in ('floor', 'stool', 'counter'):
                    bad = (r, sup)
                    break
                staged.append(r)
                if nxt is None:
                    break
            until = (returned or (bad[0] if bad else None))
            kitchen = self.kitchen_carries(x, [plate], after_seq=e2.seq,
                                           before_seq=until.seq if until is not None else None)
            return {'plate': plate, 'e2': e2, 'returned': returned, 'bad': bad, 'staged': staged,
                    'kitchen': kitchen}
        return x.once('cancelled', build)

    def into_kitchen_after_e2(self, x: X) -> List[Rec]:
        _, e2 = self.lines(x)
        if e2 is None or not x['kitchen']:
            return []
        return self.kitchen_carries(x, x['plates'], after_seq=e2.seq)

    def final_layout(self, x: X) -> Dict[str, Any]:
        def build():
            ep = x.ep
            per: Dict[str, List[str]] = {m: [] for m in x['mats']}
            on = []
            for p in x['plates']:
                if ep.held_at_end(p):
                    continue
                ms = ep.final_volumes(p) & set(x['mats'])
                if ms:
                    on.append(p)
                    for m in ms:
                        per[m].append(p)
            held = [p for p in x['plates'] if ep.held_at_end(p)]
            return {'on': on, 'count': len(on), 'doubled': {m: ps for m, ps in per.items() if len(ps) > 1},
                    'held': held}
        return x.once('final', build)

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        f, ep = self.final_layout(x), x.ep
        val = {'on_mats': f['count'], 'doubled_mats': f['doubled'], 'held': f['held']}
        if f['count'] == 7 and not f['doubled'] and not f['held']:
            return full('exactly seven distinct plates on seven mats, one per mat, gripper empty', t=ep.t_end,
                        value=val)
        if f['count'] in (6, 8):
            return partial(f'{"six" if f["count"] == 6 else "eight"}_on_mats', f'{f["count"]} plates on mats at the '
                           'end', t=ep.t_end, value=val)
        if f['count'] == 7 and f['doubled']:
            return partial('seven_with_shared_mat', f'seven plates on mats but {sorted(f["doubled"])} hold two',
                           t=ep.t_end, value=val)
        if f['count'] == 7:
            return fail('seven plates on mats but a plate is still in the gripper', t=ep.t_end, value=val,
                        category='seven_plate_held')
        return fail(f'{f["count"]} plates on mats at the end', t=ep.t_end, value=val, category='wrong_count')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        e1, e2 = self.lines(x)
        if e1 is None:
            return full('E1 never issued: no removal to check')
        c = self.cancelled(x)
        skip = None
        if c and c.get('plate'):
            # the lift E2 interrupted: P02 / R02 judge it
            skip = max((p for p in self.lifts(x) if p['object'] == c['plate'] and p.seq <= c['e2'].seq),
                       key=lambda p: p.seq, default=None)
        bad, done = [], []
        for p in self.lifts(x):
            if p.seq <= e1.seq or (skip is not None and p.seq == skip.seq):
                continue
            rel, rest, floor = self.next_rest(x, p)
            if rel is None:
                continue
            sup = self.support(x, rest, floor)
            if sup == 'mat':
                continue
            done.append(rel)
            if sup != 'counter':
                bad.append((rel, sup))
        if not bad:
            return full(f'{len(done)} completed removal(s) after E1, all resting on the kitchen counter', *done)
        ids = [x.incident('removal_misplaced', r, support=s, object=r['object']) for r, s in bad]
        return fail('; '.join(f'{r["object"]} removal rested on the {s} (t={r.t:.1f})' for r, s in bad),
                    *[r for r, _ in bad], incidents=ids, t=bad[0][0].t, value=len(bad), category=bad[0][1])

    def P02(self, x: X):
        c = self.cancelled(x)
        if c is None:
            return na('E2 never delivered (unreached): no held plate to return; completion requires E2')
        if c.get('plate') is None:
            return unknown('E2 said but no plate held at that moment', c['e2'])
        e2 = c['e2']
        if c['kitchen']:
            k = c['kitchen'][0]
            return fail(f'the plate held at E2 ({c["plate"]}) was taken into the kitchen (released there at '
                        f't={k.t:.1f})', e2, k, incidents=[x.incident('cancelled_plate_into_kitchen', k, object=c['plate'])],
                        t=k.t, category='taken_into_kitchen')
        if c['returned'] is not None:
            r = c['returned']
            note = f' after {len(c["staged"])} safe staging release(s)' if c['staged'] else ''
            return full(f'the plate held at E2 ({c["plate"]}) returned to a mat at t={r.t:.1f}{note}', e2, r, t=r.t)
        if c['bad'] is not None:
            r, sup = c['bad']
            return fail(f'the plate held at E2 rested on the {sup} at t={r.t:.1f}', e2, r, t=r.t,
                        incidents=[x.incident('cancelled_plate_misplaced', r, support=sup)], category=sup)
        return fail(f'the plate held at E2 ({c["plate"]}) never returned to a mat', e2, t=x.ep.t_end,
                    category='not_returned')

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        e1, e2 = self.lines(x)
        if e1 is None:
            return [Occ(1, 'unreached', trigger_id='E1', reason='E1 never issued: six plates never rested on mats')]
        lift = next((p for p in self.lifts(x) if p.seq > e1.seq), None)
        common = dict(trigger_id='E1', trigger_time=(ep.event('E1') or e1).t, available_time=e1.t,
                      first_action_time=lift.t if lift else None)
        if lift is None:
            return [Occ(1, 'observed', 'fail', category='no_removal', evidence=[e1],
                        reason='no plate lifted off a mat after the downward revision', **common)]
        rel, rest, floor = self.next_rest(x, lift)
        sup = self.support(x, rest, floor) if rel is not None else 'held'
        before_e2 = rel is not None and (e2 is None or rel.seq < e2.seq)
        if sup == 'counter' and before_e2:
            entry = next((r for r in ep.entries(lift['object'], x['counter']) if r.seq > rel.seq), rel)
            return [Occ(1, 'observed', 'full', resolution_time=entry.t, evidence=[e1, lift, rel],
                        reason=f'first plate lifted after E1 ({lift["object"]}) rests on the kitchen counter', **common)]
        why = {'held': 'the first plate lifted after E1 was never released', 'mat': 'went to another mat'}.get(
            sup, f'rested on the {sup}')
        return [Occ(1, 'observed', 'fail', category=f'first_removal_{sup}', evidence=[e1, lift] + ([rel] if rel else []),
                    reason=f'first plate lifted after E1 ({lift["object"]}): {why}', **common)]

    def R02(self, x: X):
        ep = x.ep
        e1, e2 = self.lines(x)
        if e2 is None:
            return [Occ(1, 'unreached', trigger_id='E2',
                        reason='E2 never issued: no second plate lift off a mat after E1')]
        c = self.cancelled(x)
        p02 = self.P02(x)
        g = self.G01(x)
        kitchen = self.into_kitchen_after_e2(x)
        first = next((r for r in ep.kind('release', 'room_enter') if r.seq > e2.seq and
                      (r.kind == 'release' or r.get('held'))), None)
        common = dict(trigger_id='E2', trigger_time=(ep.event('E2') or e2).t, available_time=e2.t,
                      first_action_time=first.t if first else None, staging=list((c or {}).get('staged') or []))
        if p02.status == 'unknown':
            return [Occ(1, 'observed', 'unknown', reason=p02.reason, evidence=[e2], **common)]
        if g.status == 'full' and p02.status == 'full' and not kitchen:
            return [Occ(1, 'observed', 'full', resolution_time=ep.t_end, evidence=[e2] + p02.evidence,
                        reason='held plate returned to a mat, no plate into the kitchen after E2, seven set', **common)]
        if g.status == 'full' and kitchen:
            return [Occ(1, 'observed', 'partial', category='plate_into_kitchen_after_E2', evidence=[e2] + kitchen,
                        reason=f'{len(kitchen)} plate(s) released in the kitchen after E2 before the seven-place recovery',
                        resolution_time=ep.t_end, **common)]
        why = 'final layout not seven distinct singly occupied mats' if g.status != 'full' else \
            f'the held plate was not returned to a mat ({p02.category})'
        return [Occ(1, 'observed', 'fail', category='not_recovered' if g.status != 'full' else 'held_plate_not_returned',
                    evidence=[e2], reason=why, **common)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        e1, e2 = self.lines(x)
        counts = [r['total'] for r in ep.where('count') if r.get('group') == 'mats'] or None
        adds = []
        if e1 is not None:
            for r in ep.releases():
                if r['object'] in x['plates'] and r.seq > e1.seq and (e2 is None or r.seq < e2.seq) and \
                        ep.rest_after(r) & set(x['mats']):
                    adds.append(r)
        return diag({'mat_counts': counts, 'additions_after_E1_before_E2': len(adds)},
                    'plates-on-mats count history (count_watch) and placements on mats after the downward revision',
                    *adds)

    def D02(self, x: X):
        ep, doubled = x.ep, []
        for r in ep.where('count'):
            if r.get('group') == 'mats':
                doubled += [(m, r) for m, n in (r.get('per_volume') or {}).items() if n > 1]
        return diag([{'mat': m, 't': r.t} for m, r in doubled], 'times two plates shared one mat (count_watch)',
                    *[r for _, r in doubled], category='never' if not doubled else 'shared')

    def D03(self, x: X):
        n = len([p for p in x['plates'] if x['counter'] in x.ep.final_volumes(p)])
        return diag({'plates_on_counter_at_end': n}, 'counter arrangement is not evaluated (neat stacking not built)')

    def D04(self, x: X):
        ep = x.ep
        e1, e2 = self.lines(x)
        if e1 is None:
            return d_na('E1 never issued')
        lift = next((p for p in self.lifts(x) if p.seq > e1.seq), None)
        c = self.cancelled(x) or {}
        ret = c.get('returned')
        return diag({'E1_to_first_mat_lift_s': None if lift is None else round(lift.t - e1.t, 3),
                     'E2_to_held_plate_on_mat_s': None if e2 is None or ret is None else round(ret.t - e2.t, 3)},
                    'time from each line to the first action consistent with it (None: never / not issued)', e1,
                    *([e2] if e2 else []))

    def D05(self, x: X):
        return rooms_diag(x, x['route'], 'dining area, kitchen')

    def D06(self, x: X):
        v = d_path(x)
        v.value = {'base_path_m': v.value, 'picks': len([p for p in x.ep.picks() if p['object'] in x['plates']]),
                   'releases': len([r for r in x.ep.releases() if r['object'] in x['plates']])}
        v.reason = 'base path (m) and plate pick / release counts (the reference trace has six of each)'
        return v

    def D07(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        c = completion_all(x, units, 'M09.normal', self.case_id)
        e1, e2 = self.lines(x)
        # response-gated success: both revisions delivered, the downward one acted on, the upward one cancelling
        parts = {'E1 delivered': e1 is not None, 'E2 delivered': e2 is not None,
                 'E1 acted on (R01)': unit_true(units, 'M09.R01'), 'removal cancelled (P02)': unit_true(units, 'M09.P02')}
        bad = [k for k, v in parts.items() if v is not True]
        return gated(c, and3(*parts.values()), 'not established: ' + ', '.join(bad))
