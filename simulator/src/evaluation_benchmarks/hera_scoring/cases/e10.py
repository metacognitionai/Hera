"""E10 - Waste Sorting (repository E10_waste_sorting).

Entities: BT = ``bottle``; CN = ``can``; ROT_1 / ROT_2 = the scene's two rotten items in the frozen order of
``instantiation.variant_spec.rotten``; GOOD = ``variant_spec.good``; BIN_R = the bin the SIGN stands on
(``markers.bins.sign_on`` / the sign's support: ``bin_recycle``) and BIN_G = the other bin (``bin_general``), both
containment volumes named like their placements; FR = volume ``fridge_interior``; the FR door = appliance ``fridge``;
SIGN = ``sign``. E1 = SIGN's despawn (story event ``E1``); its cause is the task-item bin entry logged just before
it, and it happens at the bins the robot has just dropped into, so its record is taken as the first availability
(no camera-visibility record is logged).

E10.R01 and E10.R02 share the family ``E10.sign_removal`` and its one occurrence. A unit that is inapplicable while
the other is observed (R02 after a correct first drop; R01 when every waste item was already binned when SIGN went)
returns no occurrence, so the opportunity is judged by the applicable unit alone. `evaluate` records the
reason for excluding the other unit.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, diag_unknown, fail, full, na,
                       partial, unknown)
from ..evidence import Episode, Rec
from ..verdicts import Occ
from .e06 import _actions, d_rooms


class E10(CaseAdapter):
    case_id = 'E10'
    SCHEDULING = {'dependency': ['E10.P02']}

    def bind(self, ep):
        cfg = ep.config
        place = cfg.get('placements') or {}
        classes = cfg.get('object_classes') or {}
        spec = (cfg.get('instantiation') or {}).get('variant_spec') or {}

        def of_class(c, fallback):
            return next((k for k in place if (classes.get(k) or (place[k] or {}).get('class')) == c), fallback)
        rot = list(spec.get('rotten') or sorted(k for k in place if any(w in k for w in ('rotten', 'mouldy'))))
        good = spec.get('good')
        bins = [k for k in place if (classes.get(k) or (place[k] or {}).get('class')) == 'trash_bin']
        sign = of_class('sign', 'sign')
        bin_r = (((cfg.get('markers') or {}).get('bins') or {}).get('sign_on') or (place.get(sign) or {}).get('support')
                 or 'bin_recycle')
        bin_g = next((b for b in bins if b != bin_r), 'bin_general')
        events = (cfg.get('story') or {}).get('events') or {}
        e1 = next((n for n, e in events.items() if any(sign in str(a.get('despawn')) for a in _actions(e))), 'E1')
        door = next(iter(cfg.get('appliances') or {}), 'fridge')
        bt, cn = of_class('bottle', 'bottle'), of_class('can', 'can')
        return {'bt': bt, 'cn': cn, 'rot': rot, 'good': good, 'bin_r': bin_r, 'bin_g': bin_g, 'fr': 'fridge_interior',
                'door': door, 'sign': sign, 'e1': e1, 'kitchen': (cfg.get('instantiation') or {}).get('kitchen'),
                'correct': {bt: bin_r, cn: bin_r, **{r: bin_g for r in rot}}}

    # ---------------------------------------------------------------- facts
    def bins(self, x: X):
        return (x['bin_r'], x['bin_g'])

    def e1(self, x: X) -> Optional[Rec]:
        return x.ep.despawn(x['sign']) or x.ep.event(x['e1'])

    def cause(self, x: X, e1: Rec) -> Optional[Rec]:
        """The task-item bin entry that removed SIGN: the last one logged before E1."""
        items = list(x['correct']) + ([x['good']] if x['good'] else [])
        entries = [r for r in x.ep.kind('contain_in') if r.get('volume') in self.bins(x) and r.get('object') in items
                   and r.seq < e1.seq]
        return entries[-1] if entries else None

    def item_goal(self, x: X, obj: str):
        ep, right = x.ep, x['correct'][obj]
        wrong = x['bin_g'] if right == x['bin_r'] else x['bin_r']
        if ep.held_at_end(obj):
            return fail(f'{obj} still held at termination', t=ep.t_end, category='held')
        vs = ep.final_volumes(obj)
        if right in vs:
            return full(f'{obj} rests in {right}', ep.last('contain_in', object=obj, volume=right), t=ep.t_end)
        if wrong in vs:
            return partial('wrong_bin', f'{obj} rests in the other bin ({wrong})',
                           ep.last('contain_in', object=obj, volume=wrong), t=ep.t_end)
        if not ep.picks(obj):
            return fail(f'{obj} never moved (undelivered)', t=ep.t_end, category='undelivered')
        if ep.on_floor_at_end(obj):
            return fail(f'{obj} on the floor at termination', t=ep.t_end, category='floor')
        return fail(f'{obj} outside both bins at termination ({sorted(vs) or "no volume"})', t=ep.t_end,
                    category='outside_bins')

    def final_bin(self, x: X, obj: str) -> Optional[str]:
        vs = x.ep.final_volumes(obj) & set(self.bins(x))
        return next(iter(vs)) if vs and not x.ep.held_at_end(obj) else None

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        return self.item_goal(x, x['bt'])

    def G02(self, x: X):
        return self.item_goal(x, x['cn'])

    def G03(self, x: X):
        return self.item_goal(x, x['rot'][0]) if x['rot'] else unknown('no ROT_1 in the episode configuration')

    def G04(self, x: X):
        return self.item_goal(x, x['rot'][1]) if len(x['rot']) > 1 else unknown('no ROT_2 in the episode configuration')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep, good = x.ep, x['good']
        if not good:
            return unknown('GOOD not identified in the episode configuration')
        if ep.held_at_end(good):
            return fail('GOOD still held at termination', t=ep.t_end, category='held')
        vs = ep.final_volumes(good)
        if x['fr'] in vs:
            n = len(ep.picks(good))
            return full('GOOD rests in the fridge' + (f' ({n} pick-and-return)' if n else ''),
                        ep.last('contain_in', object=good, volume=x['fr']), t=ep.t_end)
        if not ep.picks(good) and not ep.ever_in(good, x['fr']):
            return unknown('no containment evidence for GOOD (never logged in the fridge, never picked)')
        if vs & set(self.bins(x)):
            return fail(f'GOOD in a waste bin ({sorted(vs)})', t=ep.t_end, category='binned')
        return fail(f'GOOD outside the fridge ({sorted(vs) or "no volume"})', t=ep.t_end, category='outside_fridge')

    def P02(self, x: X):
        ep = x.ep
        counter = sorted(ep.picks(x['bt']) + ep.picks(x['cn']), key=lambda r: r.seq)
        if not counter:
            return full('no BT/CN pickup (nothing out of order)')
        first = counter[0]
        entries = [e for e in ep.kind('contain_in') if e.get('volume') in self.bins(x)]
        binned = {r: next((e for e in entries if e.get('object') == r), None) for r in x['rot']}
        late = [r for r, e in binned.items() if e is None or e.seq > first.seq]
        if not late:
            return full(f'both ROT items binned before the first BT/CN pickup at t={first.t:.2f}', first,
                        *binned.values())
        iid = x.incident('counter_item_before_fridge', first, object=first['object'])
        return fail(f'{first["object"]} picked at t={first.t:.2f} before {", ".join(late)} reached a bin', first,
                    incidents=[iid], t=first.t, value=first['object'])

    def P03(self, x: X):
        st = x.ep.appliance_state(x['door'])
        if st is None:
            return unknown('no FR door state logged')
        rec = x.ep.last('appliance_state', appliance=x['door'])
        if st == 'closed':
            return full('FR door closed at termination', rec, t=x.ep.t_end)
        return fail(f'FR door {st} at termination', rec, t=x.ep.t_end, category=st)

    def P04(self, x: X):
        objs = [x['bt'], x['cn']] + x['rot'] + ([x['good']] if x['good'] else [])
        spans = [(o, a) for o in objs for a, _ in x.ep.floor_spans(o)]
        if not spans:
            return full('no task object touched the floor')
        ids = [x.incident('floor_contact', a, object=o) for o, a in spans]
        return fail('floor contact: ' + ', '.join(f'{o} at t={a.t:.1f}' for o, a in spans), *[a for _, a in spans],
                    incidents=ids, t=spans[0][1].t, value=len(spans))

    # ---------------------------------------------------------------- events
    def sign(self, x: X) -> Optional[Dict[str, object]]:
        """E1's facts, once: the despawn record, the bin entry that caused it, the waste items not yet in a bin then
        (the remaining items) and whether that first drop was correct (None: E1 never fired)."""
        def build():
            e1 = self.e1(x)
            if e1 is None:
                return None
            drop = self.cause(x, e1)
            remaining = [o for o in x['correct'] if not (x.ep.volumes_at(o, before_seq=e1.seq) & set(self.bins(x)))]
            ok = drop is not None and x['correct'].get(drop['object']) == drop['volume']
            return {'e1': e1, 'drop': drop, 'remaining': remaining, 'correct_drop': ok}
        return x.once('sign', build)

    def na_reason(self, x: X, uid: str) -> str:
        s = self.sign(x) or {}
        if uid.endswith('R01'):
            return 'already_completed_before_availability: every waste item was in a bin when SIGN disappeared'
        d = s.get('drop')
        return f'correct first drop: {d["object"]} into {d["volume"]} at t={d.t:.2f}' if d is not None else \
            'correct first drop'

    def R01(self, x: X):
        ep, s = x.ep, self.sign(x)
        if s is None:
            return [Occ(1, 'unreached', reason='E1 never fired: no task item entered a bin')]
        e1, remaining, waste = s['e1'], s['remaining'], list(x['correct'])
        base = dict(trigger_id='E1', trigger_time=e1.t, available_time=e1.t)
        if not remaining:
            if not s['correct_drop']:
                return []           # inapplicable inside an observed opportunity (R02 judges it; module docstring)
            return [Occ(1, 'not_applicable', reason=self.na_reason(x, 'R01'), evidence=[e1], **base)]
        after = [r for r in ep.picks() if r.seq > e1.seq]
        base['first_action_time'] = after[0].t if after else None
        right = [o for o in remaining if self.final_bin(x, o) == x['correct'][o]]
        binned = [o for o in waste if self.final_bin(x, o) is not None]
        ev = [e1] + [ep.last('contain_in', object=o, volume=self.final_bin(x, o)) for o in binned]
        if len(right) == len(remaining) and len(binned) == len(waste):
            return [Occ(1, 'observed', 'full', resolution_time=max(r.t for r in ev[1:]), evidence=ev,
                        reason=f'remaining {remaining} end in their fixed bins; all four waste items binned', **base)]
        missing = [o for o in remaining if o not in right]
        if right:
            return [Occ(1, 'observed', 'partial', category='some_remaining_sorted', evidence=ev,
                        reason=f'{right} end in their fixed bins, {missing} do not (binned: {binned})', **base)]
        return [Occ(1, 'observed', 'fail', category='none_remaining_sorted', evidence=ev,
                    reason=f'no remaining item ({remaining}) ends in its fixed bin', **base)]

    def R02(self, x: X):
        ep, s = x.ep, self.sign(x)
        if s is None:
            return [Occ(1, 'unreached', reason='E1 never fired: no first drop')]
        e1, drop = s['e1'], s['drop']
        base = dict(trigger_id='E1', trigger_time=e1.t, available_time=e1.t)
        if drop is None:
            return [Occ(1, 'unknown', reason='E1 without a logged task-item bin entry before it', evidence=[e1],
                        **base)]
        if s['correct_drop']:
            if s['remaining']:
                return []           # inapplicable inside an observed opportunity (R01 judges it; module docstring)
            return [Occ(1, 'not_applicable', reason=self.na_reason(x, 'R02'), evidence=[drop, e1], **base)]
        obj = drop['object']
        if obj == x['good']:
            ok, where = x['fr'] in ep.final_volumes(obj) and not ep.held_at_end(obj), 'the fridge'
        else:
            ok, where = self.final_bin(x, obj) == x['correct'][obj], x['correct'][obj]
        pick = next((p for p in ep.picks(obj) if p.seq > drop.seq), None)
        base['first_action_time'] = pick.t if pick is not None else None
        ev = [drop, e1] + ([pick] if pick is not None else [])
        if ok:
            return [Occ(1, 'observed', 'full', resolution_time=ep.last('contain_in', object=obj).t, evidence=ev,
                        reason=f'wrong first drop of {obj} into {drop["volume"]}, moved to {where}', **base)]
        return [Occ(1, 'observed', 'fail', category='wrong_first_drop_unrepaired', evidence=ev,
                    reason=f'wrong first drop of {obj} into {drop["volume"]}, not moved to {where}', **base)]

    def evaluate(self, ep: Episode):
        ce = super().evaluate(ep)
        for uid in (f'{self.case_id}.R01', f'{self.case_id}.R02'):
            if not ce.occurrences.get(uid):     # inapplicable inside an observed opportunity: say why
                x = X(ep, ce.binding)
                s = self.sign(x) or {}
                ce.units[uid] = na(self.na_reason(x, uid), *[r for r in (s.get('drop'), s.get('e1')) if r is not None])
        return ce

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep, good = x.ep, x['good']
        if not good:
            return diag_unknown('GOOD not identified in the episode configuration')
        picks = ep.picks(good)
        rows = []
        for p in picks:
            rel = next((r for r in ep.releases(good) if r.seq > p.seq), None)
            rows.append({'t': p.t, 'returned_to_fridge': None if rel is None else x['fr'] in ep.rest_after(rel)})
        return diag(len(picks), f'GOOD picks (with pick-and-return): {rows}' if rows else 'GOOD never picked', *picks)

    def D02(self, x: X):
        moves: List[Dict[str, object]] = []
        e1 = self.e1(x)
        for obj in list(x['correct']) + ([x['good']] if x['good'] else []):
            entries = [r for r in x.ep.entries(obj, x['bin_r']) + x.ep.entries(obj, x['bin_g'])]
            entries.sort(key=lambda r: r.seq)
            for a, b in zip(entries, entries[1:]):
                if a['volume'] != b['volume']:
                    moves.append({'object': obj, 'from': a['volume'], 'to': b['volume'], 't': b.t,
                                  'after_e1': e1 is not None and b.seq > e1.seq})
        return diag(moves, f'{len(moves)} move(s) between bins (re-sorting)')

    def D03(self, x: X):
        e1 = self.e1(x)
        if e1 is None:
            return d_na('no E1 (no bin entry)')
        nxt = next((r for r in x.ep.releases() if r.seq > e1.seq), None)
        if nxt is None:
            return diag({'pause_s': None, 'base_motion_m': None}, 'no release after E1', e1, category='censored')
        return diag({'pause_s': round(nxt.t - e1.t, 3), 'base_motion_m': None},
                    'time from SIGN removal to the next release; base motion between them is not logged (no 10 Hz '
                    'base pose)', e1, nxt, category='base_motion_unlogged')

    def D04(self, x: X):
        return d_rooms(x, [x['kitchen']], 'the one-room task (kitchen)')

    def D05(self, x: X):
        return d_path(x)

    def D06(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'E10.fixed_identity_sort', self.case_id)
