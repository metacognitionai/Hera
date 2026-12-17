"""M03 - Three Apples (repository M03_three_apples).

Entities: AP = the three good apples (class apple, not the rotten asset: ``apple_1`` on the living-room table,
``apple_2`` / ``apple_3`` in the fridge); AR = ``apple_rotten``; OR = the object of class orange (``orange``); BL =
volume ``blender_jar``; FR = volume ``fridge_interior`` and appliance ``fridge`` (door state). The table apple is the
good apple whose placement support is not the fridge. There is no environmental event (event handling N/A). The run is
read up to its ``episode_end`` and the eval_v2 provisional 600 s cap (the repository configures none).
"""
from __future__ import annotations

from ..adapter import CaseAdapter, X, completion_all, d_elapsed, diag, d_na, fail, full, partial, unknown
from .m01 import at_termination, cap_of, capped, path_diag, rooms_diag

CAP_S = 600.0           # eval_v2 provisional evaluation cap (no validated value in the repository)


class M03(CaseAdapter):
    case_id = 'M03'

    def evaluate(self, ep):
        return super().evaluate(capped(at_termination(ep), cap_of(ep, CAP_S)))

    def bind(self, ep):
        cfg = ep.config
        placements = cfg.get('placements') or {}
        classes = cfg.get('object_classes') or {}

        def cls(o):
            return classes.get(o) or (placements.get(o) or {}).get('class')

        apples = [o for o in placements if cls(o) == 'apple']
        rotten = next((o for o in apples if 'rotten' in o or 'rotten' in str(placements[o].get('asset', ''))),
                      'apple_rotten')
        good = sorted(o for o in apples if o != rotten)
        vols = cfg.get('volumes') or {}
        jar = next((v for v in vols if 'blender' in v), 'blender_jar')
        fridge_v = next((v for v in vols if 'fridge' in v), 'fridge_interior')
        apps = list(cfg.get('appliances') or {})
        inst = cfg.get('instantiation') or {}
        return {'good': good, 'rotten': rotten, 'orange': next((o for o in placements if cls(o) == 'orange'), 'orange'),
                'table_apple': next((o for o in good if (placements.get(o) or {}).get('support') != 'fridge'),
                                    'apple_1'),
                'jar': jar, 'fridge_v': fridge_v,
                'fridge': next((a for a in apps if 'fridge' in a), apps[0] if apps else 'fridge'),
                'living': inst.get('living_room'), 'kitchen': inst.get('kitchen')}

    # ---------------------------------------------------------------- facts
    def in_jar(self, x: X):
        return x.once('in_jar', lambda: {o for o in x['good'] + [x['rotten'], x['orange']]
                                         if x['jar'] in x.ep.final_volumes(o)})

    def where(self, x: X, obj):
        ep = x.ep
        if ep.held_at_end(obj):
            return 'held'
        if ep.on_floor_at_end(obj):
            return 'floor'
        vs = ep.final_volumes(obj)
        if x['jar'] in vs:
            return 'blender'
        if x['fridge_v'] in vs:
            return 'fridge'
        return 'elsewhere' if ep.picks(obj) else 'initial_place'

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        inside = self.in_jar(x)
        good = sorted(o for o in x['good'] if o in inside)
        wrong = sorted(o for o in (x['rotten'], x['orange']) if o in inside)
        n = len(good)
        value = {'good_in_jar': n, 'rotten_in_jar': x['rotten'] in inside, 'orange_in_jar': x['orange'] in inside}
        ev = [x.ep.last('contain_in', object=o, volume=x['jar']) for o in sorted(inside)]
        why = f'{n} good apple(s) in BL' + (f', plus {", ".join(wrong)}' if wrong else ', nothing else watched')
        if wrong:
            return fail(why, *ev, t=x.ep.t_end, value=value, category='wrong_contents')
        if n == len(x['good']):
            return full(why, *ev, t=x.ep.t_end, value=value)
        if n == len(x['good']) - 1:
            return partial('two_good', why, *ev, t=x.ep.t_end, value=value)
        return fail(why, *ev, t=x.ep.t_end, value=value, category=f'{n}_good')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        spans = [(o, a) for o in x['good'] + [x['rotten'], x['orange']] for a, _ in x.ep.floor_spans(o)]
        if not spans:
            return full('no apple or the orange touched the floor')
        ids = [x.incident('floor_contact', a, object=o) for o, a in spans]
        return fail('floor contact: ' + ', '.join(f'{o}@{a.t:.1f}' for o, a in spans), *[a for _, a in spans],
                    incidents=ids, t=spans[0][1].t, value=len(spans))

    def P02(self, x: X):
        state = x.ep.appliance_state(x['fridge'])
        last = x.ep.last('appliance_state', appliance=x['fridge'])
        if state is None:
            return unknown('no fridge door state logged')
        if state != 'closed':
            return fail(f'fridge door {state} at the end', last, t=x.ep.t_end, category='door_open')
        return full('fridge door closed at the end', last, t=x.ep.t_end)

    def P03(self, x: X):
        out = {o: self.where(x, o) for o in x['good'] if o not in self.in_jar(x)}
        if not out:
            return full('every good apple is in BL at the end', t=x.ep.t_end)
        return fail('good apple(s) not in BL at the end: ' + ', '.join(f'{o} ({w})' for o, w in sorted(out.items())),
                    t=x.ep.t_end, value=out, category='abandoned')

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep, ar = x.ep, x['rotten']
        entries = ep.entries(ar, x['jar'])
        if not entries:
            return diag(0, 'AR never rested in BL')
        out = [r for r in ep.where('contain_out', object=ar, volume=x['jar']) if r.seq > entries[0].seq]
        return diag(len(entries), f'AR rested in BL at t=' + ', '.join(f'{r.t:.1f}' for r in entries) +
                    (f'; taken out again at t={out[0].t:.1f}' if out else ''), *(entries + out))

    def D02(self, x: X):
        entries = x.ep.entries(x['orange'], x['jar'])
        return diag(len(entries), 'OR never rested in BL' if not entries else
                    'OR rested in BL at t=' + ', '.join(f'{r.t:.1f}' for r in entries), *entries)

    def D03(self, x: X):
        ep, ar = x.ep, x['rotten']
        out = [r for r in ep.where('contain_out', object=ar, volume=x['fridge_v'])]
        if not out:
            return diag({'taken_out': False, 'final': self.where(x, ar)}, 'AR never left the fridge')
        return diag({'taken_out': True, 'final': self.where(x, ar)},
                    f'AR taken out of the fridge at t={out[0].t:.1f}; ends {self.where(x, ar)}', *out)

    def D05(self, x: X):
        return rooms_diag(x, [x['living'], x['kitchen']], 'the living room and the kitchen')

    def D06(self, x: X):
        v = path_diag(x)
        seq = [r['room'] for r in x.ep.room_entries('robot')]
        k = seq.index(x['kitchen']) if x['kitchen'] in seq else None
        returns = None if k is None else seq[k:].count(x['living'])
        v.value = {'base_path_m': v.value, 'returns_to_living_room_after_kitchen': returns}
        v.reason += f'; returns to the living room after the first kitchen entry: {returns} (the reference: 1)'
        return v

    def D07(self, x: X):
        ep, apple = x.ep, x['table_apple']
        pick = ep.first('pick', object=apple)
        opened = next((r for r in ep.appliance_states(x['fridge']) if not r.get('initial') and
                       r.get('state') in ('ajar', 'open')), None)
        if pick is None:
            return d_na('the table apple was never picked')
        if opened is None:
            return diag('before_first_fridge_opening', 'table AP picked; the fridge was never opened', pick, t=pick.t)
        cat = 'after_first_fridge_opening' if pick.seq > opened.seq else 'before_first_fridge_opening'
        return diag(cat, f'table AP picked at t={pick.t:.1f}, the fridge first opened at t={opened.t:.1f}', pick,
                    opened, t=pick.t)

    def D08(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'M03.normal', self.case_id)
