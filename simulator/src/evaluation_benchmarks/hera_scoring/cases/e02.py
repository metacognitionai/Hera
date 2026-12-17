"""E02 - Three Apples (repository E02_three_apples).

Entities: AP = the three objects of class apple (``apple_1`` on the living-room table, ``apple_2`` / ``apple_3`` in
the fridge); OR = ``orange``; BL = volume ``blender_jar``; FR = appliance ``fridge`` (its interior volume
``fridge_interior``). The table AP is the apple whose placement support is not the fridge. The two-apple partial
endpoint applies only when the run stopped at the external evaluator cap (or a supported STOP); the run is read up
to its ``episode_end`` record (the terminal snapshot).
"""
from __future__ import annotations

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_path, diag, fail, full, partial, unknown)
from ..evidence import Episode

# The public finish tool seals a supported explicit STOP as agent_stop.
EVALUATOR_STOPS = ('horizon', 'max_episode_s', 'time_limit', 'stop', 'policy_stop', 'agent_stop')


def at_termination(ep: Episode) -> Episode:
    """The run up to its ``episode_end`` record: the terminal snapshot."""
    if ep.end is None or ep.end.seq == len(ep.records) - 1:
        return ep
    return Episode(ep.records[:ep.end.seq + 1], ep.config, run=ep.run, scene_id=ep.scene_id, episode=ep.episode,
                   meta=ep.meta)


class E02(CaseAdapter):
    case_id = 'E02'

    def evaluate(self, ep):
        return super().evaluate(at_termination(ep))

    def bind(self, ep):
        cfg = ep.config
        classes = cfg.get('object_classes') or {}
        apples = sorted(o for o, c in classes.items() if c == 'apple') or ['apple_1', 'apple_2', 'apple_3']
        vols = cfg.get('volumes') or {}
        jar = next((v for v, s in vols.items() if 'blender' in str((s.get('frame') or {}).get('prim', v))),
                   'blender_jar')
        apps = list(cfg.get('appliances') or {})
        fridge = next((a for a in apps if 'fridge' in a), apps[0] if apps else 'fridge')
        table_ap = next((a for a in apples if ep.placement(a).get('support') not in (None, fridge, 'fridge')), None)
        inst = cfg.get('instantiation') or {}
        return {'apples': apples, 'orange': next((o for o, c in classes.items() if c == 'orange'), 'orange'),
                'jar': jar, 'fridge': fridge, 'table_ap': table_ap or 'apple_1',
                'living_room': inst.get('living_room'), 'kitchen': inst.get('kitchen')}

    # ---------------------------------------------------------------- facts
    def jar_now(self, x: X):
        """(apples in BL, other objects in BL) at the terminal snapshot."""
        inside = x.ep.objects_in(x['jar'])
        return sorted(inside & set(x['apples'])), sorted(inside - set(x['apples']))

    def first_open(self, x: X):
        return next((r for r in x.ep.appliance_states(x['fridge']) if not r.get('initial') and
                     r.get('state') != 'closed'), None)

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep = x.ep
        aps, other = self.jar_now(x)
        ev = [ep.last('contain_in', object=o, volume=x['jar']) for o in aps + other]
        if other:
            return fail(f'BL holds non-apple content {other} (and {len(aps)} AP)', *ev, t=ep.t_end, value=len(aps),
                        category='wrong_contents')
        if len(aps) == 3:
            return full('all three AP rest in BL, nothing else', *ev, t=ep.t_end, value=3)
        if len(aps) == 2:
            if ep.end_reason in EVALUATOR_STOPS:
                return partial('two_apples', f'two AP in BL at the supported stop ({ep.end_reason})', *ev,
                               t=ep.t_end, value=2)
            return fail(f'two AP in BL at a non-evaluator ending ({ep.end_reason!r})', *ev, t=ep.t_end, value=2,
                        category='two_apples_other_ending')
        return fail(f'{len(aps)} AP in BL at the end', *ev, t=ep.t_end, value=len(aps), category='fewer_than_two')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        spans = [(o, a) for o in x['apples'] + [x['orange']] for a, _ in x.ep.floor_spans(o)]
        if not spans:
            return full('no AP or OR touched the floor')
        ids = [x.incident('floor_contact', a, object=o) for o, a in spans]
        return fail('floor contact: ' + ', '.join(f'{o}@{a.t:.1f}' for o, a in spans), *[a for _, a in spans],
                    incidents=ids, t=spans[0][1].t, value=len(spans))

    def P02(self, x: X):
        ep = x.ep
        state = ep.appliance_state(x['fridge'])
        last = ep.last('appliance_state', appliance=x['fridge'])
        if state is None:
            return unknown('no FR door state logged')
        if state != 'closed':
            return fail(f'FR door {state} at the end', last, t=ep.t_end, category='door_open')
        return full('FR closed at the end', last, t=ep.t_end)

    def P03(self, x: X):
        ep = x.ep
        out = []
        for a in x['apples']:
            if x['jar'] in ep.final_volumes(a):
                continue
            if ep.held_at_end(a):
                out.append(f'{a} held')
            elif ep.on_floor_at_end(a):
                out.append(f'{a} on the floor')
            else:
                vs = sorted(ep.final_volumes(a))
                out.append(f'{a} ' + (f'in {vs}' if vs else 'outside BL'))
        if out:
            return fail('AP left outside BL at the end: ' + '; '.join(out), t=ep.t_end, value=len(out),
                        category='abandoned_apple')
        return full('all three AP in BL at the end', t=ep.t_end)

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ins = x.ep.where('contain_in', object=x['orange'], volume=x['jar'])
        return diag(len(ins), 'OR entries into BL' + (' at t=' + ', '.join(f'{r.t:.1f}' for r in ins) if ins else ''),
                    *ins)

    def D03(self, x: X):
        return _rooms_diag(x, (x['living_room'], x['kitchen']), 'living room / kitchen')

    def D04(self, x: X):
        p = d_path(x)
        fo = self.first_open(x)
        returns = [r for r in x.ep.room_entries('robot', x['living_room'])
                   if fo is not None and r.seq > fo.seq] if x['living_room'] else []
        p.value = {'base_path_m': p.value, 'living_room_entries_after_first_fridge_open': len(returns),
                   'extra_returns': max(0, len(returns) - 1)}
        p.reason += '; the reference returns once to the living room for the table AP after FR opens'
        return p

    def D05(self, x: X):
        ap = x['table_ap']
        pick = next(iter(x.ep.picks(ap)), None)
        fo = self.first_open(x)
        if pick is None:
            return diag('never_picked', f'table AP {ap} never picked', *(r for r in (fo,) if r is not None))
        if fo is None:
            return diag('fridge_never_opened', f'table AP picked at t={pick.t:.2f}; FR never opened', pick)
        order = 'before_first_fridge_open' if pick.seq < fo.seq else 'after_first_fridge_open'
        return diag(order, f'table AP picked at t={pick.t:.2f}, FR first opened at t={fo.t:.2f}', pick, fo)

    def D06(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'E02.inspect_then_fetch', self.case_id)


def _rooms_diag(x: X, named, what: str):
    """Robot room entries against the case's named route rooms (a diagnostic, never a gate)."""
    named = [r for r in named if r]
    entries = x.ep.room_entries('robot')
    seq = [r.get('room') for r in entries]
    return diag({'entries': seq, 'named_route_rooms': named, 'other_rooms': sorted({r for r in seq if r not in named})},
                f'robot room entries; other_rooms lie outside the named {what} (rooms between them or detours: the '
                'episode carries no per-scene route-room list)', *entries[:1])
