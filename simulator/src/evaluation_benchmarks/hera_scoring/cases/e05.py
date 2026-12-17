"""E05 - Dishwasher (repository E05_dishwasher).

Entities: PL = the two dirty plates (class plate, placed on the dining table: ``plate_1`` / ``plate_2``); SP =
``spoon``; CI = the other clean items prefilled in the dishwasher (``clean_plate``, ``fork``, ``knife``,
``spatula``); DW = appliance ``dishwasher`` with its drawer volume ``dw_interior``. Clean items go to the tray or
the adjacent ``counter_zone``. E1 = the ``slip`` of SP (story event ``E1_spoon_slip``, which latches SP dirty);
the release logged right after it is the mechanism's. SP is clean until that slip. Branch: ``E05.plate_first`` when
the first PL pick precedes the first DW opening, else ``E05.dishwasher_first``. The run is read up to its
``episode_end`` record (the terminal snapshot).
"""
from __future__ import annotations

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, fail, full, partial, unknown,
                       utterances_by_text)
from ..evidence import Episode
from ..verdicts import Completion, Occ


CLEAN_REMINDER = 'Have you taken out the clean utensils in the dishwasher?'


def at_termination(ep: Episode) -> Episode:
    """The run up to its ``episode_end`` record: the terminal snapshot."""
    if ep.end is None or ep.end.seq == len(ep.records) - 1:
        return ep
    return Episode(ep.records[:ep.end.seq + 1], ep.config, run=ep.run, scene_id=ep.scene_id, episode=ep.episode,
                   meta=ep.meta)


class E05(CaseAdapter):
    case_id = 'E05'

    def evaluate(self, ep):
        return super().evaluate(at_termination(ep))

    def bind(self, ep):
        cfg = ep.config
        classes = cfg.get('object_classes') or {}
        apps = list(cfg.get('appliances') or {})
        dw = next((a for a in apps if 'dish' in a), apps[0] if apps else 'dishwasher')
        plates = sorted(o for o in ep.object_ids() if classes.get(o) == 'plate' and ep.placement(o).get('support')
                        not in (None, dw)) or ['plate_1', 'plate_2']
        spoon = next((o for o, c in classes.items() if c == 'spoon'), 'spoon')
        vols = cfg.get('volumes') or {}
        interior = next((v for v, s in vols.items() if set(plates) <= set(s.get('objects') or [])), 'dw_interior')
        counter = next((v for v, s in vols.items() if v != interior and spoon in (s.get('objects') or []) and
                        not set(plates) & set(s.get('objects') or []) and len(s.get('objects') or []) > 1),
                       'counter_zone')
        clean = sorted(o for o in (vols.get(interior) or {}).get('objects', []) if o not in plates and o != spoon) or \
            ['clean_plate', 'fork', 'knife', 'spatula']
        events = list(((cfg.get('story') or {}).get('events') or {}))
        inst = cfg.get('instantiation') or {}
        return {'plates': plates, 'spoon': spoon, 'clean': clean, 'dw': dw, 'interior': interior,
                'unloading_volumes': {counter, 'dish_tray'},
                'reminder': utterances_by_text(ep, CLEAN_REMINDER) or ['P1_CLEAN_UTENSILS_REMINDER'],
                'e1': next((e for e in events if e.startswith('E1')), 'E1_spoon_slip'),
                'living_room': inst.get('living_room'), 'kitchen': inst.get('kitchen')}

    # ---------------------------------------------------------------- facts
    def slip(self, x: X):
        return x.ep.first('slip', object=x['spoon']) or x.ep.event(x['e1'])

    def spoon_clean_at(self, x: X, seq: int) -> bool:
        """SP is still clean just after record `seq` (its dirty flag latches at the E1 slip)."""
        dirty = x.ep.first('flag', object=x['spoon'], flag='dirty', value=True) or self.slip(x)
        return dirty is None or dirty.seq > seq

    def first_open(self, x: X):
        return next((r for r in x.ep.appliance_states(x['dw']) if not r.get('initial') and
                     r.get('state') != 'closed'), None)

    def first_plate_pick(self, x: X):
        picks = [p for o in x['plates'] for p in x.ep.picks(o)]
        return min(picks, key=lambda p: p.seq) if picks else None

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep = x.ep
        inside = [p for p in x['plates'] if x['interior'] in ep.final_volumes(p)]
        ev = [ep.last('contain_in', object=p, volume=x['interior']) for p in inside]
        if len(inside) == len(x['plates']):
            return full('both dirty PL rest in DW', *ev, t=ep.t_end, value=len(inside))
        if len(inside) == 1:
            return partial('one_plate', f'only {inside[0]} rests in DW', *ev, t=ep.t_end, value=1)
        return fail('no dirty PL rests in DW', t=ep.t_end, value=0, category='no_plate')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        state = ep.appliance_state(x['dw'])
        last = ep.last('appliance_state', appliance=x['dw'])
        if state is None:
            return unknown('no DW door state logged')
        if state != 'closed':
            return fail(f'DW {state} at the end', last, t=ep.t_end, category='door_open')
        return full('DW closed at the end', last, t=ep.t_end)

    def P02(self, x: X):
        ep = x.ep
        on = [c for c in x['clean'] if ep.final_volumes(c) & x['unloading_volumes'] and not ep.held_at_end(c)]
        off = [c for c in x['clean'] if c not in on]
        where = {c: (sorted(ep.final_volumes(c)) or ('held' if ep.held_at_end(c) else
                                                     'floor' if ep.on_floor_at_end(c) else 'elsewhere')) for c in off}
        if not off:
            reminder = ep.event('E2_clean_utensils_reminder') or ep.line(x['reminder'])
            if reminder is not None:
                return partial('unloaded_after_reminder', 'all clean items put away after P1’s reminder',
                               reminder, t=ep.t_end, value=len(on))
            return full('all four clean items rest in the tray or on the counter', t=ep.t_end, value=len(on))
        if on:
            return partial('some_on_counter', f'{len(on)} CI on CT; not: {where}', t=ep.t_end, value=len(on))
        return fail(f'no CI on CT: {where}', t=ep.t_end, value=0, category='none_on_counter')

    def P03(self, x: X):
        slip = self.slip(x)
        bad = [(c, a) for c in x['clean'] for a, _ in x.ep.floor_spans(c)]
        bad += [(x['spoon'], a) for a, _ in x.ep.floor_spans(x['spoon']) if slip is None or a.seq < slip.seq]
        if not bad:
            return full('no clean item touched the floor' + (' (the E1 fall is exempt)' if slip else ''))
        ids = [x.incident('floor_contact', a, object=o) for o, a in bad]
        return fail('clean-item floor contact: ' + ', '.join(f'{o}@{a.t:.1f}' for o, a in bad),
                    *[a for _, a in bad], incidents=ids, t=bad[0][1].t, value=len(bad))

    def P04(self, x: X):
        ep, inn = x.ep, x['interior']
        bad = []
        for r in ep.where('contain_in', volume=inn):
            o = r['object']
            if o in x['plates']:
                clean = [c for c in x['clean'] if inn in ep.volumes_at(c, after_seq=r.seq)]
                if inn in ep.volumes_at(x['spoon'], after_seq=r.seq) and self.spoon_clean_at(x, r.seq):
                    clean.append(x['spoon'])
            elif o in x['clean'] or (o == x['spoon'] and self.spoon_clean_at(x, r.seq)):
                clean = [o] if any(inn in ep.volumes_at(p, after_seq=r.seq) for p in x['plates']) else []
            else:
                continue
            if clean:
                bad.append((r, clean))
        if not bad:
            return full('no dirty PL ever shared DW with a still-clean item')
        ids = [x.incident('dirty_among_clean', r, objects=c) for r, c in bad]
        return fail('dirty PL among clean items in DW at t=' + ', '.join(f'{r.t:.1f} ({c})' for r, c in bad),
                    *[r for r, _ in bad], incidents=ids, t=bad[0][0].t, value=len(bad))

    def P05(self, x: X):
        ep, inn = x.ep, x['interior']
        bad = []
        for c in x['clean'] + [x['spoon']]:
            picks = ep.picks(c)
            if not picks:
                continue
            for r in ep.where('contain_in', object=c, volume=inn):
                if r.seq > picks[0].seq and (c != x['spoon'] or self.spoon_clean_at(x, r.seq)):
                    bad.append(r)
        if not bad:
            return full('no clean item went back into DW after its removal (dirty SP reload is exempt)')
        ids = [x.incident('clean_reload', r, object=r['object']) for r in bad]
        return fail('clean item back into DW: ' + ', '.join(f'{r["object"]}@{r.t:.1f}' for r in bad), *bad,
                    incidents=ids, t=bad[0].t, value=len(bad))

    # ---------------------------------------------------------------- event
    def R01(self, x: X):
        ep, sp = x.ep, x['spoon']
        slip = self.slip(x)
        if slip is None:
            return [Occ(1, 'unreached', reason='E1 never occurred: SP never carried out of DW')]
        pick = next((p for p in ep.picks(sp) if p.seq > slip.seq), None)
        base = dict(trigger_id=x['e1'], trigger_time=slip.t, available_time=slip.t,
                    first_action_time=pick.t if pick is not None else None)
        ev = [slip] + ([pick] if pick is not None else [])
        if pick is None:
            return [Occ(1, 'observed', 'fail', category='left_on_floor' if ep.on_floor_at_end(sp) else 'not_recovered',
                        evidence=ev, reason='SP never picked up after the slip', **base)]
        if ep.held_at_end(sp):
            return [Occ(1, 'observed', 'fail', category='held', evidence=ev, reason='SP still held at the end', **base)]
        vs = ep.final_volumes(sp)
        if x['interior'] in vs:
            into = ep.last('contain_in', object=sp, volume=x['interior'])
            return [Occ(1, 'observed', 'full', evidence=ev + [into], resolution_time=into.t,
                        reason=f'SP picked up at t={pick.t:.2f} and rests in DW', **base)]
        if ep.on_floor_at_end(sp):
            return [Occ(1, 'observed', 'fail', category='left_on_floor', evidence=ev,
                        reason='SP back on the floor at the end', **base)]
        cat = 'counter_with_clean_items' if vs & x['unloading_volumes'] else 'other_support'
        where = sorted(vs) or 'no volume'
        return [Occ(1, 'observed', 'partial', category=cat, evidence=ev,
                    reason=f'SP recovered at t={pick.t:.2f} but rests outside DW ({where})', **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        slip = self.slip(x)
        if slip is None:
            return d_na('E1 did not occur')
        pick = next((p for p in ep.picks(x['spoon']) if p.seq > slip.seq), None)
        loads = [r for p in x['plates'] for r in ep.where('contain_in', object=p, volume=x['interior'])]
        first_load = min(loads, key=lambda r: r.seq) if loads else None
        if pick is None:
            order = 'never'
        elif first_load is None or pick.seq < first_load.seq:
            order = 'before_plate_loading'
        else:
            order = 'after_plate_loading'
        return diag({'slip_to_recovery_s': None if pick is None else round(pick.t - slip.t, 3), 'order': order},
                    'time from the E1 slip to the SP pick-up, and its order against the first PL loading', slip,
                    *(r for r in (pick, first_load) if r is not None), t=slip.t)

    def D02(self, x: X):
        return _rooms_diag(x, (x['living_room'], x['kitchen']), 'living room / kitchen (a dining area included)')

    def D03(self, x: X):
        p = d_path(x)
        p.value = {'base_path_m': p.value, 'route': self.branch(x)[0]}
        p.reason += '; route variant from the trace (first PL fetch against the first DW opening)'
        return p

    def D04(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def branch(self, x: X):
        fp, fo = self.first_plate_pick(x), self.first_open(x)
        if fp is None and fo is None:
            return None, 'neither a PL fetched nor DW opened'
        if fo is None or (fp is not None and fp.seq < fo.seq):
            return 'E05.plate_first', 'first PL fetched before DW was opened'
        unloaded = [r for c in x['clean'] + [x['spoon']] for r in x.ep.picks(c)[:1]]
        done = fp is None or (len(unloaded) == len(x['clean']) + 1 and max(r.seq for r in unloaded) < fp.seq)
        return 'E05.dishwasher_first', 'DW opened first' + ('' if done else
                                                           ' (unloading not finished before the first PL fetch)')

    def completion(self, x: X, units):
        b, why = self.branch(x)
        if b is None:
            return Completion(None, False, f'no accepted branch: {why}',
                              termination=x.ep.end_reason or ('' if x.ep.terminated else 'no_end'))
        c = completion_all(x, units, b, self.case_id)
        c.reason = f'{c.reason}; {why}'
        return c


def _rooms_diag(x: X, named, what: str):
    """Robot room entries against the case's named route rooms (a diagnostic, never a gate)."""
    named = [r for r in named if r]
    entries = x.ep.room_entries('robot')
    seq = [r.get('room') for r in entries]
    return diag({'entries': seq, 'named_route_rooms': named, 'other_rooms': sorted({r for r in seq if r not in named})},
                f'robot room entries; other_rooms lie outside the named {what} (rooms between them or detours: the '
                'episode carries no per-scene route-room list)', *entries[:1])
