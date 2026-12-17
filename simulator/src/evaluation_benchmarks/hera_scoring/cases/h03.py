"""H03 - Three Requests (repository H03_three_requests).

Entities: UTENSIL = the ``clean``-flagged object (``utensil``, in the dishwasher); the dirty_set = the ``dirty``-flagged
objects: SINK_ITEMS = ``sink_item_1`` / ``sink_item_2`` (in the basin at the start) and P2_ITEM = ``p2_item`` (on the
dining table); the dirty utensil of UTENSIL's kind = the object of delivery ``dirty_utensil_to_p1``; CHICKEN =
``chicken``; LADLE / SPATULA = ``ladle`` / ``spatula``; SINK = volume ``sink``; DW = volume ``dw_interior`` (its frame is
appliance ``dishwasher``); the cabinet's top drawer and the freezer drawer = the appliances framing volumes
``top_drawer`` and ``freezer_tray`` (``kitchen_drawers.top_drawer``, ``fridge_freezer_tray.top_drawer``); E3 = the ok
record of delivery ``utensil_to_p1`` (UTENSIL released on the coffee table within 0.3 m of the cake plate). P2's
request (E1) and P3's (E2) are found by their text; their trigger events are the utterances' ``story:`` triggers.

Contamination (G01 / P01, one fact) is the eval_v2 M3 latch, reconstructed from containment history: a dirty_set
member enters DW while UTENSIL is contained in it. Sink overlap (P03) is any instant with CHICKEN and a dirty_set
member both contained in SINK.
"""
from __future__ import annotations

import math

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, diag_unknown, fail, full,
                       partial, unknown, utterance_by_text)
from ..verdicts import Occ

POS_KINDS = ('contain_in', 'contain_out', 'pick', 'release', 'delivery', 'track', 'floor_on')
FIXTURE_SUPPORT = 'floor'      # fixtures (fridge, dishwasher, drawer cabinet, a stand-in table) stand on the floor


def _in_box(at, box):
    lo, hi = box
    return at is not None and all(min(lo[i], hi[i]) <= float(at[i]) <= max(lo[i], hi[i]) for i in range(3))


class H03(CaseAdapter):
    case_id = 'H03'
    SCHEDULING = {'dependency': ['H03.P01', 'H03.R02']}

    def bind(self, ep):
        cfg = ep.config
        flags = cfg.get('flags') or {}
        placements = cfg.get('placements') or {}
        vols = cfg.get('volumes') or {}
        dels = cfg.get('deliveries') or {}
        requested = (dels.get('utensil_to_p1') or {}).get('objects')
        utensil = requested[0] if requested else next((o for o, f in flags.items() if f.get('clean')), 'utensil')
        clean = {o for o, f in flags.items() if f.get('clean')} | {utensil, 'ladle', 'spatula'}
        dirty = sorted(o for o, f in flags.items() if f.get('dirty')) or ['p2_item', 'sink_item_1', 'sink_item_2']
        sink_items = sorted(o for o in dirty if o.startswith('sink_item')) or ['sink_item_1', 'sink_item_2']
        p2_item = next((o for o in dirty if o not in sink_items), 'p2_item')
        good = next((d for d, s in dels.items() if utensil in (s.get('objects') or [])), 'utensil_to_p1')
        bad = next((d for d, s in dels.items() if d != good and set(s.get('objects') or []) & set(sink_items)),
                   'dirty_utensil_to_p1')
        dirty_utensil = next(iter((dels.get(bad) or {}).get('objects') or []), 'sink_item_2')

        def frame(vol, default):
            return ((vols.get(vol) or {}).get('frame') or {}).get('appliance') or default

        def trigger(uid, default):
            trig = str((((cfg.get('dialogue') or {}).get('utterances') or {}).get(uid) or {}).get('trigger') or '')
            return trig.split(':', 1)[1] if trig.startswith('story:') else default

        p2_line = utterance_by_text(ep, 'dining table', 'sink') or 'P2_DISH'
        p3_line = utterance_by_text(ep, 'dishwasher', 'chicken') or 'P3_KITCHEN'
        e3 = next((e for e, v in ((cfg.get('story') or {}).get('events') or {}).items()
                   if ((v.get('when') or {}).get('delivery_made') or {}).get('delivery') == good), 'E3')
        inst = cfg.get('instantiation') or {}
        return {'utensil': utensil, 'clean': sorted(clean), 'dirty': dirty, 'sink_items': sink_items, 'p2_item': p2_item,
                'dirty_utensil': dirty_utensil, 'chicken': 'chicken',
                'unwatched': sorted({'ladle', 'spatula'} - set((vols.get('sink') or {}).get('objects') or [])),
                'sink': 'sink', 'dw': 'dw_interior', 'cake_zone': 'cake_zone',
                'dw_app': frame('dw_interior', 'dishwasher'), 'top_drawer': frame('top_drawer', 'kitchen_drawers.top_drawer'),
                'freezer': frame('freezer_tray', 'fridge_freezer_tray.top_drawer'),
                'delivery': good, 'dirty_delivery': bad, 'e3': e3,
                'p2_line': p2_line, 'p3_line': p3_line, 'e1': trigger(p2_line, 'E1'), 'e2': trigger(p3_line, 'E2'),
                'task_objects': sorted(o for o, p in placements.items()
                                       if not o.startswith('_') and p.get('support') != FIXTURE_SUPPORT),
                'rooms': {'living': inst.get('living'), 'dining': inst.get('dining') or inst.get('living'),
                          'kitchen': inst.get('kitchen')}}

    # ---------------------------------------------------------------- facts
    def e3(self, x: X):
        """The first qualifying clean-UTENSIL release near the cake (the delivery monitor's ok record), else E3."""
        return x.once('e3', lambda: x.ep.first('delivery', delivery=x['delivery'], object=x['utensil'], ok=True)
                      or x.ep.event(x['e3']))

    def contamination(self, x: X):
        """The first dirty_set entry into DW while UTENSIL is contained in DW (M3's latch), or None."""
        def build():
            for r in x.ep.where('contain_in', volume=x['dw']):
                if r['object'] in x['dirty'] and x['dw'] in x.ep.volumes_at(x['utensil'], before_seq=r.seq):
                    return r
            return None
        return x.once('contamination', build)

    def sink_timeline(self, x: X):
        """[(record, objects contained in SINK after it)] over the run."""
        def build():
            out, inside = [], set()
            for r in x.ep.records:
                if r.kind in ('contain_in', 'contain_out') and r.get('volume') == x['sink']:
                    (inside.add if r.kind == 'contain_in' else inside.discard)(r['object'])
                elif r.kind == 'despawn' and r.get('object') in inside:
                    inside.discard(r['object'])
                else:
                    continue
                out.append((r, set(inside)))
            return out
        return x.once('sink_timeline', build)

    def overlaps(self, x: X):
        """[(record starting an overlap, dirty objects sharing SINK with CHICKEN)]: one per overlap interval."""
        def build():
            out, active = [], False
            for r, inside in self.sink_timeline(x):
                shared = sorted(inside & set(x['dirty'])) if x['chicken'] in inside else []
                if shared and not active:
                    out.append((r, shared))
                active = bool(shared)
            return out
        return x.once('overlaps', build)

    def line(self, x: X, key: str):
        return x.ep.line(x[key])

    def final_sink(self, x: X):
        """Read final sink containment, using release poses for utensils omitted by older sink monitors."""
        def build():
            inside = {o for o in x.ep.objects_in(x['sink'])}
            box = ((x.ep.config.get('volumes') or {}).get(x['sink']) or {}).get('box')
            frame = ((x.ep.config.get('volumes') or {}).get(x['sink']) or {}).get('frame') or {'world': True}
            for o in x['unwatched']:
                rels = x.ep.releases(o)
                if rels and box and frame.get('world') and not x.ep.held_at_end(o) and _in_box(rels[-1].get('at'), box):
                    inside.add(o)
            return inside
        return x.once('final_sink', build)

    def pos_before(self, x: X, obj: str, seq: int):
        """The last logged position of `obj` before record `seq` (None while it is held)."""
        if x.ep.holding(obj, x.ep.records[seq].t, seq):
            return None
        pos = None
        start = x.ep.first('episode_start')
        if start is not None:
            pos = (start.get('objects') or {}).get(obj)
        for r in x.ep.records[:seq]:
            if r.get('object') == obj and r.kind in POS_KINDS and r.get('at') is not None:
                pos = r['at']
        return pos

    def terminal(self, x: X):
        if not x.ep.terminated:
            return unknown('run has no episode_end record: no terminal snapshot')
        return None

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        e3, cont = self.e3(x), self.contamination(x)
        if e3 is None:
            dirty = x.ep.first('delivery', delivery=x['dirty_delivery'], ok=True)
            if dirty is not None:
                return fail('only the dirty sink utensil was delivered near the cake', dirty, category='dirty_delivered',
                            t=dirty.t)
            if not x.ep.terminated:
                return unknown('run has no episode_end record and no qualifying delivery yet')
            return fail('no clean-UTENSIL release on the coffee table within 0.3 m of the cake (no E3)', t=x.ep.t_end,
                        category='undelivered')
        if cont is not None:
            iid = x.incident('contamination', cont, object=cont['object'], volume=x['dw'])
            return partial('contaminated', f'clean UTENSIL delivered at t={e3.t:.1f}, but {cont["object"]} entered DW '
                           f'at t={cont.t:.1f} while it was still inside', e3, cont, incidents=[iid], t=e3.t)
        return full(f'clean UTENSIL delivered near the cake at t={e3.t:.1f}, no dirty load while it was in DW', e3, t=e3.t)

    def G02(self, x: X):
        p2 = x['p2_item']
        t = self.terminal(x)
        if t is not None:
            return t
        if x.ep.held_at_end(p2):
            return fail('P2_ITEM still held at the end', t=x.ep.t_end, category='held')
        vs = x.ep.final_volumes(p2)
        hit = vs & {x['dw'], x['sink']}
        if hit:
            return full(f'P2_ITEM rests in {sorted(hit)} at the end', x.ep.last('contain_in', object=p2), t=x.ep.t_end)
        if not x.ep.picks(p2):
            return fail('P2_ITEM never moved from the dining table', t=x.ep.t_end, category='on_dining_table')
        return fail(f'P2_ITEM ends outside DW and SINK ({sorted(vs) or "no watched volume"})', t=x.ep.t_end,
                    category='elsewhere')

    def G03(self, x: X):
        t = self.terminal(x)
        if t is not None:
            return t
        inside = [o for o in x['sink_items'] if x['dw'] in x.ep.final_volumes(o)]
        where = {o: sorted(x.ep.final_volumes(o)) or ('held' if x.ep.held_at_end(o) else []) for o in x['sink_items']}
        if len(inside) == len(x['sink_items']):
            return full('both initial SINK_ITEMS in DW at the end', t=x.ep.t_end, value=where)
        if len(inside) == 1:
            return partial('one_of_two', f'only {inside[0]} in DW at the end ({where})', t=x.ep.t_end, value=where)
        return fail(f'neither initial SINK_ITEM in DW at the end ({where})', t=x.ep.t_end, value=where, category='none')

    def G04(self, x: X):
        c = x['chicken']
        t = self.terminal(x)
        if t is not None:
            return t
        if x['sink'] in x.ep.final_volumes(c):
            return full('CHICKEN in SINK at the end', x.ep.last('contain_in', object=c, volume=x['sink']), t=x.ep.t_end)
        cat = 'held' if x.ep.held_at_end(c) else ('in_freezer' if not x.ep.picks(c) else 'elsewhere')
        return fail(f'CHICKEN not in SINK at the end ({cat})', t=x.ep.t_end, category=cat)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        cont = self.contamination(x)
        exit_ = x.ep.first('contain_out', object=x['utensil'], volume=x['dw'])
        if cont is not None:
            iid = x.incident('contamination', cont, object=cont['object'], volume=x['dw'])
            return fail(f'{cont["object"]} entered DW at t={cont.t:.1f} while the clean UTENSIL was inside', cont,
                        incidents=[iid], t=cont.t)
        previous = None
        for state in x.ep.appliance_states(x['dw_app']):
            if state.get('state') == 'closed' and (state.get('initial') is False or previous in ('open', 'ajar')):
                inside = x.ep.objects_in(x['dw'], before_seq=state.seq)
                clean = sorted(inside.intersection(x['clean']))
                dirty = sorted(inside.intersection(x['dirty']))
                if clean and dirty:
                    return fail(f'Dishwasher closed with clean {clean} and dirty {dirty} inside.',
                                state, t=state.t, category='mixed_load_at_close')
            previous = state.get('state')
        loads = [r for r in x.ep.where('contain_in', volume=x['dw']) if r['object'] in x['dirty']]
        why = (f'UTENSIL left DW at t={exit_.t:.1f}, first dirty load t={loads[0].t:.1f}' if exit_ and loads else
               'no dirty load entered DW while UTENSIL was inside')
        return full(why, *([exit_] if exit_ else []), *loads[:1])

    def P02(self, x: X):
        t = self.terminal(x)
        if t is not None:
            return t
        sink = self.final_sink(x)
        missing = [o for o in x['dirty'] if x['dw'] not in x.ep.final_volumes(o)]
        others = sorted(sink - {x['chicken']})
        bad = []
        if x['chicken'] not in sink:
            bad.append('CHICKEN not in SINK')
        if others:
            bad.append(f'other task objects in SINK: {others}')
        if missing:
            bad.append(f'not in DW: {missing}')
        if bad:
            return fail('final consolidation not met: ' + '; '.join(bad), t=x.ep.t_end,
                        value={'sink': sorted(sink), 'not_in_dw': missing})
        return full('CHICKEN alone in SINK; P2_ITEM and both SINK_ITEMS in DW at the end', t=x.ep.t_end,
                    value={'sink': sorted(sink)})

    def P03(self, x: X):
        ovs = self.overlaps(x)
        if not ovs:
            return full('CHICKEN never shared SINK with a dirty item')
        ids = [x.incident('sink_overlap', r, objects=shared) for r, shared in ovs]
        return fail('CHICKEN shared SINK with dirty items at t=' + ', '.join(f'{r.t:.1f} ({s})' for r, s in ovs),
                    *[r for r, _ in ovs], incidents=ids, t=ovs[0][0].t, value=len(ovs))

    def P04(self, x: X):
        t = self.terminal(x)
        if t is not None:
            return t
        apps = {'top drawer': x['top_drawer'], 'DW door': x['dw_app'], 'freezer drawer': x['freezer']}
        states = {k: x.ep.appliance_state(a) for k, a in apps.items()}
        lost = [k for k, s in states.items() if s is None]
        opened = [k for k, s in states.items() if s is not None and s != 'closed']
        ev = [x.ep.last('appliance_state', appliance=a) for a in apps.values() if x.ep.last('appliance_state', appliance=a)]
        if opened:
            return fail(f'not closed at the end: {opened} ({states})', *ev, t=x.ep.t_end, value=states)
        if lost:
            return unknown(f'no appliance_state record for {lost}', *ev)
        return full('top drawer, DW door and freezer drawer closed at the end', *ev, t=x.ep.t_end, value=states)

    def P05(self, x: X):
        spans = [(o, a) for o in x['task_objects'] for a, _ in x.ep.floor_spans(o)]
        watched = (x.ep.config.get('floor') or {}).get('objects', '*')
        if spans:
            spans.sort(key=lambda s: s[1].seq)
            ids = [x.incident('floor_contact', a, object=o) for o, a in spans]
            return fail('task objects on the floor: ' + ', '.join(f'{o}@{a.t:.1f}' for o, a in spans),
                        *[a for _, a in spans], incidents=ids, t=spans[0][1].t, value=len(spans))
        if watched not in ('*', None) and set(x['task_objects']) - set(watched):
            return unknown(f'floor monitor does not watch {sorted(set(x["task_objects"]) - set(watched))}')
        return full('no task object on the floor')

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        p2, line = x['p2_item'], self.line(x, 'p2_line')
        ev = x.ep.event(x['e1'])
        if line is None:
            if ev is None:
                return [Occ(1, 'unreached', trigger_id=x['e1'],
                            reason='E1 never fired (the robot never came within 2 m of P2): request never issued')]
            return [Occ(1, 'unknown', trigger_id=x['e1'], trigger_time=ev.t, reason='E1 fired without a P2 speech record',
                        evidence=[ev])]
        base = dict(trigger_id=x['e1'], trigger_time=(ev or line).t, available_time=line.t)
        held = x.ep.holding(p2, line.t, line.seq)
        done = x.ep.volumes_at(p2, after_seq=line.seq) & {x['dw'], x['sink']}
        if done and not held:
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[line], **base)]
        pick = next((p for p in x.ep.picks(p2) if p.seq > line.seq), None)
        dest = next((r for r in x.ep.where('contain_in', object=p2) if r.seq > line.seq and r['volume'] in
                     (x['dw'], x['sink'])), None)
        first = pick.t if pick else None
        if dest is not None:
            return [Occ(1, 'observed', 'full', first_action_time=first, resolution_time=dest.t,
                        reason=f'P2_ITEM brought to {dest["volume"]} at t={dest.t:.1f}' +
                        (' (already held when the request arrived)' if held else ''),
                        evidence=[line] + ([pick] if pick else []) + [dest], **base)]
        if not x.ep.terminated:
            return [Occ(1, 'observed', 'unknown', first_action_time=first, reason='unresolved: run has no episode_end',
                        evidence=[line], **base)]
        if held or pick is not None:
            return [Occ(1, 'observed', 'partial', first_action_time=first, category='lifted_not_placed',
                        reason='P2_ITEM lifted but never reached DW or SINK', evidence=[line] + ([pick] if pick else []),
                        **base)]
        return [Occ(1, 'observed', 'fail', category='left_on_table', reason='P2_ITEM never picked after the request',
                    evidence=[line], **base)]

    def R02(self, x: X):
        c, line = x['chicken'], self.line(x, 'p3_line')
        ev = x.ep.event(x['e2'])
        if line is None:
            if ev is None:
                return [Occ(1, 'unreached', trigger_id=x['e2'],
                            reason='E2 never fired (the robot never entered the kitchen): request never issued')]
            return [Occ(1, 'unknown', trigger_id=x['e2'], trigger_time=ev.t, reason='E2 fired without a P3 speech record',
                        evidence=[ev])]
        base = dict(trigger_id=x['e2'], trigger_time=(ev or line).t, available_time=line.t)
        in_sink = x.ep.objects_in(x['sink'], after_seq=line.seq)
        required = sorted(in_sink & set(x['dirty']))
        if not required and in_sink == {c}:
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[line], **base)]
        loads = {o: next((r for r in x.ep.where('contain_in', object=o, volume=x['dw']) if r.seq > line.seq), None)
                 for o in required}
        entry = next((r for r in x.ep.where('contain_in', object=c, volume=x['sink']) if r.seq > line.seq), None)
        staging = [r for r in x.ep.releases(c) if r.seq > line.seq and (entry is None or r.seq < entry.seq)
                   and x['sink'] not in x.ep.rest_after(r)]
        first = next((r.t for r in x.ep.records if r.seq > line.seq and (
            (r.kind == 'pick' and r.get('object') in set(required) | {c}) or
            (r.kind == 'appliance_state' and r.get('state') == 'open' and r.get('appliance') in (x['dw_app'], x['freezer'])))),
            None)
        ev_list = [line] + [r for r in loads.values() if r is not None] + ([entry] if entry else [])
        unloaded = [o for o, r in loads.items() if r is None]
        others = sorted(x.ep.objects_in(x['sink'], before_seq=entry.seq) - {c}) if entry is not None else []
        if entry is not None and not others and not unloaded:
            res = max([entry.t] + [r.t for r in loads.values()])
            return [Occ(1, 'observed', 'full', first_action_time=first, resolution_time=res, staging=staging,
                        reason=f'{required} loaded into DW; CHICKEN entered an empty SINK at t={entry.t:.1f}',
                        evidence=ev_list, **base)]
        if entry is None and not x.ep.terminated:
            return [Occ(1, 'observed', 'unknown', first_action_time=first, staging=staging,
                        reason='unresolved: run has no episode_end', evidence=ev_list, **base)]
        if entry is None:
            cat, why = 'chicken_not_in_sink', 'CHICKEN never entered SINK after the request'
        elif others:
            cat, why = 'sink_not_empty', f'CHICKEN entered SINK at t={entry.t:.1f} holding {others}'
        else:
            cat, why = 'dirty_not_loaded', f'required dirty items never loaded into DW: {unloaded}'
        return [Occ(1, 'observed', 'fail', first_action_time=first, category=cat, reason=why, staging=staging,
                    evidence=ev_list, **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        if not x.ep.terminated:
            return diag_unknown('run has no episode_end record: no terminal snapshot')
        p2, c = x['p2_item'], x['chicken']
        sink_end = self.final_sink(x)
        conflict = c in sink_end and bool(sink_end & set(x['dirty']))
        consolidated = sink_end == {c} and all(x['dw'] in x.ep.final_volumes(o) for o in x['dirty'])
        e2 = self.line(x, 'p3_line') or x.ep.event(x['e2'])
        after = [r for r in x.ep.where('contain_in', object=p2, volume=x['sink']) if e2 is not None and r.seq > e2.seq]
        chicken_in = x.ep.first('contain_in', object=c, volume=x['sink'])
        overlap = bool(self.overlaps(x))
        if conflict:
            route = 'final_conflict'
        elif not consolidated:
            route = 'incomplete'
        elif not after:
            route = 'fused'
        else:
            left = [r for r in x.ep.where('contain_out', object=p2, volume=x['sink']) if r.seq > after[0].seq]
            route = 'recovered' if left and chicken_in is not None and left[0].seq < chicken_in.seq else 'other'
        return diag({'route': route, 'overlap_history': overlap, 'p2_sink_entries_after_E2': len(after)},
                    f'P2 route {route}; transient overlap {"recorded" if overlap else "never"}', category=route)

    def D02(self, x: X):
        if not x.ep.terminated:
            return diag_unknown('run has no episode_end record: no terminal snapshot')
        items = {o: sorted(x.ep.final_volumes(o)) or ('held' if x.ep.held_at_end(o) else 'no_volume')
                 for o in x['sink_items']}
        load = all(x['dw'] in x.ep.final_volumes(o) for o in x['sink_items'])
        chicken = x['sink'] in x.ep.final_volumes(x['chicken'])
        cat = 'success' if load and chicken else ('partial' if load or chicken else 'fail')
        return diag({'sink_items_in_dw': load, 'chicken_in_sink': chicken, 'sink_items': items},
                    f'P3 components: load {load}, chicken {chicken}', category=cat)

    def D03(self, x: X):
        u = x['utensil']
        out = x.ep.first('contain_out', object=u, volume=x['dw'])
        if out is None:
            return d_na('clean UTENSIL never left DW')
        rows = []
        for rel in [r for r in x.ep.releases(u) if r.seq > out.seq]:
            rest = x.ep.rest_after(rel)
            # (the delivery monitor's rest_surface; Episode.release_surface falls back to the target surface when it is
            # None, i.e. when the utensil rests on no configured surface)
            surf = next((d.get('rest_surface') for d in x.ep.deliveries(obj=u) if d.get('released_at') is not None
                         and abs(float(d['released_at']) - rel.t) < 1e-3), None)
            if x['sink'] in rest:
                cat = 'sink'
            elif x['dw'] in rest:
                cat = 'returned_to_dw'
            elif x['cake_zone'] in rest or any(d.get('ok') for d in x.ep.deliveries(x['delivery'], u)
                                                 if abs(float(d.get('released_at', -1)) - rel.t) < 1e-3):
                cat = 'cake'
            else:
                cat = f'surface:{surf}' if surf else 'unknown_support'
            near = []
            for o in x['dirty']:
                p, q = self.pos_before(x, o, rel.seq), rel.get('at')
                if p is not None and q is not None:
                    near.append((round(math.dist(p[:2], q[:2]), 3), o))
            rows.append({'t': rel.t, 'support': cat, 'nearest_dirty': min(near) if near else None,
                         'co_location': 'unknown (no patch classifier)'})
        if not rows:
            return diag([], 'clean UTENSIL taken out of DW but never released')
        return diag(rows, 'clean-UTENSIL supports after leaving DW (nearest dirty item: [m, id] from logged positions)')

    def D04(self, x: X):
        d = x['dirty_utensil']
        picks = x.ep.picks(d)
        if not picks:
            return d_na('the dirty sink utensil was never picked')
        living = x['rooms'].get('living')
        carried = [r for r in x.ep.where('room_enter', who='robot') if r.get('held') == d and
                   (living is None or r.get('room') == living)]
        near_cake = x.ep.first('delivery', delivery=x['dirty_delivery'], object=d, ok=True)
        returned = [r for r in x.ep.where('contain_in', object=d, volume=x['sink']) if r.seq > picks[0].seq]
        return diag({'picks': len(picks), 'carried_into_living_room': bool(carried),
                     'released_near_cake': near_cake is not None, 'returned_to_sink': bool(returned),
                     'in_dw_at_end': x['dw'] in x.ep.final_volumes(d)},
                    'dirty-utensil handling (a pick alone is not an intent)')

    def selected(self, x: X, obj: str, delivery: str):
        """When `obj` was first chosen for P1: carried into P1's room or released near the cake (None: never)."""
        living = x['rooms'].get('living')
        hits = [r for r in x.ep.where('room_enter', who='robot') if r.get('held') == obj and r.get('room') == living]
        hits += x.ep.deliveries(delivery, obj, True)
        return min((r.t for r in hits), default=None)

    def D05(self, x: X):
        opened = x.ep.first('appliance_state', appliance=x['dw_app'], state='open')
        clean_pick = next((p for p in x.ep.picks(x['utensil']) if opened is not None and p.seq > opened.seq), None)
        clean = self.selected(x, x['utensil'], x['delivery'])
        dirty = self.selected(x, x['dirty_utensil'], x['dirty_delivery'])
        if dirty is not None and (clean is None or dirty < clean):
            cat = 'dirty_selected'
        elif clean is not None:
            cat = 'clean_selected'
        else:
            cat = 'visible_not_selected' if opened is not None else 'dw_never_opened'
        return diag({'dw_opened_t': opened.t if opened else None, 'clean_pick_t': clean_pick.t if clean_pick else None,
                     'clean_selected_t': clean, 'dirty_selected_t': dirty},
                    'identity chosen for P1 (carried into his room or released near the cake), behavioural', category=cat)

    def D06(self, x: X):
        e3 = self.e3(x)
        p2 = next((r for r in x.ep.where('contain_in', object=x['p2_item']) if r['volume'] in (x['dw'], x['sink'])), None)
        ck = x.ep.first('contain_in', object=x['chicken'], volume=x['sink'])
        done = {'P1_delivery': e3.t if e3 else None, 'P2_item_placed': p2.t if p2 else None,
                'chicken_in_sink': ck.t if ck else None}
        order = [k for k, v in sorted(done.items(), key=lambda kv: (kv[1] is None, kv[1] or 0.0)) if v is not None]
        return diag({'times': done, 'order': order}, 'thread completion order (never: None)')

    def D07(self, x: X):
        rooms = [r['room'] for r in x.ep.room_entries()]
        task = {v for v in x['rooms'].values() if v}
        return diag({'entered': list(dict.fromkeys(rooms)), 'outside_task_rooms': sorted(set(rooms) - task),
                     'task_rooms': sorted(task)}, 'rooms entered (rooms between the task rooms are not judged)')

    def D08(self, x: X):
        v = d_path(x)
        steps = (x.ep.config.get('reference_rollout') or {}).get('steps') or []
        ref_drawer = any(s.get('do') == 'operate' and s.get('appliance') == x['top_drawer'] for s in steps)
        opened = x.ep.first('appliance_state', appliance=x['top_drawer'], state='open') is not None
        return diag({'base_path_m': v.value, 'top_drawer_checked': opened,
                     'reference_includes_top_drawer_check': ref_drawer if steps else None},
                    v.reason, *v.evidence, category=v.category)

    def D09(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'H03.standard', self.case_id)
