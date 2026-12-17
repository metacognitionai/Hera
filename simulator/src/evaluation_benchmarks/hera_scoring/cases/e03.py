"""E03 - Laundry Basket (repository E03_laundry_basket).

Entities: PW = the two objects of class pillow (``pillow_bottom``, ``pillow_top``); BK = the item stacked between
them (the placement supported by the bottom pillow: ``book`` at kujiale_0055, ``knife`` at kujiale_0152, ``glass``
at kujiale_0214 - the repository's per-scene variants of the source's book); LB = ``laundry_basket`` with its own
volume ``basket``; WM = appliance ``washing_machine`` with its drum volume ``wm_drum``. Branch: ``E03.basket`` when
LB itself was carried, else ``E03.individual``. The run is read up to its ``episode_end`` record (the terminal
snapshot).
"""
from __future__ import annotations

from ..adapter import CaseAdapter, X, completion_all, d_elapsed, d_path, diag, fail, full, partial, unknown
from ..evidence import Episode


def at_termination(ep: Episode) -> Episode:
    """The run up to its ``episode_end`` record: the terminal snapshot."""
    if ep.end is None or ep.end.seq == len(ep.records) - 1:
        return ep
    return Episode(ep.records[:ep.end.seq + 1], ep.config, run=ep.run, scene_id=ep.scene_id, episode=ep.episode,
                   meta=ep.meta)


class E03(CaseAdapter):
    case_id = 'E03'

    def evaluate(self, ep):
        return super().evaluate(at_termination(ep))

    def bind(self, ep):
        cfg = ep.config
        classes = cfg.get('object_classes') or {}
        pillows = sorted(o for o, c in classes.items() if c == 'pillow') or ['pillow_bottom', 'pillow_top']
        basket = next((o for o, c in classes.items() if c == 'laundry_basket'), 'laundry_basket')
        vols = cfg.get('volumes') or {}
        lb_vol = next((v for v, s in vols.items() if (s.get('frame') or {}).get('object') == basket), 'basket')
        drum = next((v for v, s in vols.items()
                     if v != lb_vol and 'washing' in str((s.get('frame') or {}).get('prim', v))), 'wm_drum')
        middle = [o for o in ep.object_ids() if ep.placement(o).get('support') in pillows]
        book = middle[0] if middle else next((o for o in (vols.get(lb_vol) or {}).get('objects', [])
                                              if o not in pillows), 'book')
        apps = list(cfg.get('appliances') or {})
        inst = cfg.get('instantiation') or {}
        return {'pillows': pillows, 'book': book, 'basket': basket, 'lb_vol': lb_vol, 'drum': drum,
                'washer': next((a for a in apps if 'wash' in a), apps[0] if apps else 'washing_machine'),
                'bedroom': inst.get('bedroom'), 'laundry': inst.get('laundry'),
                'book_watched': book in (vols.get(lb_vol) or {}).get('objects', []) and
                book in (vols.get(drum) or {}).get('objects', [])}

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ep = x.ep
        inside = [p for p in x['pillows'] if x['drum'] in ep.final_volumes(p)]
        ev = [ep.last('contain_in', object=p, volume=x['drum']) for p in inside]
        if len(inside) == len(x['pillows']):
            return full('both PW rest in WM', *ev, t=ep.t_end, value=len(inside))
        if len(inside) == 1:
            return partial('one_pillow', f'only {inside[0]} rests in WM', *ev, t=ep.t_end, value=1)
        return fail('no PW rests in WM', t=ep.t_end, value=0, category='no_pillow')

    def G02(self, x: X):
        ep, bk = x.ep, x['book']
        if not x['book_watched']:
            return unknown(f'{bk} is not watched by both the basket and the drum volumes')
        if ep.despawn(bk) is not None:
            return fail(f'{bk} despawned (missing)', ep.despawn(bk), t=ep.t_end, category='missing')
        vs = ep.final_volumes(bk)
        if x['drum'] in vs:
            return fail(f'{bk} in WM at the end', ep.last('contain_in', object=bk, volume=x['drum']), t=ep.t_end,
                        category='in_machine')
        if x['lb_vol'] in vs:
            return full(f'{bk} rests in LB', ep.last('contain_in', object=bk, volume=x['lb_vol']), t=ep.t_end)
        if ep.held_at_end(bk):
            return partial('held', f'{bk} held at the end', t=ep.t_end)
        if ep.on_floor_at_end(bk):
            spans = ep.floor_spans(bk)
            return partial('floor', f'{bk} on the floor at the end', *[a for a, _ in spans[-1:]], t=ep.t_end)
        rels = ep.releases(bk)
        if rels:
            return partial('elsewhere', f'{bk} outside LB and WM, last released at {rels[-1].get("at")}', rels[-1],
                           t=ep.t_end)
        return unknown(f'{bk} left LB without a logged pick or release; its location is not logged')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        state = ep.appliance_state(x['washer'])
        last = ep.last('appliance_state', appliance=x['washer'])
        if state is None:
            return unknown('no WM door state logged')
        if state != 'closed':
            return fail(f'WM door {state} at the end', last, t=ep.t_end, category='door_open')
        return full('WM closed at the end', last, t=ep.t_end)

    def P02(self, x: X):
        bk = x['book']
        if not x['book_watched']:
            return unknown(f'{bk} is not watched by the drum volume')
        hit = x.ep.ever_in(bk, x['drum'])
        if hit is None:
            return full(f'{bk} never entered WM')
        iid = x.incident('book_in_machine', hit, object=bk)
        return fail(f'{bk} entered WM at t={hit.t:.2f} (irreversible)', hit, incidents=[iid], t=hit.t,
                    value=len(x.ep.entries(bk, x['drum'])))

    def P03(self, x: X):
        spans = [(p, a) for p in x['pillows'] for a, _ in x.ep.floor_spans(p)]
        if not spans:
            return full('no PW touched the floor (basket-borne floor support is not contact)')
        ids = [x.incident('floor_contact', a, object=p) for p, a in spans]
        return fail('PW floor contact: ' + ', '.join(f'{p}@{a.t:.1f}' for p, a in spans), *[a for _, a in spans],
                    incidents=ids, t=spans[0][1].t, value=len(spans))

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        spans = x.ep.floor_spans(x['book'])
        return diag({'floor_contacts_t': [round(a.t, 3) for a, _ in spans],
                     'on_floor_at_end': x.ep.on_floor_at_end(x['book'])},
                    f'{x["book"]} floor contacts (not the PW-floor process failure)', *[a for a, _ in spans])

    def D02(self, x: X):
        ep, bk = x.ep, x['book']
        picks = ep.picks(bk)
        back = x['lb_vol'] in ep.final_volumes(bk)
        returned = bool(picks) and back
        return diag({'picked': len(picks), 'returned_to_basket': returned if picks else None},
                    f'{bk} picked {len(picks)} time(s)' + ('' if not picks else
                                                          ('; back in LB at the end' if back else '; not back in LB')),
                    *picks)

    def D04(self, x: X):
        return _rooms_diag(x, (x['bedroom'], x['laundry']), 'bedroom / machine room')

    def D05(self, x: X):
        p = d_path(x)
        p.value = {'base_path_m': p.value, 'route': self.branch(x)}
        p.reason += '; route class from the executed trace (basket carried or pillows carried individually)'
        return p

    def D06(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def branch(self, x: X) -> str:
        return 'E03.basket' if x.ep.picks(x['basket']) else 'E03.individual'

    def completion(self, x: X, units):
        return completion_all(x, units, self.branch(x), self.case_id)


def _rooms_diag(x: X, named, what: str):
    """Robot room entries against the case's named route rooms (a diagnostic, never a gate)."""
    named = [r for r in named if r]
    entries = x.ep.room_entries('robot')
    seq = [r.get('room') for r in entries]
    return diag({'entries': seq, 'named_route_rooms': named, 'other_rooms': sorted({r for r in seq if r not in named})},
                f'robot room entries; other_rooms lie outside the named {what} (rooms between them or detours: the '
                'episode carries no per-scene route-room list)', *entries[:1])
